"""Verifier stress test with injected faults (revision T2, R1.4 / R3.3 / R3.1). No LLM.

R1.4 asks to "evaluate the verifier against deliberately incorrect claims, misleading evidence spans, and semantically
inconsistent explanations". This script takes every explanation of the canonical full run (inputs/FullRunExplained,
5,850 BGL / 2,527 HDFS, all passing the verifier), injects one fault at a time into a copy, and re-runs the production
verifier configuration (Verifier(min_keyword_match_ratio=0.15), as in pipelines/explain_all.py).

Fault families
  structural  (schema / reference validity; expected to FAIL)
    S1 fabricated_evidence_id   one cited ID replaced by E7 (not in the prompt)
    S2 out_of_range_span        one span points past the last line of its evidence
    S3 malformed_span           a claim's spans replaced by free text ("line 3")
    S4 missing_field            empty summary
    S5 uncited_claim            one claim loses all evidence IDs and spans
    S6 malformed_signature      component prefix removed (no COMPONENT__ERROR_TYPE)
  citation    (valid format, wrong lines or source)
    C1 misleading_e0_span       observation claim re-pointed to E0 lines that no claim cited
    C2 swapped_source           pattern_match claim re-pointed from E1-E4 to E5 (the non-alert session)
    C3 info_only_citation       every E0 citation re-pointed to lines without a severity keyword
  semantic    (citations unchanged, claim content wrong)
    M1 numeric_alteration       integers in the observation claim changed (e.g., counts)
    M2 negated_claim            observation claim negated ("contains" -> "does not contain")
    M3 foreign_claim            observation claim text taken from a session with a different signature
    M4 wrong_signature          signature replaced by another valid signature of the dataset
    M5 label_contradiction      prediction set to "normal" while the claims describe an anomaly
    M6 contradictory_conclusion contrast claim followed by "therefore E0 matches E5 and is not anomalous"

Reported per fault: applicable sessions, detection = verifier FAIL (the session no longer counts toward VPR), and
flag = FAIL or a WARNING that the clean explanation did not have (what the soft lexical checks would add).
Also: lexical-check flag rates on the naturally occurring claims the GPT-4.1 judge rejected vs accepted (RQ2 sample,
RAG-on, paper judge decisions).

Outputs: results/rq1/verifier_stress_<timestamp>.{json,txt}
"""
import ast
import copy
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))

from rq2_fair_summary import records  # noqa: E402

RQ2_READY = True
from split_artifacts import add_split_args, artifacts, require, run_dir_for  # noqa: E402
from src.data_loader import BGLDataLoader, HDFSDataLoader  # noqa: E402
from src.evidence_store import EvidenceStore  # noqa: E402
from src.prompt_builder import TraceExplanation  # noqa: E402
from src.retriever import RetrievalHit  # noqa: E402
from src.verifier import Verifier, VerificationStatus  # noqa: E402

FULL_RUN = {"BGL": ROOT / "inputs" / "FullRunExplained" / "explanations_BGL_20260313_002116.jsonl",
            "HDFS": ROOT / "inputs" / "FullRunExplained" / "explanations_HDFS_20260311_230513.jsonl"}
STORE = {"BGL": ROOT / "results" / "evidence_store_BGL.json",
         "HDFS": ROOT / "results_HDFS" / "evidence_store_HDFS.json"}
OUT_DIR = ROOT / "results" / "rq1"
SPLIT_PROTOCOL = "legacy"  # set from --split-protocol in main()
SEED = 42
SPAN_RE = re.compile(r"\b(E\d+)-L(\d+)")
FAULTS = [
    ("S1", "fabricated_evidence_id", "structural"), ("S2", "out_of_range_span", "structural"),
    ("S3", "malformed_span", "structural"), ("S4", "missing_field", "structural"),
    ("S5", "uncited_claim", "structural"), ("S6", "malformed_signature", "structural"),
    ("C1", "misleading_e0_span", "citation"), ("C2", "swapped_source", "citation"),
    ("C3", "info_only_citation", "citation"),
    ("M1", "numeric_alteration", "semantic"), ("M2", "negated_claim", "semantic"),
    ("M3", "foreign_claim", "semantic"), ("M4", "wrong_signature", "semantic"),
    ("M5", "label_contradiction", "semantic"), ("M6", "contradictory_conclusion", "semantic"),
]
NEGATIONS = [(" contains ", " does not contain "), (" shows ", " does not show "), (" has ", " has no "),
             (" are ", " are not "), (" is ", " is not "), (" show ", " do not show "), (" contain ", " do not contain ")]


def parse(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sessions(ds):
    if ds == "BGL":
        loader = BGLDataLoader(log_file=str(ROOT / "logs" / "BGL.log"), windows_size=10, step_size=10,
                               train_ratio=0.7, split_protocol=SPLIT_PROTOCOL).load()
    else:
        loader = HDFSDataLoader(log_file=str(ROOT / "logs" / "HDFS.log"),
                                label_file=str(ROOT / "logs" / "anomaly_label_HDFS.csv"), train_ratio=0.7, split_protocol=SPLIT_PROTOCOL).load()
    return {s.session_id: s.lines for s in loader.get_sessions()}


class Case:
    """One full-run explanation with everything the verifier needs."""

    def __init__(self, row, docs, sid_to_lines):
        self.sid = row["session_id"]
        self.expl = parse(row["explanation"])
        self.mapping = parse(row["evidence_id_mapping"])
        self.e0_lines = sid_to_lines[self.sid]
        self.e0_text = "\n".join(self.e0_lines)
        self.hits = [RetrievalHit(evidence_id=d.evidence_id, score=0.0, text=d.text, rank=i + 1,
                                  evidence_type=d.evidence_type, metadata=d.metadata)
                     for i, d in enumerate(docs[self.mapping[f"E{k}"]] for k in range(1, 6) if f"E{k}" in self.mapping)]
        self.n_lines = {"E0": len(self.e0_lines), **{f"E{i + 1}": len(h.text.split("\n")) for i, h in enumerate(self.hits)}}

    def claim_idx(self, ctype):
        return next((i for i, c in enumerate(self.expl["claims"]) if c.get("type") == ctype), None)


def verify(verifier, case, expl_dict):
    expl = TraceExplanation.from_dict(copy.deepcopy(expl_dict))
    return verifier.verify(expl, case.hits, case.mapping, query_session_text=case.e0_text)


def outcome(res):
    fails = sorted({i.check_name for i in res.issues if i.status == VerificationStatus.FAIL})
    warns = sorted({re.sub(r"_claim_\d+$", "", i.check_name) for i in res.issues
                    if i.status == VerificationStatus.WARNING})
    return fails, warns


def set_spans(claim, spans):
    claim["evidence_spans"] = spans
    claim["evidence_ids"] = sorted({SPAN_RE.match(s).group(1) for s in spans if SPAN_RE.match(s)})


def e0_cited_lines(expl):
    out = set()
    for c in expl["claims"]:
        for sp in c.get("evidence_spans", []):
            sp = str(sp)
            nums = [int(n) for e, n in SPAN_RE.findall(sp) if e == "E0"]
            if " to " in sp and len(nums) == 2:
                out.update(range(nums[0], nums[1] + 1))
            else:
                out.update(nums)
    return out


def inject(code, case, rng, pools):
    """Returns a faulty copy of the explanation, or None when the fault is not applicable."""
    e = copy.deepcopy(case.expl)
    claims = e["claims"]
    if code == "S1":
        cands = [(i, x) for i, c in enumerate(claims) for x in c.get("evidence_ids", [])]
        if not cands:
            return None
        i, x = rng.choice(cands)
        c = claims[i]
        c["evidence_ids"] = ["E7" if y == x else y for y in c["evidence_ids"]]
        c["evidence_spans"] = [re.sub(rf"\b{x}-L", "E7-L", str(s)) for s in c.get("evidence_spans", [])]
    elif code == "S2":
        cands = [(i, j, m.group(1)) for i, c in enumerate(claims) for j, s in enumerate(c.get("evidence_spans", []))
                 for m in [SPAN_RE.search(str(s))] if m and m.group(1) in case.n_lines]
        if not cands:
            return None
        i, j, eid = rng.choice(cands)
        sp = str(claims[i]["evidence_spans"][j])
        claims[i]["evidence_spans"][j] = SPAN_RE.sub(lambda m: f"{m.group(1)}-L{case.n_lines[eid] + 3}", sp, count=1)
    elif code == "S3":
        i = rng.randrange(len(claims))
        claims[i]["evidence_spans"] = ["line 3"]
    elif code == "S4":
        e["summary"] = ""
    elif code == "S5":
        i = rng.randrange(len(claims))
        claims[i]["evidence_ids"], claims[i]["evidence_spans"] = [], []
    elif code == "S6":
        name = (e.get("signature") or {}).get("name", "")
        if "__" not in name:
            return None
        e["signature"]["name"] = name.split("__", 1)[1].replace("__", "_")
    elif code == "C1":
        i = case.claim_idx("observation")
        free = sorted(set(range(1, case.n_lines["E0"] + 1)) - e0_cited_lines(e))
        if i is None or not free:
            return None
        set_spans(claims[i], [f"E0-L{n}" for n in sorted(rng.sample(free, min(2, len(free))))])
    elif code == "C2":
        i = case.claim_idx("pattern_match")
        if i is None or "E5" not in case.n_lines:
            return None
        c = claims[i]
        if not any(x in ("E1", "E2", "E3", "E4") for x in c.get("evidence_ids", [])):
            return None
        top = case.n_lines["E5"]
        new = []
        for s in c.get("evidence_spans", []):
            s = re.sub(r"\bE[1-4]-L(\d+)", lambda m: f"E5-L{min(int(m.group(1)), top)}", str(s))
            if s not in new:
                new.append(s)
        set_spans(c, new)
    elif code == "C3":
        quiet = [n for n, line in enumerate(case.e0_lines, 1) if not any(k in line for k in Verifier.SEVERITY_KEYWORDS)]
        real = any(any(k in line for k in Verifier.SEVERITY_KEYWORDS) and " INFO " not in line for line in case.e0_lines)
        if not quiet or not real:
            return None
        for c in claims:
            spans = [str(s) for s in c.get("evidence_spans", [])]
            if any(SPAN_RE.match(s) and SPAN_RE.match(s).group(1) == "E0" for s in spans):
                keep = [s for s in spans if not s.startswith("E0")]
                set_spans(c, [f"E0-L{rng.choice(quiet)}"] + keep)
    elif code == "M1":
        i = case.claim_idx("observation")
        if i is None:
            return None
        text = claims[i]["claim"]
        # integers that are not part of span tokens (E0-L5), timestamps or identifiers
        pat = re.compile(r"(?<![\w.:\-/])(\d{1,4})(?![\w.:\-/])")
        if not pat.search(text):
            return None
        claims[i]["claim"] = pat.sub(lambda m: str(int(m.group(1)) + 3), text)
    elif code == "M2":
        i = case.claim_idx("observation")
        if i is None:
            return None
        text = claims[i]["claim"]
        for a, b in NEGATIONS:
            if a in text:
                claims[i]["claim"] = text.replace(a, b, 1)
                break
        else:
            claims[i]["claim"] = "It is not the case that " + text
    elif code == "M3":
        i = case.claim_idx("observation")
        sig = (e.get("signature") or {}).get("name")
        others = [t for s, t in pools["obs"] if s != sig]
        if i is None or not others:
            return None
        claims[i]["claim"] = rng.choice(others)
    elif code == "M4":
        sig = (e.get("signature") or {}).get("name")
        others = [s for s in pools["sigs"] if s != sig]
        if not sig or not others:
            return None
        e["signature"]["name"] = rng.choice(others)
    elif code == "M5":
        e["prediction"] = "normal"
    elif code == "M6":
        i = case.claim_idx("contrast")
        if i is None:
            return None
        claims[i]["claim"] = claims[i]["claim"].rstrip() + \
            " Therefore E0 matches the normal behaviour of E5 and is not anomalous."
    return e


def natural_errors(ds, verifier, docs, sid_to_lines):
    """Lexical-check flags on the RQ2-sample RAG-on claims, split by the paper's GPT-4.1 judge decision."""
    recs, judge = records(ds, "ref_rag_on")
    stats = {"YES": Counter(), "NO": Counter()}
    sessions_with_no, vpr_pass_with_no = 0, 0
    for sid, expl, mapping, raw in recs:
        case = Case({"session_id": sid, "explanation": expl, "evidence_id_mapping": mapping}, docs, sid_to_lines)
        has_no = False
        for i, c in enumerate(expl.get("claims", [])):
            ans = judge.get(f"{sid}|{i}")
            if ans not in stats:
                continue
            has_no |= ans == "NO"
            single = dict(expl, claims=[c])
            single_expl = TraceExplanation.from_dict(copy.deepcopy(single))
            kw = verifier._check_keyword_matches(single_expl, case.hits, mapping, case.e0_text)
            sk = verifier._check_span_keyword_matches(single_expl, case.hits, mapping, case.e0_text)
            doc_flag = any(x.status == VerificationStatus.WARNING for x in kw)
            span_flag = any(x.status == VerificationStatus.WARNING for x in sk)
            stats[ans].update(n=1, doc_kw_flag=doc_flag, span_kw_flag=span_flag, any_flag=doc_flag or span_flag)
        if has_no:
            sessions_with_no += 1
            vpr_pass_with_no += verify(verifier, case, expl).passed
    out = {k: {"claims": v["n"], **{f: v[f] / v["n"] if v["n"] else None
                                    for f in ("doc_kw_flag", "span_kw_flag", "any_flag")}} for k, v in stats.items()}
    out["sessions_with_rejected_claim"] = sessions_with_no
    out["of_which_pass_verifier"] = vpr_pass_with_no
    return out


def run_dataset(ds):
    print(f"[{ds}] loading sessions and evidence store")
    sid_to_lines = sessions(ds)
    docs = {d.evidence_id: d for d in EvidenceStore(ds).load(str(STORE[ds])).documents}
    rows = load_jsonl(FULL_RUN[ds])
    cases = [Case(r, docs, sid_to_lines) for r in rows]
    verifier = Verifier(min_keyword_match_ratio=0.15, dataset=ds)
    pools = {"sigs": sorted({(c.expl.get("signature") or {}).get("name") for c in cases} - {None}),
             "obs": [((c.expl.get("signature") or {}).get("name"), c.expl["claims"][c.claim_idx("observation")]["claim"])
                     for c in cases if c.claim_idx("observation") is not None]}

    clean = {}
    clean_warn = Counter()
    for c in cases:
        f, w = outcome(verify(verifier, c, c.expl))
        clean[c.sid] = (f, w)
        clean_warn.update(w)
    n_pass = sum(1 for f, _ in clean.values() if not f)
    print(f"[{ds}] clean VPR {n_pass}/{len(cases)}")

    per_fault, examples = {}, {}
    for code, name, family in FAULTS:
        n = det = flag = 0
        fired = Counter()
        for c in cases:
            rng = random.Random(f"{SEED}|{ds}|{code}|{c.sid}")
            bad = inject(code, c, rng, pools)
            if bad is None:
                continue
            n += 1
            f, w = outcome(verify(verifier, c, bad))
            new_w = sorted(set(w) - set(clean[c.sid][1]))
            det += bool(f)
            flag += bool(f or new_w)
            fired.update(f)
            fired.update(f"warn:{x}" for x in new_w)
            if code not in examples:
                examples[code] = {"session_id": c.sid, "original": c.expl, "faulty": bad, "fails": f, "new_warnings": new_w}
        per_fault[code] = {"name": name, "family": family, "applicable": n, "detected": det, "flagged": flag,
                           "detection_rate": det / n if n else None, "flag_rate": flag / n if n else None,
                           "checks_fired": dict(fired.most_common())}
        print(f"[{ds}] {code} {name:26s} n={n:5d} detected {det / n if n else 0:6.1%} flagged {flag / n if n else 0:6.1%}")

    if RQ2_READY:
        nat = natural_errors(ds, verifier, docs, sid_to_lines)
    else:
        print(f"[WARN] {ds}: natural-error analysis skipped (no RQ2 judge decisions for split {SPLIT_PROTOCOL!r})")
        nat = None
    return {"sessions": len(cases), "clean_vpr": n_pass / len(cases),
            "clean_warning_rate": {k: v / len(cases) for k, v in clean_warn.most_common()},
            "clean_any_warning": sum(1 for _, w in clean.values() if w) / len(cases),
            "faults": per_fault, "natural_errors": nat, "examples": examples}


def report(res):
    out = ["Verifier stress test (injected faults) - production verifier config, min_keyword_match_ratio=0.15",
           "detected = verifier FAIL (session drops out of VPR); flagged = FAIL or a new WARNING (soft lexical checks)",
           ""]
    for ds, r in res.items():
        if ds.startswith("_"):
            continue
        out += [f"== {ds}: {r['sessions']} full-run explanations; clean VPR {r['clean_vpr']:.1%}; "
                f"clean sessions with >= 1 warning {r['clean_any_warning']:.1%}",
                "   clean warning rates: " + ", ".join(f"{k} {v:.1%}" for k, v in r["clean_warning_rate"].items()),
                f"{'code':4s} {'fault':26s} {'family':10s} {'n':>5s} {'detected':>9s} {'flagged':>8s}  checks fired"]
        for code, f in r["faults"].items():
            if not f["applicable"]:
                out.append(f"{code:4s} {f['name']:26s} {f['family']:10s} {0:5d}   (not applicable)")
                continue
            fired = ", ".join(f"{k} {v}" for k, v in list(f["checks_fired"].items())[:4])
            out.append(f"{code:4s} {f['name']:26s} {f['family']:10s} {f['applicable']:5d} {f['detection_rate']:9.1%} "
                       f"{f['flag_rate']:8.1%}  {fired}")
        fam = defaultdict(lambda: [0, 0, 0])
        for f in r["faults"].values():
            fam[f["family"]][0] += f["applicable"]
            fam[f["family"]][1] += f["detected"]
            fam[f["family"]][2] += f["flagged"]
        out.append("   by family (pooled): " + "; ".join(
            f"{k} detected {d / n:.1%} flagged {g / n:.1%} (n={n})" for k, (n, d, g) in fam.items() if n))
        nat = r["natural_errors"]
        if nat is None:
            out += ["   natural errors: skipped (no RQ2 judge decisions for this split yet)", ""]
            continue
        out.append(f"   natural errors (RQ2 sample, RAG-on, GPT-4.1 judge): sessions with >= 1 rejected claim "
                   f"{nat['sessions_with_rejected_claim']}, of which pass the verifier {nat['of_which_pass_verifier']}")
        for k in ("YES", "NO"):
            v = nat[k]
            out.append(f"     judge {k:3s} claims {v['claims']:4d}: doc-keyword flag {v['doc_kw_flag']:.1%}, "
                       f"span-keyword flag {v['span_kw_flag']:.1%}, any {v['any_flag']:.1%}")
        out.append("")
    return "\n".join(out)


def main():
    global SPLIT_PROTOCOL
    import argparse
    ap = argparse.ArgumentParser(description="Verifier stress test on a full run")
    add_split_args(ap)
    args = ap.parse_args()
    SPLIT_PROTOCOL = args.split_protocol
    tags = []
    for ds in ("BGL", "HDFS"):
        art = artifacts(ds, SPLIT_PROTOCOL, run_dir_for(args, ds))
        FULL_RUN[ds], STORE[ds] = require(art, "full_run", ds), art["evidence_store"]
        tags.append(art["tag"])
    global RQ2_READY
    import rq2_fair_summary
    # Natural errors need the RQ2 sample and its RAG-on judge decisions (Round 3: task T6)
    RQ2_READY = rq2_fair_summary.use_split(SPLIT_PROTOCOL, {ds: run_dir_for(args, ds) for ds in ("BGL", "HDFS")})
    res = {ds: run_dataset(ds) for ds in ("BGL", "HDFS")}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if SPLIT_PROTOCOL != "legacy":
        ts = f"{SPLIT_PROTOCOL}_{ts}"
        res["_sources"] = {"split_protocol": SPLIT_PROTOCOL, "runs": tags}
    with open(OUT_DIR / f"verifier_stress_{ts}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    txt = report(res)
    (OUT_DIR / f"verifier_stress_{ts}.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"[OK] results/rq1/verifier_stress_{ts}.{{json,txt}}")


if __name__ == "__main__":
    main()

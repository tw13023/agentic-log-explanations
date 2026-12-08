"""
Round-2 judge validation, step 1: offline evidence-packet reconstruction and integrity inventory.

Action plan: thesis/revision_notes/round2_R3_judge_validation_action_plan_20261116.md (Sections 6.1, 8.1, 16.A6).
No LLM, no API/network call, no model loading, no BM25, no sampling. Reads frozen records, published judge caches,
raw logs and evidence stores; writes only results/r2_judge_validation/<YYYYMMDD_HHMMSS>/.

Frames: BGL RAG-on, BGL C1; HDFS RAG-on, HDFS C1, HDFS C6 (the RQ2 sample sessions).

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/reconstruct_packets.py           # Round 2 (legacy)
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/reconstruct_packets.py --split-protocol screener
The screener protocol (Round 3, task T9) reads the Round 3 full runs, the Round 3 RQ2 sample and conditions
(results/rq2_fair_screener/, task T6, whose GPT-4.1 decisions replace the published caches for every frame) and the
unified-split evidence stores, and writes results/r3_judge_validation/<YYYYMMDD_HHMMSS>/. Nothing else changes.
"""

import ast
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.normalizer import get_normalizer  # noqa: E402
from src.prompt_builder import format_evidence_block, format_query_session_with_lines  # noqa: E402
import packets as pk  # noqa: E402
import templates  # noqa: E402

# Judge prompt and system text of the published judge (pipelines/rq2_fair_baselines.py, _run_section8.py).
# Copied, not imported, so that this step cannot reach any client code; check_equivalence() verifies the copy.
JUDGE_SYSTEM = "You are an expert log anomaly analyst evaluating explanation accuracy."


def judge_prompt(claim_text, evidence_text):
    return (f"EVIDENCE (cited log lines):\n{evidence_text}\n\n"
            f"CLAIM:\n{claim_text}\n\n"
            "Is this claim factually supported by the cited evidence log lines?\n"
            "- Accept if error type, pattern, and key details are correct.\n"
            "- Reject if the claim states facts that contradict or are absent from the evidence.\n"
            "Answer with exactly YES or NO.")


JUDGE_MODEL, JUDGE_TEMPERATURE = "gpt-4.1", 0.0
LEGACY_MAX_COMPLETION_TOKENS = 1024  # src/llm_client.py default used by the published judge runs

FULL_RUN = {"BGL": REPO_ROOT / "inputs/FullRunExplained/explanations_BGL_20260313_002116.jsonl",
            "HDFS": REPO_ROOT / "inputs/FullRunExplained/explanations_HDFS_20260311_230513.jsonl"}
NORAG = {"BGL": REPO_ROOT / "results/ablation_no_rag_BGL.jsonl",
         "HDFS": REPO_ROOT / "results_HDFS/ablation_no_rag_HDFS.jsonl"}
STORE = {"BGL": REPO_ROOT / "results/evidence_store_BGL.json",
         "HDFS": REPO_ROOT / "results_HDFS/evidence_store_HDFS.json"}
LOGS = {"BGL": REPO_ROOT / "logs/BGL.log", "HDFS": REPO_ROOT / "logs/HDFS.log"}
PAPER_JUDGE = {"BGL": REPO_ROOT / "results/semantic_faith_judge_BGL.json",
               "HDFS": REPO_ROOT / "results_HDFS/semantic_faith_judge_HDFS.json"}
FAIR = REPO_ROOT / "results/rq2_fair"
FRAMES = [("BGL", "rag_on"), ("BGL", "c1_norag_e0only"),
          ("HDFS", "rag_on"), ("HDFS", "c1_norag_e0only"), ("HDFS", "c6_no_structural")]
EXPOSED_KEYS = [REPO_ROOT / "thesis/revision_notes/judge_audit_pilot_key.json",
                REPO_ROOT / "thesis/revision_notes/contrast_audit_key.json",
                REPO_ROOT / "thesis/revision_notes/contrast_audit_ragon_key.json"]
# Same pattern as pipelines/rq2_fair_summary.py (the published n = 182 / 63 split)
STRUCTURAL_WORDING = re.compile(r"STRUCTURAL|INCOMPLETE_PIPELINE|EXCESS_REPLICATION|MISSING_ACKNOWLEDGMENT|"
                                r"HAS_EXCEPTION|WRITE_FAILURE|NORMAL_FLOW|receives=|addstoredblock=", re.I)
OUT_ROOT = REPO_ROOT / "results/r2_judge_validation"
MAX_E0_CHARS, MAX_EVIDENCE_CHARS = 100000, 50000  # PromptBuilder defaults used by the runs


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def parse(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
ROUND = {"protocol": "legacy", "sample": None}
# Round 3: expected frame sizes and the T6 faithfulness (identity checks), filled in by configure()
EXPECT = {"BGL/rag_on": 388, "BGL/c1_norag_e0only": 388, "HDFS/rag_on": 245,
          "HDFS/c1_norag_e0only": 245, "HDFS/c6_no_structural": 245}
PUBLISHED = {"BGL/rag_on": 0.714, "BGL/c1_norag_e0only": 0.867, "HDFS/rag_on": 0.732,
             "HDFS/c1_norag_e0only": 0.854, "HDFS/c6_no_structural": 0.815}


def configure(protocol):
    """Point the module at the artifacts of a split protocol (legacy = Round 2, unchanged)."""
    global FAIR, OUT_ROOT
    ROUND["protocol"] = protocol
    if protocol == "legacy":
        return
    sys.path.insert(0, str(REPO_ROOT / "pipelines"))
    from split_artifacts import artifacts
    runs = {"BGL": "results/round3_runs/BGL_screener_alllinlog_full",
            "HDFS": "results_HDFS/round3_runs/HDFS_screener_alllinlog_full"}
    FAIR = REPO_ROOT / f"results/rq2_fair_{protocol}"
    OUT_ROOT = REPO_ROOT / "results/r3_judge_validation"
    ROUND["sample"] = json.load(open(FAIR / "rq2_sample.json", encoding="utf-8"))
    summ = json.load(open(FAIR / "summary_fair_baselines.json", encoding="utf-8"))
    for ds in ("BGL", "HDFS"):
        art = artifacts(ds, protocol, str(REPO_ROOT / runs[ds]))
        FULL_RUN[ds], STORE[ds] = art["full_run"], art["evidence_store"]
        NORAG[ds] = FAIR / ds / "ref_norag.jsonl"
        PAPER_JUDGE[ds] = FAIR / ds / "judge_ref_rag_on.json"
        for k in [k for k in EXPECT if k.startswith(ds)]:
            cond = k.split("/")[1]
            s = summ[ds]["summary"]["ref_rag_on" if cond == "rag_on" else cond]
            EXPECT[k], PUBLISHED[k] = len(ROUND["sample"][ds]), round(s["faithfulness_mean"], 4)


def frame_records(ds, cond):
    sample = ([r["session_id"] for r in load_jsonl(NORAG[ds])] if ROUND["protocol"] == "legacy"
              else list(ROUND["sample"][ds]))
    if cond == "rag_on":
        ids = set(sample)
        rows = [r for r in load_jsonl(FULL_RUN[ds]) if r["session_id"] in ids]
        src = FULL_RUN[ds]
    else:
        src = FAIR / ds / f"{cond}.jsonl"
        rows = load_jsonl(src)
    return rows, src, sample


def frame_cache(ds, cond):
    """Published judge decisions keyed sid|i, plus the cache file and the automatic-outcome token."""
    if cond == "rag_on" and ROUND["protocol"] != "legacy":  # T6 judged RAG-on like every other condition
        return json.load(open(PAPER_JUDGE[ds], encoding="utf-8")), PAPER_JUDGE[ds], "NO_STRUCTURAL"
    if cond == "rag_on":
        paper = json.load(open(PAPER_JUDGE[ds], encoding="utf-8"))
        prefix = f"{ds}_rag_on|"
        return {k[len(prefix):]: v for k, v in paper.items() if k.startswith(prefix)}, PAPER_JUDGE[ds], "NO"
    p = FAIR / ds / f"judge_{cond}.json"
    return json.load(open(p, encoding="utf-8")), p, "NO_STRUCTURAL"


def extract_bgl(needed):
    """Session lines exactly as BGLDataLoader builds them (strip, drop the label token), for needed start indexes."""
    want = {}
    for sid in needed:
        i = int(sid.split("_")[1])
        for j in range(i, i + 10):
            want.setdefault(j, []).append(sid)
    out = {sid: [None] * 10 for sid in needed}
    last = max(want)
    with open(LOGS["BGL"], mode="r", encoding="utf8") as f:
        for j, x in enumerate(f):
            if j in want:
                content = x.strip()
                content = content[content.find(' ') + 1:]
                for sid in want[j]:
                    out[sid][j - int(sid.split("_")[1])] = content
            if j > last:
                break
    return out


def extract_hdfs(needed):
    """Session lines exactly as HDFSDataLoader builds them (strip, first block id per line), for needed blocks."""
    blocks = {sid[len("HDFS_"):]: sid for sid in needed}
    out = {sid: [] for sid in needed}
    pat = re.compile(r"(blk_-?\d+)")
    with open(LOGS["HDFS"], mode="r", encoding="utf8") as f:
        for x in f:
            line = x.strip()
            m = pat.search(line)
            if m and m.group(1) in blocks:
                out[blocks[m.group(1)]].append(line)
    return out


def load_store_docs(ds, wanted):
    data = json.load(open(STORE[ds], encoding="utf-8"))
    docs = {d["evidence_id"]: d for d in data["documents"] if d["evidence_id"] in wanted}
    return docs, len(data["documents"])


def visible_lines(text, budget):
    """Number of lines format_evidence_block shows within its character budget."""
    n, chars = 0, 0
    for line in text.split("\n"):
        if chars + len(line) > budget:
            break
        chars += len(line) + 1
        n += 1
    return n


# ---------------------------------------------------------------------------
# Per-claim reconstruction
# ---------------------------------------------------------------------------
def build_claim(ds, cond, rec, i, claim, raw_by_slot, display, cache, auto_token, exposed):
    sid = rec["session_id"]
    mapping = parse(rec["evidence_id_mapping"])
    parsed, unparsed = pk.parse_spans(claim)
    ev_ids = list(claim.get("evidence_ids", []) or [])
    text = claim.get("claim", "") or ""

    # Span diagnostics
    spans, gen_summary_cites, e0_beyond, out_of_range, cross_slot, phantom = [], [], 0, 0, 0, []
    for p in parsed:
        slot = p["slot"]
        n = len(raw_by_slot.get(slot, [])) if slot in mapping else None
        info = {**p, "in_mapping": slot in mapping, "n_raw": n}
        if p["end_slot"] != slot:
            cross_slot += 1
        if slot not in mapping:
            phantom.append(slot)
        elif n is not None:
            beyond = [k for k in range(p["a"], p["b"] + 1) if not 1 <= k <= n]
            info["n_beyond"] = len(beyond)
            out_of_range += bool(beyond) or p["b"] < p["a"]
            d = display.get(slot)
            if slot == "E0":
                e0_beyond += bool(beyond)
            elif d and d["summary"] is not None and d["summary_address"] is not None:
                # genuine numbered summary citation: the span covers the displayed summary line N+1
                if p["a"] <= n + 1 <= p["b"] and d["summary_visible"]:
                    gen_summary_cites.append(slot)
        spans.append(info)

    j0 = pk.legacy_evidence(claim, mapping, raw_by_slot)
    js = pk.source_aware_evidence(claim, mapping, raw_by_slot)
    jc_extra = {s: display[s]["summary"] for s in set(gen_summary_cites)}
    jc = pk.legacy_evidence(claim, mapping, raw_by_slot, extra_last_line=jc_extra) if jc_extra else j0

    # Sources referenced by the claim = evidence_ids plus span slots, restricted to the mapping
    referenced = [s for s in sorted(set(ev_ids) | {p["slot"] for p in parsed}, key=lambda s: (len(s), s))
                  if s in mapping]
    unreferenced_mentions = sorted({m for m in re.findall(r"\bE[0-5]\b", text)} - set(referenced))
    avail = [(s, display[s]["summary"], display[s]["summary_address"]) for s in referenced
             if display.get(s) and display[s]["summary"] is not None and display[s]["summary_visible"]]
    ja = None if js is None else (js + ("\n\n" + pk.derived_context(avail) if avail else ""))

    # Published decision and whether it was an automatic (no-call) outcome
    key = f"{sid}|{i}"
    published = cache.get(key)
    automatic = j0 is None

    def req(policy, ev):
        if ev is None:
            return None
        return pk.request_hash(JUDGE_MODEL, JUDGE_TEMPERATURE, LEGACY_MAX_COMPLETION_TOKENS, JUDGE_SYSTEM,
                               judge_prompt(text, ev), policy)

    row = {
        "claim_id": f"{ds}|{cond}|{sid}|{i}", "dataset": ds, "condition": cond, "session_id": sid, "claim_index": i,
        "type": claim.get("type"), "claim_sha": pk.sha(text), "claim_chars": len(text),
        "evidence_ids": ev_ids, "evidence_spans": claim.get("evidence_spans", []),
        "n_spans": len(claim.get("evidence_spans", []) or []), "unparsed_spans": unparsed,
        "phantom_slots": phantom, "cross_slot_ranges": cross_slot, "out_of_range_spans": out_of_range,
        "e0_beyond_last_line": e0_beyond,
        "summary_mention": bool(STRUCTURAL_WORDING.search(text)),
        "genuine_summary_citation_slots": sorted(set(gen_summary_cites)),
        "referenced_slots": referenced, "unreferenced_slot_mentions": unreferenced_mentions,
        "ja_gen_summary_slots": [s for s, _, _ in avail],
        "published_cache_file": None, "published_key": key, "published_decision": published,
        "automatic_outcome": automatic,
        "exposed_previously": (ds, cond, sid, i) in exposed,
        "packets": {
            "J0": None if j0 is None else {"sha": pk.sha(j0), "chars": len(j0), "lines": j0.count("\n") + 1},
            "JS": None if js is None else {"sha": pk.sha(js), "chars": len(js)},
            "JC": None if jc is None else {"sha": pk.sha(jc), "chars": len(jc), "changed": jc != j0},
            "JA_gen": None if ja is None else {"sha": pk.sha(ja), "chars": len(ja), "equals_JS": ja == js},
        },
        "request_sha": {"J0": req("J0", j0), "JS": req("JS", js), "JC": req("JC", jc), "JA_gen": req("JA_gen", ja)},
        "_spans": spans,
    }
    # v4 (7.4 / 8.1): complete cited evidence with typed records, plus uncited generation context
    js4_recs = pk.cited_records_v4(claim, mapping, raw_by_slot, display)
    ctx4 = [] if js4_recs is None else pk.context_records_v4(js4_recs, referenced, display)
    js4 = None if js4_recs is None else pk.render_v4(js4_recs)
    ja4 = None if js4_recs is None else pk.render_v4(js4_recs, ctx4)
    row["v4"] = {
        "JS-cited-v4": None if js4 is None else {"sha": pk.sha(js4), "chars": len(js4)},
        "JA-gen-v4": None if ja4 is None else {"sha": pk.sha(ja4), "chars": len(ja4), "equals_JS": ja4 == js4},
        "derived_cited_slots": [] if js4_recs is None else [r["slot"] for r in js4_recs if r["type"] == "derived_cited"],
        "context_slots": [r["slot"] for r in ctx4],
        "flags": [] if js4_recs is None else [r["flag"] for r in js4_recs if r["type"] == "flag"],
    }
    texts = {"J0": j0, "JS": js, "JC": jc, "JA_gen": ja, "JS-cited-v4": js4, "JA-gen-v4": ja4,
             "_records_v4": {"cited": js4_recs, "context": ctx4}}
    return row, texts


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Judge-validation packet reconstruction")
    ap.add_argument("--split-protocol", choices=["legacy", "screener"], default="legacy")
    configure(ap.parse_args().split_protocol)
    t_start = time.time()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / stamp
    out.mkdir(parents=True, exist_ok=False)
    log(f"[OK] output: {out.relative_to(REPO_ROOT)}")

    exposed = set()
    for p in EXPOSED_KEYS:
        for x in json.load(open(p, encoding="utf-8")):
            cond = "rag_on" if x["cond"] == "ref_rag_on" else x["cond"]
            exposed.add((x["ds"], cond, x["sid"], x["i"]))

    rows_all, texts_all, frames, checks, provenance = [], {}, {}, [], {}
    for ds in ("BGL", "HDFS"):
        recs = {cond: frame_records(ds, cond) for d, cond in FRAMES if d == ds}
        sample = next(iter(recs.values()))[2]
        needed, retrieved = set(sample), set()
        for cond, (rows, _, _) in recs.items():
            for r in rows:
                for slot, eid in parse(r["evidence_id_mapping"]).items():
                    if slot != "E0":
                        retrieved.add(eid)
                        needed.add(eid[2:])
        log(f"[{ds}] {len(sample)} sample sessions, {len(retrieved)} retrieved documents, {len(needed)} raw sessions")
        t0 = time.time()
        raw = extract_bgl(needed) if ds == "BGL" else extract_hdfs(needed)
        log(f"[{ds}] raw lines extracted in {time.time() - t0:.0f}s")
        t0 = time.time()
        docs, n_docs = load_store_docs(ds, retrieved)
        log(f"[{ds}] evidence store: {len(docs)}/{len(retrieved)} documents found ({n_docs} in store), "
            f"{time.time() - t0:.0f}s")
        norm = get_normalizer(ds)

        # Store/raw alignment and summary recomputation for every retrieved document
        align = Counter()
        doc_info = {}
        for eid in sorted(retrieved):
            d = docs.get(eid)
            r = raw.get(eid[2:], [])
            if d is None or not r or any(x is None for x in r):
                align["missing_doc_or_raw"] += 1
                continue
            lines = d["text"].split("\n")
            has_sum = lines[-1].startswith(pk.SUMMARY_PREFIX)
            body = lines[:-1] if has_sum else lines
            same_len = len(body) == len(r)
            same_text = same_len and all(norm.normalize_line(a)[0] == b for a, b in zip(r, body))
            recomputed = norm.structural_summary(type("S", (), {"lines": r})())
            align["docs"] += 1
            align["summary_present"] += has_sum
            align["line_count_match"] += same_len
            align["normalized_text_match"] += same_text
            align["summary_matches_recomputed"] += has_sum and recomputed == lines[-1]
            align["summary_count_ne_1"] += sum(l.startswith(pk.SUMMARY_PREFIX) for l in lines) != (1 if has_sum else 0)
            doc_info[eid] = {"lines": lines, "has_summary": has_sum, "n_raw": len(r),
                             "visible": visible_lines(d["text"], MAX_EVIDENCE_CHARS),
                             "visible_c6": visible_lines("\n".join(body), MAX_EVIDENCE_CHARS),
                             "chars": len(d["text"])}
        provenance[ds] = {"store_alignment": dict(align)}
        log(f"[{ds}] store alignment: {dict(align)}")
        checks.append((f"{ds}: every retrieved document has raw lines and a store entry",
                       align["missing_doc_or_raw"] == 0, dict(align)))
        checks.append((f"{ds}: store lines = normalize_line(raw) for every retrieved document",
                       align["normalized_text_match"] == align["docs"], None))
        if ds == "HDFS":
            checks.append(("HDFS: every store document ends with one STRUCTURAL line equal to the recomputed summary",
                           align["summary_matches_recomputed"] == align["docs"] and align["summary_count_ne_1"] == 0,
                           None))
        else:
            checks.append(("BGL: no store document has a STRUCTURAL line", align["summary_present"] == 0, None))

        for cond, (rows, src, _) in recs.items():
            cache, cache_p, auto_token = frame_cache(ds, cond)
            frame_rows, n_claims = [], 0
            types = Counter()
            for rec in rows:
                sid = rec["session_id"]
                mapping = parse(rec["evidence_id_mapping"])
                expl = parse(rec["explanation"])
                claims = expl.get("claims", []) or []
                e0_raw = raw[sid]
                raw_by_slot = {"E0": e0_raw, **{s: raw.get(e[2:], []) for s, e in mapping.items() if s != "E0"}}
                # Generation-era display of every slot
                display = {}
                if ds == "HDFS" and cond != "c6_no_structural":
                    e0_sum = norm.structural_summary(type("S", (), {"lines": e0_raw})())
                    e0_disp = norm.normalize_lines(e0_raw).normalized_text.split("\n")
                else:
                    e0_sum, e0_disp = None, (norm.normalize_lines(e0_raw).normalized_text.split("\n")
                                            if ds == "HDFS" else e0_raw)
                e0_block = format_query_session_with_lines(e0_disp, MAX_E0_CHARS, 0.3, structural_summary=e0_sum)
                display["E0"] = {"summary": e0_sum, "summary_address": None,
                                 "summary_visible": e0_sum is not None and e0_block.endswith(e0_sum),
                                 "truncated": "lines omitted" in e0_block}
                for s, e in mapping.items():
                    if s == "E0":
                        continue
                    di = doc_info.get(e)
                    if di is None:
                        display[s] = None
                        continue
                    if cond == "c6_no_structural" or not di["has_summary"]:
                        display[s] = {"summary": None, "summary_address": None, "summary_visible": False,
                                      "truncated": (di["visible_c6"] if cond == "c6_no_structural"
                                                    else di["visible"]) < di["n_raw"]}
                    else:
                        n = di["n_raw"]
                        display[s] = {"summary": di["lines"][-1], "summary_address": f"{s}-L{n + 1}",
                                      "summary_visible": di["visible"] >= n + 1, "truncated": di["visible"] < n + 1}
                for i, c in enumerate(claims):
                    row, texts = build_claim(ds, cond, rec, i, c, raw_by_slot, display, cache, auto_token, exposed)
                    row["published_cache_file"] = str(cache_p.relative_to(REPO_ROOT))
                    row["display_truncated_slots"] = sorted(s for s, d in display.items() if d and d["truncated"])
                    row["e0_summary_available"] = display["E0"]["summary"] is not None
                    frame_rows.append(row)
                    texts_all[row["claim_id"]] = texts
                    types[c.get("type")] += 1
                    n_claims += 1
            # Session-level type completeness
            per_sess = defaultdict(Counter)
            for r in frame_rows:
                per_sess[r["session_id"]][r["type"]] += 1
            missing_type = Counter()
            duplicate_type = Counter()
            for sid in [r["session_id"] for r in rows]:
                for t in ("observation", "pattern_match", "contrast"):
                    k = per_sess[sid][t]
                    missing_type[t] += k == 0
                    duplicate_type[t] += k > 1
            # Cache identity
            keys = {r["published_key"] for r in frame_rows}
            missing_cache = sum(r["published_decision"] is None for r in frame_rows)
            extra_cache = len(set(cache) - keys)
            auto_mismatch = sum((r["published_decision"] == auto_token) != r["automatic_outcome"]
                                for r in frame_rows if auto_token == "NO_STRUCTURAL")
            auto_but_yes = sum(r["automatic_outcome"] and r["published_decision"] == "YES" for r in frame_rows)
            # Published mean faithfulness (identity check against Table 17, not a comparison)
            sess = defaultdict(list)
            for r in frame_rows:
                sess[r["session_id"]].append(r["published_decision"] == "YES")
            faith = sum(sum(v) / len(v) for v in sess.values()) / len(sess) if sess else None
            frames[f"{ds}/{cond}"] = {
                "source": str(src.relative_to(REPO_ROOT)), "source_sha256": file_sha(src),
                "judge_cache": str(cache_p.relative_to(REPO_ROOT)), "judge_cache_sha256": file_sha(cache_p),
                "sessions": len(rows), "sessions_in_rq2_sample": len({r["session_id"] for r in rows} & set(sample)),
                "claims": n_claims, "claims_by_type": dict(types),
                "sessions_missing_type": dict(missing_type), "sessions_duplicate_type": dict(duplicate_type),
                "cache_missing": missing_cache, "cache_extra_keys": extra_cache,
                "automatic_outcomes": sum(r["automatic_outcome"] for r in frame_rows),
                "automatic_token": auto_token, "automatic_token_mismatch": auto_mismatch,
                "automatic_but_published_yes": auto_but_yes,
                "published_mean_faithfulness": round(faith, 4) if faith is not None else None,
                "created_at_range": [min(str(r.get("created_at")) for r in rows),
                                     max(str(r.get("created_at")) for r in rows)],
            }
            rows_all.extend(frame_rows)
            log(f"[{ds}/{cond}] {len(rows)} sessions, {n_claims} claims, faithfulness {faith:.3f}")

    # ------------------------------------------------------------------
    # Counts, integrity checks
    # ------------------------------------------------------------------
    def cnt(pred, by=("dataset", "condition", "type")):
        c = Counter()
        for r in rows_all:
            if pred(r):
                c["/".join(str(r[k]) for k in by)] += 1
        return dict(sorted(c.items()))

    inventory = {
        "claims": cnt(lambda r: True),
        "automatic_outcome": cnt(lambda r: r["automatic_outcome"]),
        "unparsed_span": cnt(lambda r: bool(r["unparsed_spans"])),
        "phantom_slot": cnt(lambda r: bool(r["phantom_slots"])),
        "cross_slot_range": cnt(lambda r: r["cross_slot_ranges"] > 0),
        "out_of_range_span": cnt(lambda r: r["out_of_range_spans"] > 0),
        "e0_beyond_last_line": cnt(lambda r: r["e0_beyond_last_line"] > 0),
        "summary_mention": cnt(lambda r: r["summary_mention"]),
        "genuine_summary_citation": cnt(lambda r: bool(r["genuine_summary_citation_slots"])),
        "mention_without_genuine_citation": cnt(lambda r: r["summary_mention"]
                                                and not r["genuine_summary_citation_slots"]),
        "JC_changed": cnt(lambda r: bool(r["packets"]["JC"] and r["packets"]["JC"]["changed"])),
        "JA_gen_differs_from_JS": cnt(lambda r: bool(r["packets"]["JA_gen"])
                                      and not r["packets"]["JA_gen"]["equals_JS"]),
        "JA_gen_with_E0_summary": cnt(lambda r: "E0" in r["ja_gen_summary_slots"]),
        "JA_gen_with_retrieved_summary": cnt(lambda r: any(s != "E0" for s in r["ja_gen_summary_slots"])),
        "unreferenced_slot_mention": cnt(lambda r: bool(r["unreferenced_slot_mentions"])),
        "display_truncated": cnt(lambda r: bool(r["display_truncated_slots"])),
        "exposed_previously": cnt(lambda r: r["exposed_previously"]),
    }

    def ok(name, cond, detail=None):
        checks.append((name, bool(cond), detail))

    expect = dict(EXPECT)
    for k, n in expect.items():
        ok(f"{k}: {n} sessions, all in the RQ2 sample", frames[k]["sessions"] == n
           and frames[k]["sessions_in_rq2_sample"] == n, frames[k]["sessions"])
        ok(f"{k}: every claim has a published cache decision and the cache has no extra keys",
           frames[k]["cache_missing"] == 0 and frames[k]["cache_extra_keys"] == 0,
           [frames[k]["cache_missing"], frames[k]["cache_extra_keys"]])
        ok(f"{k}: no automatic outcome is published as YES", frames[k]["automatic_but_published_yes"] == 0)
    for k in ("BGL/c1_norag_e0only", "HDFS/c1_norag_e0only", "HDFS/c6_no_structural") + (
            () if ROUND["protocol"] == "legacy" else ("BGL/rag_on", "HDFS/rag_on")):
        ok(f"{k}: J0 is None exactly where the cache says NO_STRUCTURAL (reconstruction reproduces the "
           f"published automatic outcomes)", frames[k]["automatic_token_mismatch"] == 0,
           frames[k]["automatic_token_mismatch"])
    for k, v in PUBLISHED.items():
        ok(f"{k}: cache reproduces the published Table 17 faithfulness {v:.3f} (identity check)",
           abs(frames[k]["published_mean_faithfulness"] - v) < (5e-4 if ROUND["protocol"] == "legacy" else 6e-5), frames[k]["published_mean_faithfulness"])

    js_raw_equal = js_no_summary = js_no_label = ja_c6_bgl = jc_scope = e0_never_jc = True
    for r in rows_all:
        t = texts_all[r["claim_id"]]
        if (t["J0"] is None) != (t["JS"] is None):
            js_raw_equal = False
        elif t["J0"] is not None and pk.raw_from_js(t["JS"]) != t["J0"].split("\n"):
            js_raw_equal = False
        if t["JS"] is not None:
            js_no_summary &= pk.SUMMARY_PREFIX not in t["JS"]
            headers = "\n".join(l for l in t["JS"].split("\n") if l.startswith(("[", "COVERAGE")))
            js_no_label &= not re.search(r"label|anomal|normal", headers, re.I)
        if r["dataset"] == "BGL" or r["condition"] == "c6_no_structural":
            ja_c6_bgl &= t["JA_gen"] == t["JS"]
        changed = t["JC"] != t["J0"]
        jc_scope &= changed == bool(r["genuine_summary_citation_slots"]) or (t["J0"] is None and not changed)
        e0_never_jc &= "E0" not in r["genuine_summary_citation_slots"]
    ok("JS raw content equals J0 raw content for every claim (same lines, same order)", js_raw_equal)
    ok("JS contains no STRUCTURAL summary line", js_no_summary)
    ok("JS adds no class-label wording", js_no_label)
    ok("JA-gen equals JS for every BGL claim and every HDFS C6 claim", ja_c6_bgl)
    ok("JC differs from J0 exactly for claims with a genuine numbered summary citation", jc_scope)
    ok("No E0 summary is ever treated as a cited line (no E0-L(N+1) restoration)", e0_never_jc)

    # v4 checks (render JS-cited-v4 / JA-gen-v4)
    v4 = Counter()
    for r in rows_all:
        t = texts_all[r["claim_id"]]
        recs, ctx = t["_records_v4"]["cited"], t["_records_v4"]["context"]
        if (recs is None) != (t["J0"] is None):
            v4["none_mismatch"] += 1
            continue
        if recs is None:
            continue
        v4["claims"] += 1
        v4["raw_ne_J0"] += pk.raw_lines_from_records(recs) != t["J0"].split("\n")
        cited = [x["slot"] for x in recs if x["type"] == "derived_cited"]
        v4["cited_summary_dup"] += len(cited) != len(set(cited))
        v4["cited_ne_genuine"] += sorted(set(cited)) != r["genuine_summary_citation_slots"]
        v4["e0_cited"] += "E0" in cited
        v4["c6_or_bgl_summary"] += (r["dataset"] == "BGL" or r["condition"] == "c6_no_structural") and bool(cited or ctx)
        v4["context_dup_of_cited"] += bool(set(cited) & {x["slot"] for x in ctx})
        v4["e0_context_numbered"] += any(x["slot"] == "E0" and "unnumbered" not in x["where"] for x in ctx)
        v4["false_not_in_source"] += "not in the source" in t["JS-cited-v4"]
        v4["legend_missing"] += not (t["JS-cited-v4"].startswith(pk.ROLE_LEGEND)
                                     and t["JA-gen-v4"].startswith(pk.ROLE_LEGEND))
        v4["js_prefix_of_ja"] += not t["JA-gen-v4"].startswith(t["JS-cited-v4"])
        v4["ja_ne_js_when_no_ctx"] += (not ctx) and t["JA-gen-v4"] != t["JS-cited-v4"]
        v4["context_label_in_js"] += pk.CONTEXT_LABEL in t["JS-cited-v4"][len(pk.ROLE_LEGEND):]
        v4["cross_slot_flagged"] += r["cross_slot_ranges"] > 0 and "cross_slot_range" in r["v4"]["flags"]
        v4["cross_slot_total"] += r["cross_slot_ranges"] > 0
    ok("v4: JS-cited-v4 exists exactly where J0 exists", v4["none_mismatch"] == 0)
    ok("v4: typed raw records equal J0 lines for every claim (derived records excluded)", v4["raw_ne_J0"] == 0,
       v4["raw_ne_J0"])
    ok("v4: every genuine cited summary appears once, and only genuine ones appear",
       v4["cited_summary_dup"] == 0 and v4["cited_ne_genuine"] == 0, dict(v4))
    ok("v4: E0 summary is never a cited record; when given as context it is unnumbered",
       v4["e0_cited"] == 0 and v4["e0_context_numbered"] == 0)
    ok("v4: no summary of any kind for BGL or C6 claims (C6 JA-gen-v4 = JS-cited-v4)", v4["c6_or_bgl_summary"] == 0)
    ok("v4: no context summary duplicates a cited summary", v4["context_dup_of_cited"] == 0)
    ok("v4: no 'not in the source' wording", v4["false_not_in_source"] == 0)
    ok("v4: same role legend opens JS and JA-gen; JA-gen = JS + context block only",
       v4["legend_missing"] == 0 and v4["js_prefix_of_ja"] == 0 and v4["ja_ne_js_when_no_ctx"] == 0
       and v4["context_label_in_js"] == 0)
    ok("v4: the malformed cross-slot citation is flagged" if ROUND["protocol"] == "legacy" else
       "v4: every malformed cross-slot citation is flagged",
       v4["cross_slot_flagged"] == v4["cross_slot_total"] == 1 if ROUND["protocol"] == "legacy"
       else v4["cross_slot_flagged"] == v4["cross_slot_total"],
       [v4["cross_slot_flagged"], v4["cross_slot_total"]])

    # Identity / deduplication
    dedup = {}
    for pol in ("J0", "JS", "JC", "JA_gen"):
        hs = [r["request_sha"][pol] for r in rows_all if r["request_sha"][pol]]
        dedup[pol] = {"requests": len(hs), "unique": len(set(hs))}
    hdfs_ragon = [r for r in rows_all if r["dataset"] == "HDFS" and r["condition"] == "rag_on"]
    dedup["HDFS_rag_on_JA_gen_not_equal_JS"] = sum(not r["packets"]["JA_gen"]["equals_JS"]
                                                   for r in hdfs_ragon if r["packets"]["JA_gen"])

    # Packet sizes (characters and cl100k tokens as an offline proxy; GPT-4.1 uses o200k)
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        tok = lambda s: len(enc.encode(s))  # noqa: E731
    except Exception:  # noqa: BLE001
        tok = lambda s: len(s) // 4  # noqa: E731
    # Claim tokens (claim text is not stored in texts_all)
    claim_tok = {}
    for ds, cond in FRAMES:
        rows, _, _ = frame_records(ds, cond)
        for rec in rows:
            for i, c in enumerate(parse(rec["explanation"]).get("claims", []) or []):
                claim_tok[f"{ds}|{cond}|{rec['session_id']}|{i}"] = tok(c.get("claim", "") or "")
    size_summary = {}
    for r in rows_all:
        g = f"{r['dataset']}/{r['condition']}"
        size_summary.setdefault(g, defaultdict(list))
        t = texts_all[r["claim_id"]]
        for pol in ("J0", "JS", "JA_gen"):
            if t[pol] is not None:
                size_summary[g][f"{pol}_request_tokens"].append(
                    tok(JUDGE_SYSTEM) + tok(judge_prompt(" ", t[pol])) + claim_tok[r["claim_id"]])
                size_summary[g][f"{pol}_evidence_lines"].append(t[pol].count("\n") + 1)
        for pol in ("JC", "JS-cited-v4", "JA-gen-v4"):
            if t[pol] is not None:
                user = templates.TEMPLATES[templates.POLICY_TEMPLATE[pol]].format(evidence_text=t[pol], claim_text=" ")
                size_summary[g][f"{pol}_request_tokens"].append(
                    tok(templates.SYSTEM) + tok(user) + claim_tok[r["claim_id"]])

    def stats(v):
        v = sorted(v)
        if not v:
            return None
        q = lambda p: v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]  # noqa: E731
        return {"n": len(v), "mean": round(sum(v) / len(v), 1), "median": q(0.5), "p90": q(0.9), "max": v[-1],
                "sum": sum(v)}
    sizes_out = {g: {k: stats(v) for k, v in d.items()} for g, d in size_summary.items()}

    # ------------------------------------------------------------------
    # Write artifacts
    # ------------------------------------------------------------------
    with open(out / "claims_inventory.jsonl", "w", encoding="utf-8") as f:
        for r in rows_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "packets.jsonl", "w", encoding="utf-8") as f:
        for cid, t in texts_all.items():
            v3 = {k: t[k] for k in ("J0", "JS", "JC", "JA_gen")}
            f.write(json.dumps({"claim_id": cid, "render_version": pk.RENDER_VERSION, **v3}, ensure_ascii=False) + "\n")
    with open(out / "packets_v4.jsonl", "w", encoding="utf-8") as f:
        for cid, t in texts_all.items():
            f.write(json.dumps({"claim_id": cid, "render_versions": {"JS-cited-v4": pk.JS_V4, "JA-gen-v4": pk.JA_V4},
                                "J0": t["J0"], "JC": t["JC"], "JS-cited-v4": t["JS-cited-v4"],
                                "JA-gen-v4": t["JA-gen-v4"], "records": t["_records_v4"]},
                               ensure_ascii=False) + "\n")
    manifest = {
        "created": stamp, "script": "pipelines/r2_judge_validation/reconstruct_packets.py",
        "split_protocol": ROUND["protocol"],
        "render_version": pk.RENDER_VERSION, "render_versions_v4": [pk.JS_V4, pk.JA_V4],
        "role_legend_sha256": pk.sha(pk.ROLE_LEGEND),
        "git_head": git("rev-parse", "HEAD"), "git_status_src": git("status", "--short", "src", "pipelines"),
        "code_versions": {
            "normalizer_prompt_builder_last_commit": git("log", "-1", "--format=%h %ci",
                                                         "--", "src/normalizer.py", "src/prompt_builder.py"),
            "src_diff_23f8dfb_to_HEAD_normalizer_prompt_builder_evidence_store":
                git("diff", "--stat", "23f8dfb", "HEAD", "--", "src/normalizer.py", "src/prompt_builder.py",
                    "src/evidence_store.py") or "(none)",
            "rq2_fair_baselines_first_commit": git("log", "--diff-filter=A", "--format=%h %ci", "--",
                                                   "pipelines/rq2_fair_baselines.py"),
        },
        "inputs": {str(p.relative_to(REPO_ROOT)): file_sha(p) for p in
                   [FULL_RUN["BGL"], FULL_RUN["HDFS"], NORAG["BGL"], NORAG["HDFS"], PAPER_JUDGE["BGL"],
                    PAPER_JUDGE["HDFS"], STORE["BGL"], STORE["HDFS"], LOGS["BGL"], LOGS["HDFS"], *EXPOSED_KEYS]},
        "frames": frames, "provenance": provenance, "inventory": inventory, "dedup": dedup,
        "packet_sizes_cl100k_proxy": sizes_out,
        "checks": [{"check": n, "ok": o, "detail": d} for n, o, d in checks],
        "runtime_s": round(time.time() - t_start, 1),
    }
    json.dump(manifest, open(out / "manifest.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    n_fail = sum(not o for _, o, _ in checks)
    for n, o, d in checks:
        log(f"[{'OK' if o else 'FAIL'}] {n}" + (f" ({d})" if not o and d is not None else ""))
    log(f"[{'OK' if not n_fail else 'WARN'}] {len(checks) - n_fail}/{len(checks)} checks passed; "
        f"{len(rows_all)} claims; runtime {time.time() - t_start:.0f}s; {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

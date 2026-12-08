"""
Round-2 offline criterion-impact inventory (action plan 27.2/27.3). Read-only; no labels, no judge data, no network.

Builds one auditable row for every fixed claim view (350 Stage-1 + 90 Stage-2 = 440 views of 350 distinct claims)
from the immutable sample, the delivered keys and bundle items, and the LOCKED rater snapshots and adjudicator C's
recorded texts in the label store. For each view it lists POSSIBLE rule-impact flags (plan 27.2 item 4), each with
the quoted rater/adjudicator sentence that triggered it. Flags come from automatic phrase matching (English and
Chinese) and are candidates for joint review, never confirmed criterion effects or new labels.

Excluded on purpose: judge decisions, judge agreement, analysis outputs, the 17.6 diagnostic-membership field and
answer-entry timestamps. No proposed label, score prediction or ranking by benefit is produced.

Inputs are opened read-only (SQLite with mode=ro&immutable=1; no analyzer or label_store import, which could create
tables). Outputs go to a NEW timestamped folder results/r2_judge_validation/guide_clarification_inventory/<ts>/;
an existing folder is never reused or overwritten.

Usage:
  ~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/criterion_inventory.py
"""

import hashlib
import json
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "criterion-inventory-v1-20261120"
REPO = Path(__file__).resolve().parents[2]
R2 = REPO / "results/r2_judge_validation"
ANN = R2 / "annotation"
INPUTS = {
    "sample": R2 / "sample/sample.json",
    "key_A_stage1": ANN / "keys/key_rater_A_stage1.json",
    "key_B_stage1": ANN / "keys/key_rater_B_stage1.json",
    "key_A_stage2": ANN / "keys/key_rater_A_stage2_r1.json",
    "key_B_stage2": ANN / "keys/key_rater_B_stage2_r1.json",
    "items_A_stage1": ANN / "rater_bundles/rater_A/stage1/data/items.jsonl",
    "items_B_stage1": ANN / "rater_bundles/rater_B/stage1/data/items.jsonl",
    "items_A_stage2": ANN / "rater_bundles/rater_A/stage2_r1/data/items.jsonl",
    "items_B_stage2": ANN / "rater_bundles/rater_B/stage2_r1/data/items.jsonl",
    "label_store": ANN / "store/labels.sqlite",
    "guide_clarified_draft": REPO / "thesis/revision_notes/round2_annotation_guide_clarified_draft_20261120.md",
}
OUT_ROOT = R2 / "guide_clarification_inventory"
SAMPLE_FIELDS = ("dataset", "condition", "session_id", "type", "stratum", "panel_stage2", "summary_mention",
                 "genuine_cited_summary")  # in_17_6_diagnostic (judge diagnostic membership) deliberately omitted
FLAGS = ("GENERATED_NAME_REQUIRES_LITERAL_OR_LOOKUP", "RAW_FACT_REQUIRES_SUMMARY",
         "EXPLICIT_COMPUTED_OUTPUT_NEEDS_EVIDENCE", "REFERENCE_LABEL_REQUIRES_INCIDENT_CERTIFICATION",
         "LOCAL_VS_SESSION_SCOPE", "ORDER_OR_CAUSALITY", "MISSING_SOURCE", "OTHER_OR_UNCLEAR")
OBJECTION_LABELS = ("unsupported", "unable_to_assess")


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------------------------------------------
# Phrase matching. Patterns are deliberately simple and documented in summary.json/README; they find CANDIDATE
# objections in the recorded text. A match is not a semantic adjudication.
ABSENT = (r"(not appear|never appear|does not appear|absent|not (?:been )?(?:supplied|provided|shown|given|included)|"
          r"no (?:\w+ ){0,3}(?:definition|mapping|rule|lookup|summary|summaries|classification)|missing|lacks?|without|"
          r"undefined|not defined|缺|未提供|未見|未給|沒有|無(?!法)|並無|不存在)")
SIG_TOKEN = r"[A-Z][A-Z0-9]+(?:_[A-Z0-9]+)*__[A-Z0-9_]+"
TAG_TOKEN = r"\b[A-Z]{3,}(?:_[A-Z]{2,})+\b"
PATTERNS = {
    "name": re.compile(r"(signature|命名|簽章|分類依據|分類結果|映射|mapping|taxonomy|歸屬|" + SIG_TOKEN + r")", re.I),
    "summary": re.compile(r"(summary|summaries|STRUCTURAL|摘要|標籤|tag\b|tags\b|derived)", re.I),
    "reference": re.compile(r"(retrieval role|confirmed anomal|anomaly incident|incident occurred|error-free|"
                            r"non-alert[- ]label|anomaly-labeled .*?(?:do not|does not|cannot)|label alone|"
                            r"檢索角色|異常標記|異常標籤|正常標籤|無錯誤|不代表.*?(?:異常|事件)|確認.*?異常)", re.I),
    "scope": re.compile(r"(session-wide|entire (?:E\d|session)|whole session|across the session|uniqueness|"
                        r"partial (?:E\d )?coverage|only \d+ (?:of|/) ?\d+|\b\d+ of \d+ raw lines|overgeneraliz|"
                        r"in general|all normal|normal flow|typical|僅展示|部分|整個|整體 session|全部 session|"
                        r"一般|典型|正常流程|未展示其他|無法確認.*?(?:multiple|多筆|唯一|僅)|唯一)", re.I),
    "order": re.compile(r"(causa|causes?\b|caused\b|\border\b|ordering|sequence|alternat|consecutive|interleav|"
                        r"temporal|precede|因果|順序|先後|交替|導致|造成|連續)", re.I),
    # whole source not supplied; partial coverage of a supplied source belongs to LOCAL_VS_SESSION_SCOPE
    "source": re.compile(r"(\bE\d(?:\s*(?:[-–~至]|to|and)\s*E\d)?\b(?:\s+(?:is|are))?\s+(?:not (?:supplied|provided|"
                         r"given|included)|missing|omitted)|(?:missing|no|without)\s+(?:evidence (?:for|from) )?E\d"
                         r"(?!-L|\s*(?:derived|summary|STRUCTURAL|'s))|(?:缺少|缺乏|未提供|沒有|無)\s*E\d(?!-L|\s*(?:的|摘要|STRUCTURAL))|E\d(?:\s*[-–~至]\s*E\d)?\s*(?:未提供|缺失))", re.I),
}
DOUBT = re.compile(r"(\bnot\b|\bno\b|cannot|can't|does not|do not|unsupported|lack|insufficient|overgeneraliz|"
                   r"contradict|未|不|無法|沒有|缺|並非|非)", re.I)
COMPUTED_CLAIM = re.compile(r"(STRUCTURAL|summary|summaries|\b[a-z_]+=\d+|" + TAG_TOKEN + r")")


def sentences(text):
    parts = re.split(r"(?<=[.。;；!?！？])\s+|(?<=[。；])|\n+", text or "")
    return [p.strip() for p in parts if p and p.strip()]


def flag_text(text, claim):
    """Return {flag: [sentence, ...]} for one recorded text. Nonexclusive. Uses the claim only to separate an
    explicit computed-output claim (flag 3) from a raw-fact claim (flag 2)."""
    out = defaultdict(list)
    claim_computed = bool(COMPUTED_CLAIM.search(claim or ""))
    for s in sentences(text):
        absent = re.search(ABSENT, s, re.I) is not None
        if PATTERNS["name"].search(s) and absent:
            out["GENERATED_NAME_REQUIRES_LITERAL_OR_LOOKUP"].append(s)
        if PATTERNS["summary"].search(s) and absent:
            out["EXPLICIT_COMPUTED_OUTPUT_NEEDS_EVIDENCE" if claim_computed else "RAW_FACT_REQUIRES_SUMMARY"].append(s)
        if PATTERNS["reference"].search(s):
            out["REFERENCE_LABEL_REQUIRES_INCIDENT_CERTIFICATION"].append(s)
        doubt = DOUBT.search(s) is not None
        if PATTERNS["scope"].search(s) and doubt:
            out["LOCAL_VS_SESSION_SCOPE"].append(s)
        if PATTERNS["order"].search(s) and doubt:
            out["ORDER_OR_CAUSALITY"].append(s)
        if PATTERNS["source"].search(s):
            out["MISSING_SOURCE"].append(s)
    return {k: list(dict.fromkeys(v)) for k, v in out.items()}


def clip(s, n=400):
    return s if len(s) <= n else s[: n - 3] + "..."


# ----------------------------------------------------------------------------------------------------------------
def load_items(p):
    return {it["item_id"]: it for it in (json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()
                                         if x.strip())}


def build(blockers):
    sample = json.loads(INPUTS["sample"].read_text(encoding="utf-8"))
    claims = {c["claim_id"]: c for c in sample["claims"]}
    keys = {(r, st): json.loads(INPUTS[f"key_{r}_stage{st}"].read_text(encoding="utf-8")) for r in "AB" for st in (1, 2)}
    items = {(r, st): load_items(INPUTS[f"items_{r}_stage{st}"]) for r in "AB" for st in (1, 2)}
    con = sqlite3.connect(f"file:{INPUTS['label_store']}?mode=ro&immutable=1", uri=True)
    con.row_factory = sqlite3.Row

    snaps, snap_info = {}, {}
    for st, table in ((1, "stage1_snapshots"), (2, "stage2_snapshots")):
        for r in "AB":
            row = con.execute(f"SELECT * FROM {table} WHERE rater=?", (r,)).fetchone()
            if row is None:
                blockers.append(f"missing {table} for rater {r}")
                continue
            ok = sha_text(row["labels_json"]) == row["labels_sha256"]
            if not ok:
                blockers.append(f"{table} rater {r}: labels_json hash mismatch")
            snaps[(r, st)] = json.loads(row["labels_json"])
            snap_info[f"stage{st}_{r}"] = {"labels_sha256": row["labels_sha256"], "n_items": row["n_items"],
                                           "locked_at": row["locked_at"], "hash_ok": ok}
    sets = {}
    for row in con.execute("SELECT set_id, stage, basis_json, basis_sha256 FROM adj_sets_v2"):
        if row["stage"] in sets:
            blockers.append(f"more than one adjudication set for stage {row['stage']}")
        basis = json.loads(row["basis_json"])
        for r in "AB":
            if basis["snapshot_sha256"].get(r) != snap_info.get(f"stage{row['stage']}_{r}", {}).get("labels_sha256"):
                blockers.append(f"set {row['set_id']}: pinned snapshot of rater {r} differs from the locked snapshot")
        sets[row["stage"]] = (row["set_id"], basis)

    def latest(table, set_id, cid, cols):
        return con.execute(f"SELECT {cols} FROM {table} WHERE set_id=? AND claim_id=? AND adjudicator='C' "
                           "ORDER BY revision DESC LIMIT 1", (set_id, cid)).fetchone()

    rows = []
    for st in (1, 2):
        kA, kB = keys[("A", st)]["items"], keys[("B", st)]["items"]
        if set(kA) != set(kB) or any(kA[i]["claim_id"] != kB[i]["claim_id"] or
                                     kA[i]["packet_sha256"] != kB[i]["packet_sha256"] for i in kA):
            blockers.append(f"stage {st}: rater A and B keys differ")
        set_id, basis = sets.get(st, (None, {"disagreements": {}}))
        for item_id in sorted(kA, key=lambda i: kA[i]["position"]):
            k = kA[item_id]
            cid = k["claim_id"]
            c = claims.get(cid)
            itA, itB = items[("A", st)].get(item_id), items[("B", st)].get(item_id)
            if c is None:
                blockers.append(f"{item_id}: claim {cid} not in the frozen sample")
                continue
            if itA is None or itB is None:
                blockers.append(f"{item_id}: missing from a delivered bundle")
                continue
            if any(itA.get(f) != itB.get(f) for f in ("claim", "evidence", "packet_sha256")):
                blockers.append(f"{item_id}: rater A and B bundle items differ")  # not_before is rater-specific
            if sha_text(itA["evidence"]) != k["packet_sha256"] or itA["packet_sha256"] != k["packet_sha256"]:
                blockers.append(f"{item_id}: packet hash mismatch")
            row = {"view_id": f"S{st}|{cid}", "stage": st, "reference": "HS" if st == 1 else "HA-gen",
                   "item_id": item_id, "claim_id": cid, "claim_index": int(cid.rsplit("|", 1)[1]),
                   **{f: c[f] for f in SAMPLE_FIELDS}, "bundle_position": k["position"],
                   "claim_sha256": sha_text(itA["claim"]), "packet_sha256": k["packet_sha256"],
                   "claim": itA["claim"],
                   "evidence_pointer": f"rater_bundles/rater_A/{'stage1' if st == 1 else 'stage2_r1'}/data/items.jsonl"
                                       f"#{item_id}"}
            raters = {}
            for r in "AB":
                s = snaps.get((r, st), {}).get(item_id)
                if s is None or s["claim_id"] != cid:
                    blockers.append(f"{item_id}: no locked snapshot entry for rater {r}")
                    continue
                lab = con.execute("SELECT label, rationale, evidence_notes, rec_sha256, packet_sha256 FROM labels "
                                  "WHERE rater=? AND stage=? AND item_id=? AND revision=?",
                                  (r, st, item_id, s["revision"])).fetchone()
                if lab is None or lab["rec_sha256"] != s["rec_sha256"] or lab["label"] != s["label"] or \
                        lab["packet_sha256"] != k["packet_sha256"]:
                    blockers.append(f"{item_id}: rater {r} snapshot revision does not match the label record")
                    continue
                raters[r] = {"label": lab["label"], "revision": s["revision"], "rec_sha256": lab["rec_sha256"],
                             "rationale": lab["rationale"], "evidence_notes": lab["evidence_notes"]}
            row["rater_A"], row["rater_B"] = raters.get("A"), raters.get("B")
            disagree = cid in basis["disagreements"]
            if raters.get("A") and raters.get("B") and (raters["A"]["label"] != raters["B"]["label"]) != disagree:
                blockers.append(f"{item_id}: disagreement set membership does not match the snapshots")
            adj = None
            if disagree:
                fin = latest("adjudication_v2", set_id, cid, "label, note, revision, item_id")
                bl = latest("adj_blind", set_id, cid, "label, rationale, evidence_notes, revision, item_id")
                if fin is None or bl is None or fin["item_id"] != item_id or bl["item_id"] != item_id:
                    blockers.append(f"{item_id}: adjudication record missing or bound to another item")
                else:
                    adj = {"set_id": set_id, "adjudicator": "C",
                           "blind": {"label": bl["label"], "revision": bl["revision"], "rationale": bl["rationale"],
                                     "evidence_notes": bl["evidence_notes"]},
                           "final": {"label": fin["label"], "revision": fin["revision"], "note": fin["note"]}}
            row["adjudication"] = adj if disagree else "not applicable (raters agreed)"
            if raters.get("A") and raters.get("B"):
                if not disagree:
                    row["original_final_reference"], row["reference_source"] = raters["A"]["label"], "rater agreement"
                elif adj:
                    row["original_final_reference"], row["reference_source"] = adj["final"]["label"], \
                        f"adjudicator C final ({set_id})"
                else:
                    row["original_final_reference"], row["reference_source"] = None, "unresolved"
            # flags
            texts = []
            for r in "AB":
                if raters.get(r):
                    texts.append((f"rater_{r}", raters[r]["label"], raters[r]["rationale"] + "\n" +
                                  raters[r]["evidence_notes"]))
            if adj:
                texts.append(("C_blind", adj["blind"]["label"], adj["blind"]["rationale"] + "\n" +
                              adj["blind"]["evidence_notes"]))
                texts.append(("C_final", adj["final"]["label"], adj["final"]["note"]))
            flags = defaultdict(list)
            for src, lab, txt in texts:
                found = flag_text(txt, itA["claim"])
                ctx = "objection" if lab in OBJECTION_LABELS else "mention_in_supported_rationale"
                for f, sents in found.items():
                    flags[f].append({"source": src, "source_label": lab, "context": ctx,
                                     "quotes": [clip(x) for x in sents[:3]], "n_matching_sentences": len(sents)})
                specific = [f for f, s in found.items() if s]
                if lab in OBJECTION_LABELS and not specific:
                    flags["OTHER_OR_UNCLEAR"].append({
                        "source": src, "source_label": lab, "context": "objection",
                        "quotes": [clip(x) for x in sentences(txt)[:2]], "n_matching_sentences": 0,
                        "note": "objection with no phrase-matched category; needs joint reading"})
            if COMPUTED_CLAIM.search(itA["claim"]):
                row["claim_text_computed_output_terms"] = sorted(set(m.group(0) for m in
                                                                     COMPUTED_CLAIM.finditer(itA["claim"])))[:12]
            row["flags"] = {f: flags[f] for f in FLAGS if flags.get(f)}
            row["objection_flags"] = sorted({f for f, v in flags.items() if any(e["context"] == "objection" for e in v)})
            row["flag_status"] = ("phrase-matched candidates; unconfirmed; joint review required"
                                  if row["flags"] else "no phrase match (no apparent impact found by matching)")
            rows.append(row)
    return rows, snap_info, {st: s[0] for st, s in sets.items()}


def checks(rows, blockers):
    ids = Counter(r["view_id"] for r in rows)
    s1 = {r["claim_id"]: r for r in rows if r["stage"] == 1}
    s2 = [r for r in rows if r["stage"] == 2]
    leak = [r["view_id"] for r in rows if isinstance(r["adjudication"], dict) and
            not r["adjudication"]["set_id"].startswith(f"S{r['stage']}-")]
    out = {
        "n_views": len(rows), "n_stage1": len(s1), "n_stage2": len(s2), "n_distinct_claims": len({r["claim_id"] for r in rows}),
        "each_view_once": all(v == 1 for v in ids.values()),
        "stage2_claims_map_to_stage1": all(r["claim_id"] in s1 for r in s2),
        "stage2_claim_text_equals_stage1": all(r["claim_sha256"] == s1[r["claim_id"]]["claim_sha256"]
                                               for r in s2 if r["claim_id"] in s1),
        "stage2_packets_differ_from_stage1": all(r["packet_sha256"] != s1[r["claim_id"]]["packet_sha256"]
                                                 for r in s2 if r["claim_id"] in s1),
        "stage2_all_panel": all(r["panel_stage2"] is True for r in s2),
        "adjudication_stage_set_leaks": leak,
        "unresolved_references": sum(r.get("original_final_reference") is None for r in rows),
        "blockers": blockers,
    }
    if out["n_views"] != 440 or out["n_stage1"] != 350 or out["n_stage2"] != 90 or out["n_distinct_claims"] != 350:
        blockers.append("universe size differs from 350 + 90 = 440 views of 350 claims")
    return out


def counts(rows):
    by = defaultdict(Counter)
    for r in rows:
        keys = {"all": "all", "stage": f"S{r['stage']}", "stage/dataset/condition/type":
                f"S{r['stage']}/{r['dataset']}/{r['condition']}/{r['type']}",
                "stage/rater_A": f"S{r['stage']}/A={r['rater_A']['label'] if r['rater_A'] else None}",
                "stage/rater_B": f"S{r['stage']}/B={r['rater_B']['label'] if r['rater_B'] else None}",
                "stage/final": f"S{r['stage']}/final={r.get('original_final_reference')}"}
        for dim, val in keys.items():
            c = by[f"{dim}::{val}"]
            c["views"] += 1
            c["any_flag"] += bool(r["flags"])
            c["any_objection_flag"] += bool(r["objection_flags"])
            for f in FLAGS:
                c[f"flag:{f}"] += f in r["flags"]
                c[f"objection:{f}"] += f in r["objection_flags"]
    combos = Counter("+".join(r["objection_flags"]) or "(none)" for r in rows)
    return {k: dict(v) for k, v in sorted(by.items())}, dict(combos.most_common())


def dependency_map(rows):
    """Which reported domains depend on views carrying objection flags. Counts only; no metric is recomputed."""
    def summ(sel):
        return {"views": len(sel), "views_with_objection_flag": sum(bool(r["objection_flags"]) for r in sel),
                "by_flag": {f: sum(f in r["objection_flags"] for r in sel) for f in FLAGS},
                "by_final_reference": dict(Counter(str(r.get("original_final_reference")) for r in sel)),
                "views_with_objection_flag_by_final_reference":
                    dict(Counter(str(r.get("original_final_reference")) for r in sel if r["objection_flags"]))}
    s1 = [r for r in rows if r["stage"] == 1]
    s2 = [r for r in rows if r["stage"] == 2]
    dm = {"support_rate_domains (human support per stratum; HS for Stage 1, HA-gen for Stage 2)": {},
          "error_rate_domains (FAR/FRR use the human reference of each stratum; primary = contrast cells)": {},
          "paired_HDFS_family_domains": {}}
    for st, sel in (("HS", s1), ("HA-gen", s2)):
        for stratum in sorted({r["stratum"] for r in sel}):
            dm["support_rate_domains (human support per stratum; HS for Stage 1, HA-gen for Stage 2)"][
                f"{st}:{stratum}"] = summ([r for r in sel if r["stratum"] == stratum])
    for cell in ("BGL/c1_norag_e0only/contrast", "BGL/rag_on/contrast", "HDFS/c1_norag_e0only/contrast",
                 "HDFS/rag_on/contrast"):
        dm["error_rate_domains (FAR/FRR use the human reference of each stratum; primary = contrast cells)"][
            f"primary HS:{cell}"] = summ([r for r in s1 if r["stratum"] == cell])
    rag_panel = [r for r in s1 if r["dataset"] == "HDFS" and r["condition"] == "rag_on" and r["panel_stage2"]]
    c6 = [r for r in s1 if r["condition"] == "c6_no_structural"]
    pair_keys = {(r["session_id"], r["type"]) for r in rag_panel}
    dm["paired_HDFS_family_domains"] = {
        "RAG-on HS (panel, Stage 1)": summ(rag_panel),
        "RAG-on HA-gen (panel, Stage 2)": summ(s2),
        "C6 HS (Stage 1)": summ(c6),
        "pairs: C6 sessions/types matching the RAG-on panel": len({(r["session_id"], r["type"]) for r in c6} & pair_keys),
        "pairs with an objection flag on either side (C6 HS or RAG-on HS)": sum(
            1 for k in pair_keys if any(r["objection_flags"] for r in rag_panel + c6
                                        if (r["session_id"], r["type"]) == k)),
        "pairs with an objection flag on either side (C6 HS or RAG-on HA-gen)": sum(
            1 for k in pair_keys if any(r["objection_flags"] for r in s2 + c6 if (r["session_id"], r["type"]) == k)),
    }
    return dm


LIMITATIONS = [
    "Flags come from automatic English/Chinese phrase matching over the recorded rationales, evidence notes and "
    "adjudicator texts. They are candidates, not semantic adjudications; false positives (e.g. a sentence that "
    "mentions order or a summary while accepting it) and false negatives (objections phrased differently) are "
    "expected. Every flag carries its quoted sentence for joint review.",
    "A flag in a supported rationale is recorded with context 'mention_in_supported_rationale'; only flags in "
    "unsupported/unable_to_assess texts count as objections.",
    "Flag 2 versus flag 3 is decided only by whether the claim text contains explicit computed-output terms "
    "(STRUCTURAL, summary, key=value counts or upper-case rule-tag tokens). A claim may still assert computed "
    "output in other words, or mention a tag descriptively.",
    "OTHER_OR_UNCLEAR marks an objection with no phrase-matched category; it is not a claim that no criterion "
    "issue exists.",
    "No judge decision, judge agreement, analysis output, 17.6 diagnostic membership or answer-entry timestamp is "
    "read into the rows. No new label, predicted change or benefit ranking is produced.",
    "Stage-1 and Stage-2 views of the same claim are separate rows (different evidence packets and references); "
    "the 440 rows are not 440 independent claims.",
]


def main():
    t0 = time.time()
    for name, p in INPUTS.items():
        if not p.exists():
            sys.exit(f"[FAIL] missing input {name}: {p}")
    before = {k: sha_file(p) for k, p in INPUTS.items()}
    blockers = []
    rows, snap_info, set_ids = build(blockers)
    chk = checks(rows, blockers)
    cnt, combos = counts(rows)
    dm = dependency_map(rows)
    after = {k: sha_file(p) for k, p in INPUTS.items()}
    if before != after:
        blockers.append("an input changed during the run")
    ts = time.strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / ts
    out.mkdir(parents=True, exist_ok=False)  # never reuse or overwrite an earlier inventory
    code_sha = sha_file(Path(__file__))
    inv = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    summary = {"version": VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "code_sha256": code_sha,
               "input_sha256": before, "inputs_unchanged_after_run": before == after,
               "locked_snapshots": snap_info, "adjudication_sets": set_ids, "checks": chk,
               "flag_definitions": {
                   "GENERATED_NAME_REQUIRES_LITERAL_OR_LOOKUP": "sentence mentions a signature/name/mapping/"
                       "classification (or a COMPONENT__ERROR token) together with absence wording",
                   "RAW_FACT_REQUIRES_SUMMARY": "sentence mentions a summary/tag/STRUCTURAL with absence wording, and "
                       "the claim text has no explicit computed-output term",
                   "EXPLICIT_COMPUTED_OUTPUT_NEEDS_EVIDENCE": "same sentence test, and the claim text contains an "
                       "explicit computed-output term (STRUCTURAL, summary, key=value, rule-tag token)",
                   "REFERENCE_LABEL_REQUIRES_INCIDENT_CERTIFICATION": "sentence argues that retrieval/label roles do "
                       "not establish an incident, anomaly or error-free behavior",
                   "LOCAL_VS_SESSION_SCOPE": "sentence about partial coverage, session-wide counts/uniqueness or "
                       "generalization to normal sessions, together with negation/doubt wording",
                   "ORDER_OR_CAUSALITY": "sentence about cause, order, sequence or alternation, together with "
                       "negation/doubt wording",
                   "MISSING_SOURCE": "sentence states that a named source Ek is not supplied/shown or missing",
                   "OTHER_OR_UNCLEAR": "objection with none of the above matched"},
               "patterns": {k: v.pattern for k, v in PATTERNS.items()} | {"absence": ABSENT, "doubt": DOUBT.pattern,
                                                                          "computed_claim": COMPUTED_CLAIM.pattern},
               "counts": cnt, "objection_flag_combinations": combos, "dependency_map": dm,
               "limitations": LIMITATIONS, "runtime_seconds": None}
    summary["runtime_seconds"] = round(time.time() - t0, 2)
    files = {"inventory.jsonl": inv, "summary.json": json.dumps(summary, ensure_ascii=False, indent=1)}
    for name, text in files.items():
        tmp = out / (name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out / name)
    out_hash = {n: sha_file(out / n) for n in files}
    readme = f"""# Criterion-impact inventory ({VERSION})

Action plan 27.2/27.3. Private author/coder record; not rater-facing. Not committed.

- Created: {summary['created']}; runtime {summary['runtime_seconds']} s (single run, no checkpoint needed).
- Code: `pipelines/r2_judge_validation/criterion_inventory.py` (SHA-256 `{code_sha}`).
- Command: `~/miniforge3/envs/llm/bin/python pipelines/r2_judge_validation/criterion_inventory.py`
- Universe: {chk['n_views']} views ({chk['n_stage1']} Stage-1 HS + {chk['n_stage2']} Stage-2 HA-gen) of {chk['n_distinct_claims']} distinct claims.
- Blockers: {len(blockers)}{'' if not blockers else ' -> see summary.json checks.blockers'}.

## Read-only inputs (SHA-256, unchanged after the run: {summary['inputs_unchanged_after_run']})

""" + "\n".join(f"- `{p.relative_to(REPO)}` `{before[k]}`" for k, p in INPUTS.items()) + f"""

The label store is opened with `mode=ro&immutable=1`; no analyzer or label_store module is imported.

## Outputs (SHA-256)

- `inventory.jsonl` `{out_hash['inventory.jsonl']}`: one row per view, including unflagged rows. Fields: identity
  (stage, view/item/claim/session IDs, dataset, condition, type, stratum, claim and packet SHA-256, exact claim, evidence
  pointer), both raters' locked snapshot labels with exact rationale/evidence notes, the original final reference and
  its source, adjudicator C's blind and final texts where a disagreement existed, and `flags` with quoted sentences.
- `summary.json` `{out_hash['summary.json']}`: identity checks, input hashes, flag definitions and patterns, counts by
  stage/dataset/condition/type and original labels, flag combinations, dependency map, limitations.

## Method and limits

Flags are automatic phrase matches (English and Chinese) and remain unconfirmed candidates; see summary.json
`limitations`. No judge data, new label, predicted change, metric recomputation or ranking is produced.

## Rerun / resumption

The run takes seconds and has no partial state. A rerun always writes a NEW timestamped folder (`mkdir` with
`exist_ok=False`) and never overwrites this one; with unchanged inputs and code it reproduces identical rows.
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(f"[{'OK' if not blockers else 'WARN'}] {len(rows)} views -> {out} ({summary['runtime_seconds']} s; "
          f"blockers {len(blockers)})")
    for b in blockers[:20]:
        print("[WARN]", b)
    return out


if __name__ == "__main__":
    main()

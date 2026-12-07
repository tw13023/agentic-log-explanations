"""Step 0 of the rationale comparison (read-only; no API call).

Joins the Section 41 grader-extension decisions (GPT-4.1 and GPT-6.1 Sol, 440 views each) with the human
reference and the rationales recorded at lock time: rater A and B snapshot revisions and, for adjudicated
claims, adjudicator C's blind rationale and final note. Exports every view, a review sheet of the views where
at least one grader disagrees with the human reference, an empty coding sheet and keyword hits.

Keyword hits are transparent regular-expression matches used only to sort and browse rationales. They ignore
negation ("does not claim uniqueness" still hits QUANTIFIER) and are NOT reason codes. Final codes must be
assigned by a human coder using the draft codebook.

Integrity checks (fail closed):
- every snapshot is read through label_store.snapshot (hash-verified) and its revision/rec_sha256 must match
  the stored label row whose rationale is exported;
- the human reference recomputed from the locked snapshots and the stage-bound adjudication set must equal the
  'human' column of decisions.csv for all 440 views;
- rater A and B bundles must hold identical claim text and packet hashes for every item.

Inputs are opened read-only; outputs go to a new timestamped directory.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import label_store as ls  # noqa: E402

R2 = REPO_ROOT / "results/r2_judge_validation"
DEFAULT_DECISIONS = R2 / "grader_extension_20261121/analysis_20261121_093145/decisions.csv"
DEFAULT_STORE = R2 / "annotation/store/labels.sqlite"
BUNDLES = R2 / "annotation/rater_bundles"
STAGE_DIR = {1: "stage1", 2: "stage2_r1"}
MODELS = {"gpt-4.1-2025-04-14": "gpt41", "gpt-6.1-sol": "sol"}
TO_BIN = {"supported": "YES", "unsupported": "NO"}

# Keyword families for browsing only (Chinese A/B rationales, English C rationales). Not reason codes.
KEYWORDS = {
    "MISSING_SOURCE": r"未提供|未附|未包含|不存在|沒有提供|缺少|缺乏|不在.{0,6}證據|not (?:supplied|provided|shown|present|included)|absent|missing|no E5|without E5",
    "COUNT": r"數量|次數|筆數|幾筆|\d+\s*筆|計數|exactly|\bcount|number of|\btimes\b",
    "QUANTIFIER": r"唯一|全部|所有|整個|每一|皆|一律|只有|僅有|\bonly\b|\ball\b|entire|every|unique|always",
    "ORDER": r"順序|之前|之後|先於|後續|交錯|交替|連續|時間|\border\b|before|after|alternat|sequence|consecutive|precede|follow",
    "CAUSAL_OR_INFERENCE": r"因果|導致|造成|原因|推論|推斷|意味|暗示|代表|cause|caus|indicat|infer|impl|suggest|reason",
    "SIGNATURE_NAME": r"名稱|命名|簽章|簽名|signature|分類|類別|mapping|對應表|taxonomy|[A-Z]+__[A-Z_]+",
    "SUMMARY_OR_TAG": r"摘要|summary|summaries|\btag|標籤|STRUCTURAL|HAS_EXCEPTION|BLOCK_DELETION|INCOMPLETE_PIPELINE|EXCESS_REPLICATION",
    "NORMAL_REFERENCE": r"正常|非警示|normal|non-alert|\bE5\b",
    "PARTIAL_SUPPORT": r"部分|局部|不足以|不完全|只支持|partial|partly|insufficient|not enough|only part",
}
KEYWORD_RE = {k: re.compile(v, re.IGNORECASE) for k, v in KEYWORDS.items()}


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(cond, msg):
    if not cond:
        raise SystemExit(f"[FAIL] {msg}")


def read_items(stage):
    """Claim text and packet hash per item_id; A and B bundles must agree exactly."""
    out = {}
    for rater in ("A", "B"):
        path = BUNDLES / f"rater_{rater}" / STAGE_DIR[stage] / "data/items.jsonl"
        with open(path, encoding="utf-8") as fh:
            items = {r["item_id"]: (r["claim"], r["packet_sha256"]) for r in map(json.loads, fh)}
        if out:
            require(items == out, f"rater A and B stage-{stage} bundles differ")
        out = items
    return out


def human_records(con, stage):
    """Per claim: A/B snapshot label and rationale, reference label and source, C blind and final records."""
    snaps = {r: ls.snapshot(con, r, stage) for r in ("A", "B")}
    require(all(snaps.values()), f"stage {stage}: both rater snapshots must be locked")
    adj, set_id = ls.adjudicated(con, stage)
    require(set_id is not None, f"stage {stage}: no adjudication set bound to the locked snapshots")
    recs = defaultdict(dict)
    for rater, snap in snaps.items():
        for item_id, v in snap["items"].items():
            row = con.execute("SELECT label, rationale, evidence_notes, rec_sha256 FROM labels WHERE rater=? AND "
                              "stage=? AND item_id=? AND revision=?", (rater, stage, item_id, v["revision"])).fetchone()
            require(row is not None and row["rec_sha256"] == v["rec_sha256"] and row["label"] == v["label"],
                    f"stage {stage} rater {rater} item {item_id}: snapshot does not match the stored label row")
            recs[v["claim_id"]].update({"item_id": item_id, f"{rater}_label": v["label"],
                                        f"{rater}_rationale": row["rationale"] or "",
                                        f"{rater}_evidence_notes": row["evidence_notes"] or ""})
    blind = {r["claim_id"]: r for r in con.execute(
        "SELECT claim_id, label, rationale, evidence_notes FROM adj_blind WHERE set_id=? AND stage=? ORDER BY revision",
        (set_id, stage))}
    final = {r["claim_id"]: r for r in con.execute(
        "SELECT claim_id, label, note FROM adjudication_v2 WHERE set_id=? AND stage=? ORDER BY revision", (set_id, stage))}
    for cid, rec in recs.items():
        if rec["A_label"] == rec["B_label"]:
            rec["human_ref"], rec["ref_source"] = rec["A_label"], "A=B"
        else:
            require(cid in adj, f"stage {stage} claim {cid}: A/B disagree but no adjudication")
            rec["human_ref"], rec["ref_source"] = adj[cid], "C"
        b, f = blind.get(cid), final.get(cid)
        rec.update({"C_blind_label": b["label"] if b else "", "C_blind_rationale": (b["rationale"] or "") if b else "",
                    "C_blind_evidence_notes": (b["evidence_notes"] or "") if b else "",
                    "C_final_label": f["label"] if f else "", "C_final_note": (f["note"] or "") if f else ""})
    return recs, set_id, {r: s["sha"] for r, s in snaps.items()}


def outcome(human_bin, decision):
    if decision == human_bin:
        return "OK"
    return "FA" if decision == "YES" else "FR"  # false acceptance / false rejection relative to the human reference


def keyword_hits(text):
    return [k for k, rx in KEYWORD_RE.items() if rx.search(text or "")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", default=str(DEFAULT_DECISIONS))
    ap.add_argument("--store", default=str(DEFAULT_STORE))
    ap.add_argument("--out-root", default=str(R2 / "rationale_comparison"))
    a = ap.parse_args()

    con = sqlite3.connect(f"file:{a.store}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    humans, sets, snap_sha, items = {}, {}, {}, {}
    for stage in (1, 2):
        humans[stage], sets[stage], snap_sha[stage] = human_records(con, stage)
        items[stage] = read_items(stage)
    con.close()

    with open(a.decisions, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    views = {}
    for r in rows:
        key = (int(r["stage"]), r["claim_id"])
        v = views.setdefault(key, {k: r[k] for k in ("stage", "dataset", "condition", "type", "partition",
                                                     "claim_id", "session_id", "policy", "human")})
        require(r["model"] in MODELS and r["status"] == "ok", f"unexpected model/status in {key}")
        v[MODELS[r["model"]]] = r["decision"]
    require(len(views) == 440 and all("gpt41" in v and "sol" in v for v in views.values()), "expected 440 complete views")

    out_rows = []
    for (stage, cid), v in sorted(views.items(), key=lambda kv: (kv[0][0], kv[1]["dataset"], kv[1]["condition"],
                                                                  kv[1]["type"], kv[0][1])):
        h = humans[stage].get(cid)
        require(h is not None, f"stage {stage} claim {cid}: no human record")
        require(h["human_ref"] == v["human"], f"stage {stage} claim {cid}: recomputed reference "
                                              f"{h['human_ref']} != decisions.csv {v['human']}")
        claim, packet = items[stage][h["item_id"]]
        hb = TO_BIN[h["human_ref"]]
        o41, osol = outcome(hb, v["gpt41"]), outcome(hb, v["sol"])
        human_text = " ".join(h[k] for k in ("A_rationale", "A_evidence_notes", "B_rationale", "B_evidence_notes",
                                             "C_blind_rationale", "C_final_note"))
        out_rows.append({**{k: v[k] for k in ("stage", "dataset", "condition", "type", "partition", "claim_id",
                                              "session_id", "policy")},
                         "item_id": h["item_id"], "packet_sha256": packet, "human_ref": h["human_ref"],
                         "ref_source": h["ref_source"], "A_label": h["A_label"], "B_label": h["B_label"],
                         "C_blind_label": h["C_blind_label"], "C_final_label": h["C_final_label"],
                         "gpt41": v["gpt41"], "sol": v["sol"], "gpt41_outcome": o41, "sol_outcome": osol,
                         "pattern": f"GPT-4.1 {o41} / Sol {osol}", "any_disagreement": int(o41 != "OK" or osol != "OK"),
                         "keyword_hits": ";".join(keyword_hits(human_text)), "claim": claim,
                         **{k: h[k] for k in ("A_rationale", "A_evidence_notes", "B_rationale", "B_evidence_notes",
                                              "C_blind_rationale", "C_blind_evidence_notes", "C_final_note")}})

    out = Path(a.out_root) / f"step0_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)
    fields = list(out_rows[0].keys())
    with open(out / "views_all.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fields)
        w.writeheader()
        w.writerows(out_rows)
    dis = [r for r in out_rows if r["any_disagreement"]]
    code_cols = ["code_primary", "code_secondary", "criterion_issue_flag", "coder", "coder_note"]
    with open(out / "coding_sheet.csv", "w", encoding="utf-8-sig", newline="") as fh:
        keep = ["stage", "dataset", "condition", "type", "partition", "claim_id", "human_ref", "ref_source",
                "gpt41", "sol", "pattern", "keyword_hits"]
        w = csv.DictWriter(fh, keep + code_cols)
        w.writeheader()
        for r in dis:
            w.writerow({**{k: r[k] for k in keep}, **{c: "" for c in code_cols}})

    # Review sheet grouped by stage / dataset / condition / type / pattern.
    groups = defaultdict(list)
    for r in dis:
        groups[(r["stage"], r["dataset"], r["condition"], r["type"], r["pattern"])].append(r)
    lines = ["# Rationale review sheet: views where at least one grader disagrees with the human reference", "",
             f"Generated {datetime.now().isoformat(timespec='seconds')} by `export_rationale_comparison.py` (read-only).",
             "FA = grader YES, human unsupported. FR = grader NO, human supported. Human reference: locked A/B "
             "snapshot labels when they agree, otherwise C's final decision. Keyword hits are browsing aids, not codes.",
             "Evidence packets are not repeated here; look them up by item_id in the rater bundles.", ""]
    for g in sorted(groups):
        stage, ds, cond, typ, pat = g
        lines += [f"## Stage {stage} | {ds} {cond} | {typ} | {pat} ({len(groups[g])})", ""]
        for r in groups[g]:
            lines += [f"### {r['claim_id']} (item {r['item_id']}, {r['partition']})", "",
                      f"Human {r['human_ref']} via {r['ref_source']} (A {r['A_label']}, B {r['B_label']}"
                      + (f", C blind {r['C_blind_label']}, C final {r['C_final_label']}" if r["ref_source"] == "C" else "")
                      + f"). GPT-4.1 {r['gpt41']}; GPT-6.1 Sol {r['sol']}. Keyword hits: {r['keyword_hits'] or '-'}", "",
                      f"**Claim:** {r['claim']}", "",
                      f"- **A:** {r['A_rationale']}" + (f" _(evidence: {r['A_evidence_notes']})_" if r["A_evidence_notes"] else ""),
                      f"- **B:** {r['B_rationale']}" + (f" _(evidence: {r['B_evidence_notes']})_" if r["B_evidence_notes"] else "")]
            if r["ref_source"] == "C":
                lines += [f"- **C blind:** {r['C_blind_rationale']}", f"- **C final:** {r['C_final_note']}"]
            lines.append("")
    (out / "review_disagreements.md").write_text("\n".join(lines), encoding="utf-8")

    def table(subset):
        t = defaultdict(Counter)
        for r in subset:
            t[f"S{r['stage']} {r['dataset']} {r['condition']} {r['type']}"][r["pattern"]] += 1
        return {k: dict(v) for k, v in sorted(t.items())}

    kw = defaultdict(Counter)
    for r in dis:
        for k in (r["keyword_hits"].split(";") if r["keyword_hits"] else ["(none)"]):
            kw[f"{r['pattern']} | human {r['human_ref']}"][k] += 1
    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "read_only": True, "api_calls": 0,
        "inputs": {"decisions_csv": {"path": str(Path(a.decisions).relative_to(REPO_ROOT)), "sha256": sha_file(a.decisions)},
                   "labels_store_sha256_note": "store opened read-only; snapshot hashes below are verified",
                   "snapshot_sha256": {f"stage{s}": snap_sha[s] for s in (1, 2)},
                   "adjudication_sets": {f"stage{s}": sets[s] for s in (1, 2)},
                   "script_sha256": sha_file(__file__)},
        "checks": {"views": len(out_rows), "reference_matches_decisions_csv": True,
                   "snapshot_rows_match_label_rows": True, "A_B_bundles_identical": True},
        "n_disagreement_views": len(dis),
        "pattern_counts_all": dict(Counter(r["pattern"] for r in out_rows)),
        "pattern_by_cell_disagreements": table(dis),
        "keyword_hits_by_pattern_disagreements": {k: dict(v) for k, v in sorted(kw.items())},
        "keyword_patterns": KEYWORDS,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {len(out_rows)} views, {len(dis)} with a grader disagreement -> {out}")


if __name__ == "__main__":
    main()

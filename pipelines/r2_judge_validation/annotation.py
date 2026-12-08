"""
SUPERSEDED (plan 20.3 F5 / 21.2): replaced by make_notebook_bundles.py, rater_helper/round2_rater.py and
label_store.py. Kept unchanged below as the 17.8 record; do not use for the formal study.

Round-2 judge validation: blinded annotation packages, append-only labels, 48-hour check, adjudication, agreement
(action plan 7.1, 7.2, 8.3, 16.A10, 19.2 items 7-8).

Stage 1: one view per claim, JS-cited-v4 (complete cited evidence). Stage 2: JA-gen-v4 for the 90 HDFS RAG-on panel
claims, at least 48 hours after the same rater's Stage-1 label of that claim (checked from item timestamps).
Packages contain only item ID, evidence and claim text: no condition, judge decision, legacy score or other rater.
Answer keys (item -> claim/policy/packet hash) are written to a separate keys/ folder.

Item IDs are stable: S<stage>-<sha(sample_sha|claim_id|stage)[:12]>. Package order per rater is a seeded shuffle,
with Stage-1 panel items in the first block (8.3). Export never overwrites a different existing package. Label import
is append-only: a changed label for an item is stored as a new revision; originals are kept.

Usage (formal use only after Architect readiness signoff):
  python annotation.py export      --sample <sample.json> --recon <v4 run> --root <ann dir> --rater A --stage 1
  python annotation.py import      --root <ann dir> --rater A --stage 1 --file <filled.csv>
  python annotation.py interval    --root <ann dir> --rater A
  python annotation.py adjudication-sheet --root <ann dir> --stage 1
  python annotation.py import-adjudication --root <ann dir> --stage 1 --file <filled.csv>
  python annotation.py agreement   --root <ann dir> --stage 1
"""

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

LABELS = ("supported", "unsupported", "unable_to_assess")
POLICY = {1: "JS-cited-v4", 2: "JA-gen-v4"}
SEED = 20261117
MIN_GAP = timedelta(hours=48)
CSV_COLS = ["item_id", "claim", "evidence", "label", "rationale", "supporting_or_missing", "started_at",
            "finished_at"]


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def item_id(sample_sha, claim_id, stage):
    return f"S{stage}-" + hashlib.sha256(f"{sample_sha}|{claim_id}|{stage}".encode()).hexdigest()[:12]


def atomic_write(path, text):
    path = Path(path)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text, encoding="utf-8-sig" if path.suffix == ".csv" else "utf-8")
    tmp.replace(path)


def write_once(path, text):
    """Write a package/key file; refuse to overwrite different content."""
    path = Path(path)
    enc = "utf-8-sig" if path.suffix == ".csv" else "utf-8"
    if path.exists():
        if path.read_bytes() != text.encode(enc):
            raise SystemExit(f"[FAIL] {path} exists with different content; refusing to overwrite")
        return False
    atomic_write(path, text)
    return True


def export(sample_path, recon, root, rater, stage, texts=None):
    sample_raw = Path(sample_path).read_bytes()
    sample_sha = sha_bytes(sample_raw)
    sample = json.loads(sample_raw)
    claims = [c for c in sample["claims"] if stage == 1 or c["panel_stage2"]]
    if texts is None:
        texts = {}
        for x in open(Path(recon) / "packets_v4.jsonl", encoding="utf-8"):
            r = json.loads(x)
            texts[r["claim_id"]] = r
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from build_run_manifests import claim_texts
        texts["_claim_text"] = claim_texts()
    claim_text = texts.get("_claim_text", {})
    pol = POLICY[stage]
    items = []
    for c in claims:
        ev = texts[c["claim_id"]][pol]
        items.append({"item_id": item_id(sample_sha, c["claim_id"], stage), "claim_id": c["claim_id"],
                      "panel": c["panel_stage2"], "evidence": ev, "claim": claim_text.get(c["claim_id"], c.get("claim")),
                      "packet_sha256": hashlib.sha256(ev.encode("utf-8")).hexdigest()})
    rng = random.Random(f"{SEED}|{sample_sha}|{rater}|{stage}")
    first = [i for i in items if i["panel"]] if stage == 1 else items
    rest = [i for i in items if not i["panel"]] if stage == 1 else []
    rng.shuffle(first)
    rng.shuffle(rest)
    order = first + rest
    root = Path(root)
    (root / "packages").mkdir(parents=True, exist_ok=True)
    (root / "keys").mkdir(parents=True, exist_ok=True)
    pkg = "".join(json.dumps({"item_id": i["item_id"], "claim": i["claim"], "evidence": i["evidence"]},
                             ensure_ascii=False) + "\n" for i in order)
    rows = [CSV_COLS] + [[i["item_id"], i["claim"], i["evidence"], "", "", "", "", ""] for i in order]
    import io
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    key = {"sample_sha256": sample_sha, "stage": stage, "policy": pol, "rater": rater,
           "items": {i["item_id"]: {"claim_id": i["claim_id"], "packet_sha256": i["packet_sha256"],
                                    "panel": i["panel"], "position": n} for n, i in enumerate(order)}}
    w1 = write_once(root / "packages" / f"rater_{rater}_stage{stage}.jsonl", pkg)
    w2 = write_once(root / "packages" / f"rater_{rater}_stage{stage}.csv", buf.getvalue())
    w3 = write_once(root / "keys" / f"key_rater_{rater}_stage{stage}.json",
                    json.dumps(key, ensure_ascii=False, indent=1))
    print(f"[OK] rater {rater} stage {stage}: {len(order)} items ({'written' if w1 or w2 or w3 else 'unchanged'})")
    return key


def load_key(root, rater, stage):
    return json.loads((Path(root) / "keys" / f"key_rater_{rater}_stage{stage}.json").read_text(encoding="utf-8"))


def labels_path(root, rater, stage):
    return Path(root) / "labels" / f"rater_{rater}_stage{stage}.jsonl"


def read_labels(root, rater, stage):
    """Latest revision per item, plus the full history."""
    p = labels_path(root, rater, stage)
    hist = [json.loads(x) for x in open(p, encoding="utf-8")] if p.exists() else []
    latest = {}
    for h in hist:
        latest[h["item_id"]] = h
    return latest, hist


def import_labels(root, rater, stage, file):
    key = load_key(root, rater, stage)
    raw = Path(file).read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    latest, _ = read_labels(root, rater, stage)
    labels_path(root, rater, stage).parent.mkdir(parents=True, exist_ok=True)
    new, revised, skipped, bad = 0, 0, 0, []
    out = []
    for r in rows:
        iid, lab = r["item_id"].strip(), r["label"].strip().lower()
        if not lab:
            skipped += 1  # not yet labeled: partial work is fine
            continue
        if iid not in key["items"] or lab not in LABELS or not r["finished_at"].strip():
            bad.append(iid)
            continue
        rec = {"item_id": iid, "label": lab, "rationale": r["rationale"], "supporting_or_missing":
               r["supporting_or_missing"], "started_at": r["started_at"].strip(), "finished_at": r["finished_at"].strip(),
               "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "source_sha256": sha_bytes(raw)}
        old = latest.get(iid)
        if old and all(old[k] == rec[k] for k in ("label", "rationale", "supporting_or_missing", "started_at",
                                                  "finished_at")):
            continue
        rec["revision"] = (old["revision"] + 1) if old else 1
        new += old is None
        revised += old is not None
        out.append(rec)
    if bad:
        raise SystemExit(f"[FAIL] {len(bad)} rows have unknown item IDs, invalid labels or no finished_at: {bad[:5]}")
    with open(labels_path(root, rater, stage), "a", encoding="utf-8") as f:  # append-only
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
    print(f"[OK] rater {rater} stage {stage}: {new} new, {revised} revised (history kept), {skipped} unlabeled")
    return new, revised, skipped


def parse_t(s):
    return datetime.fromisoformat(s)


def interval_check(root, rater):
    """Stage-2 label of a claim must start >= 48 h after the same rater finished its Stage-1 label."""
    k1, k2 = load_key(root, rater, 1), load_key(root, rater, 2)
    l1, _ = read_labels(root, rater, 1)
    l2, _ = read_labels(root, rater, 2)
    first = {k1["items"][i]["claim_id"]: parse_t(v["finished_at"]) for i, v in l1.items()}
    viol, ok = [], 0
    for iid, v in l2.items():
        cid = k2["items"][iid]["claim_id"]
        if cid not in first or parse_t(v["started_at"]) - first[cid] < MIN_GAP:
            viol.append(iid)
        else:
            ok += 1
    print(f"[{'OK' if not viol else 'WARN'}] rater {rater}: {ok} Stage-2 labels respect 48 h, {len(viol)} do not")
    return viol


def stage2_ready(root, rater, at):
    """Claims whose Stage-1 label by this rater finished at least 48 h before `at`."""
    k1 = load_key(root, rater, 1)
    l1, _ = read_labels(root, rater, 1)
    return {k1["items"][i]["claim_id"] for i, v in l1.items() if at - parse_t(v["finished_at"]) >= MIN_GAP}


def pairs(root, stage, raters=("A", "B")):
    keys = {r: load_key(root, r, stage) for r in raters}
    labs = {r: read_labels(root, r, stage)[0] for r in raters}
    by_claim = defaultdict(dict)
    for r in raters:
        for iid, v in labs[r].items():
            by_claim[keys[r]["items"][iid]["claim_id"]][r] = v
    return by_claim


def adjudication_sheet(root, stage, raters=("A", "B")):
    """Disagreements with both rationales; no judge decision. Written to adjudication/ for the author."""
    bc = pairs(root, stage, raters)
    rows = [["claim_id", "label_" + raters[0], "rationale_" + raters[0], "label_" + raters[1],
             "rationale_" + raters[1], "adjudicated_label", "adjudication_note", "adjudicated_at"]]
    for cid, d in sorted(bc.items()):
        if len(d) == 2 and d[raters[0]]["label"] != d[raters[1]]["label"]:
            rows.append([cid, d[raters[0]]["label"], d[raters[0]]["rationale"], d[raters[1]]["label"],
                         d[raters[1]]["rationale"], "", "", ""])
    import io
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    p = Path(root) / "adjudication" / f"sheet_stage{stage}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(p, buf.getvalue())
    print(f"[OK] {len(rows) - 1} disagreements -> {p}")
    return p


def import_adjudication(root, stage, file):
    rows = list(csv.DictReader(Path(file).read_bytes().decode("utf-8-sig").splitlines()))
    p = Path(root) / "adjudication" / f"decisions_stage{stage}.jsonl"
    n = 0
    with open(p, "a", encoding="utf-8") as f:  # append-only; originals stay in labels/
        for r in rows:
            if r["adjudicated_label"].strip():
                if r["adjudicated_label"].strip() not in LABELS:
                    raise SystemExit(f"[FAIL] invalid adjudicated label for {r['claim_id']}")
                f.write(json.dumps({"claim_id": r["claim_id"], "label": r["adjudicated_label"].strip(),
                                    "note": r["adjudication_note"], "adjudicated_at": r["adjudicated_at"],
                                    "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                    "adjudicator": "author"}) + "\n")
                n += 1
    print(f"[OK] {n} adjudication decisions appended")


def agreement(root, stage, raters=("A", "B")):
    """Pre-adjudication agreement and Cohen's kappa over items labeled by both raters."""
    bc = pairs(root, stage, raters)
    both = [(d[raters[0]]["label"], d[raters[1]]["label"]) for d in bc.values() if len(d) == 2]
    if not both:
        return None
    n = len(both)
    po = sum(a == b for a, b in both) / n
    ca, cb = Counter(a for a, _ in both), Counter(b for _, b in both)
    pe = sum(ca[k] * cb[k] for k in LABELS) / n / n
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"[OK] stage {stage}: {n} items labeled by both; agreement {po:.3f}; kappa {kappa:.3f} (pre-adjudication)")
    return {"n": n, "agreement": po, "kappa": kappa}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "import", "interval", "adjudication-sheet", "import-adjudication",
                                    "agreement"])
    ap.add_argument("--sample")
    ap.add_argument("--recon")
    ap.add_argument("--root", required=True)
    ap.add_argument("--rater")
    ap.add_argument("--stage", type=int, choices=[1, 2])
    ap.add_argument("--file")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.sample, a.recon, a.root, a.rater, a.stage)
    elif a.cmd == "import":
        import_labels(a.root, a.rater, a.stage, a.file)
    elif a.cmd == "interval":
        interval_check(a.root, a.rater)
    elif a.cmd == "adjudication-sheet":
        adjudication_sheet(a.root, a.stage)
    elif a.cmd == "import-adjudication":
        import_adjudication(a.root, a.stage, a.file)
    elif a.cmd == "agreement":
        agreement(a.root, a.stage)


if __name__ == "__main__":
    main()

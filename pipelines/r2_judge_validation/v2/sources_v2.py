"""
Version-2 source views: the 440 ORIGINAL claim views (350 Stage-1 cited-evidence + 90 Stage-2 expanded-context),
read-only, with the exact claim text and evidence bytes that the original study delivered (plan 28.5 item 2).

Source of truth: the original private keys and the delivered rater-bundle items (both raters, every release), with
every packet hash checked against the key and against the other rater's copy. Optional cross-check against the
frozen packets_v4.jsonl and the original claim texts. Nothing is written. No label, rationale, adjudication, judge
field, 17.6 membership or inventory flag is read.
"""

import hashlib
import json
from pathlib import Path

SAMPLE_FIELDS = ("dataset", "condition", "session_id", "type", "stratum", "panel_stage2")


def _no_dup_pairs(pairs):
    keys = [k for k, _ in pairs]
    dup = {k for k in keys if keys.count(k) > 1}
    if dup:
        raise SystemExit(f"[FAIL] duplicate JSON keys {sorted(dup)[:3]}; original file not accepted")
    return dict(pairs)


def _json(raw):
    """json.loads that refuses duplicate object keys (a plain dict would silently keep the last one)."""
    return json.loads(raw, object_pairs_hook=_no_dup_pairs)


def _items(p):
    rows = [_json(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
    ids = [r["item_id"] for r in rows]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"[FAIL] {Path(p).name}: duplicate item rows {sorted(dup)[:3]}")
    return {r["item_id"]: r for r in rows}


def _sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_original_views(v1_ann, sample_path, raters=("A", "B"), expected=None):
    """Returns (views, provenance). views: list ordered by (stage, original key position); each view has view_id
    'S<stage>|<claim_id>', stage, claim_id, original_item_id, claim, evidence, packet_sha256 and sample metadata.
    Stops on any missing, duplicated or inconsistent identity (never repairs or invents a view): duplicate sample claim
    IDs, duplicate JSON keys or item rows, key rater/stage/release identity, and each original rater's Stage-1 set must
    equal the sample and its Stage-2 set must equal the sample's panel set exactly. `expected` = (n1, n2, n_total)."""
    v1_ann = Path(v1_ann)
    raw = Path(sample_path).read_bytes()
    sample = _json(raw)
    cids = [c["claim_id"] for c in sample["claims"]]
    dup = {c for c in cids if cids.count(c) > 1}
    if dup:
        raise SystemExit(f"[FAIL] frozen sample has duplicate claim IDs {sorted(dup)[:3]}")
    meta = {c["claim_id"]: c for c in sample["claims"]}
    panel = {c for c, m in meta.items() if m["panel_stage2"]}
    prov = {"sample_sha256": hashlib.sha256(raw).hexdigest(), "files": {}}
    views, problems = {}, []
    for stage, pat in ((1, "stage1"), (2, "stage2_r*")):
        per_rater = {}
        for r in raters:
            per = {}
            kps = sorted((v1_ann / "keys").glob(f"key_rater_{r}_{pat}.json"))
            if not kps:
                problems.append(f"rater {r}: no stage-{stage} key/release found")
            for kp in kps:
                key = _json(kp.read_text(encoding="utf-8"))
                if (key.get("rater"), key.get("stage")) != (r, stage) or kp.name != f"key_rater_{r}_{key.get('release')}.json":
                    problems.append(f"{kp.name}: key rater/stage/release identity differs from its file name")
                    continue
                prov["files"][str(kp.relative_to(v1_ann))] = hashlib.sha256(kp.read_bytes()).hexdigest()
                ip = v1_ann / "rater_bundles" / f"rater_{r}" / key["release"] / "data" / "items.jsonl"
                prov["files"][str(ip.relative_to(v1_ann))] = hashlib.sha256(ip.read_bytes()).hexdigest()
                items = _items(ip)
                if set(items) != set(key["items"]):
                    problems.append(f"{kp.name}: key and bundle items differ")
                for iid, k in key["items"].items():
                    it = items.get(iid)
                    if it is None:
                        continue
                    if _sha(it["evidence"]) != k["packet_sha256"] or it["packet_sha256"] != k["packet_sha256"]:
                        problems.append(f"{iid}: packet hash mismatch")
                    if k["claim_id"] in per:
                        problems.append(f"{k['claim_id']}: released twice to rater {r} in stage {stage}")
                    per[k["claim_id"]] = (iid, it["claim"], it["evidence"], k["packet_sha256"], k["position"],
                                          key["release"])
            per_rater[r] = per
        want = set(meta) if stage == 1 else panel
        for r in raters:
            got = set(per_rater[r])
            if got != want:
                problems.append(f"stage {stage}, rater {r}: {len(want - got)} expected views missing, "
                                f"{len(got - want)} unexpected views (must equal the "
                                f"{'sample' if stage == 1 else 'panel'} set exactly)")
        ref = per_rater[raters[0]]
        for r in raters[1:]:
            if set(per_rater[r]) != set(ref) or any(per_rater[r][c][:4] != ref[c][:4] for c in ref):
                problems.append(f"stage {stage}: raters {raters[0]} and {r} saw different views")
        for cid, (iid, claim, ev, psha, pos, rel) in ref.items():
            if cid not in meta:
                problems.append(f"{cid}: not in the frozen sample")
                continue
            vid = f"S{stage}|{cid}"
            views[vid] = {"view_id": vid, "stage": stage, "claim_id": cid, "original_item_id": iid, "claim": claim,
                          "evidence": ev, "packet_sha256": psha, "claim_sha256": _sha(claim),
                          **{f: meta[cid][f] for f in SAMPLE_FIELDS}}
    s1 = {v["claim_id"]: v for v in views.values() if v["stage"] == 1}
    for v in views.values():
        if v["stage"] == 2:
            o = s1.get(v["claim_id"])
            if o is None or o["claim"] != v["claim"] or not v["panel_stage2"]:
                problems.append(f"{v['view_id']}: Stage-2 view without its Stage-1 claim or not a panel claim")
            elif o["packet_sha256"] == v["packet_sha256"]:
                problems.append(f"{v['view_id']}: Stage-2 evidence equals Stage-1 evidence")
    if set(s1) != set(meta):
        problems.append("Stage-1 views do not cover the frozen sample exactly")
    if {v["claim_id"] for v in views.values() if v["stage"] == 2} != panel:
        problems.append("Stage-2 views do not equal the panel set of the frozen sample")
    if problems:
        raise SystemExit(f"[FAIL] original views inconsistent ({len(problems)}): {problems[:5]}")
    out = sorted(views.values(), key=lambda v: (v["stage"], v["view_id"]))
    prov["n_views"] = len(out)
    prov["n_stage1"] = sum(v["stage"] == 1 for v in out)
    prov["n_stage2"] = sum(v["stage"] == 2 for v in out)
    if expected is not None and (prov["n_stage1"], prov["n_stage2"], prov["n_views"]) != tuple(expected):
        raise SystemExit(f"[FAIL] view counts {prov['n_stage1']}/{prov['n_stage2']}/{prov['n_views']} differ from "
                         f"the required {expected[0]}/{expected[1]}/{expected[2]}")
    return out, prov


def cross_check_recon(views, packets_v4_path, claim_texts, policy={1: "JS-cited-v4", 2: "JA-gen-v4"}):
    """Optional: every view's evidence equals the frozen packets_v4 rendering of its policy, and its claim equals the
    original claim text. Returns a list of problems (empty when identical)."""
    need = {v["claim_id"] for v in views}
    pk = {}
    for line in open(packets_v4_path, encoding="utf-8"):
        r = json.loads(line)
        if r["claim_id"] in need:
            pk[r["claim_id"]] = {1: r.get(policy[1]), 2: r.get(policy[2])}
    probs = []
    for v in views:
        if pk.get(v["claim_id"], {}).get(v["stage"]) != v["evidence"]:
            probs.append(f"{v['view_id']}: evidence differs from packets_v4")
        if claim_texts.get(v["claim_id"]) != v["claim"]:
            probs.append(f"{v['view_id']}: claim text differs from the original claim")
    return probs

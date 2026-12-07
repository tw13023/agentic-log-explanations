"""
Version-2 human evaluation: command-line entry points (plan 30). Real package commands refuse to run until the
rater-facing guide rendering is confirmed (config_v2.GUIDE_RENDER_CONFIRMED_SHA256) and always use the separate
version-2 root and store.

Read-only / review commands (safe now):
  python prepare_v2.py verify-sources [--recon]      check the 440 original views (writes nothing)
  python prepare_v2.py render-guide --out <file.md> [--previous <earlier proposal>]  PROPOSED guide + change log

Package commands (NOT to be run before Architect readiness review and guide confirmation):
  python prepare_v2.py register
  python prepare_v2.py stage1
  python prepare_v2.py import --rater D --release v2_stage1 --results <returned results folder>
  python prepare_v2.py lock1 --rater D
  python prepare_v2.py stage2 --rater D
  python prepare_v2.py lock2 --rater D
  python prepare_v2.py adjudicate --stage 1
  python prepare_v2.py import-adjudication --bundle <adjudication release folder> [--results <returned results>]
  python prepare_v2.py check-release --plan <keys/plans/plan_*.json>   (before every delivery)
  python prepare_v2.py status
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundles_v2 as bd  # noqa: E402
import config_v2 as cfg  # noqa: E402
import guide_v2 as gd  # noqa: E402
import sources_v2 as src  # noqa: E402
import store_v2 as st  # noqa: E402


def confirmed_guide():
    text, _ = gd.render(cfg.GUIDE_DRAFT.read_text(encoding="utf-8"), cfg.GUIDE_DRAFT_SHA256)
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if cfg.GUIDE_RENDER_CONFIRMED_SHA256 != sha:
        raise SystemExit("[FAIL] rater guide rendering not confirmed (config_v2.GUIDE_RENDER_CONFIRMED_SHA256); "
                         f"rendered SHA-256 is {sha}")
    return text


def views():
    v, prov = src.load_original_views(cfg.V1_ANN, cfg.V1_SAMPLE, expected=cfg.EXPECTED_VIEWS)
    return v, prov["sample_sha256"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify-sources", "render-guide", "register", "stage1", "import", "lock1",
                                    "stage2", "lock2", "adjudicate", "import-adjudication", "check-release",
                                    "status"])
    ap.add_argument("--recon", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--rater", choices=cfg.RATERS)
    ap.add_argument("--release")
    ap.add_argument("--results")
    ap.add_argument("--stage", type=int, choices=[1, 2])
    ap.add_argument("--bundle")
    ap.add_argument("--previous", help="render-guide: earlier proposed rendering, for a unified diff in the log")
    ap.add_argument("--plan", help="check-release: plan file under keys/plans/")
    a = ap.parse_args(argv)
    root = cfg.V2_ROOT
    if a.cmd == "verify-sources":
        v, prov = src.load_original_views(cfg.V1_ANN, cfg.V1_SAMPLE, expected=cfg.EXPECTED_VIEWS)
        print(f"[OK] exact source universe: {prov['n_views']} views ({prov['n_stage1']} Stage 1 + {prov['n_stage2']} Stage 2), "
              f"{len({x['claim_id'] for x in v})} claims; sample {prov['sample_sha256'][:12]}")
        for f, h in sorted(prov["files"].items()):
            print(f"  {f} {h}")
        if a.recon:
            sys.path.insert(0, str(cfg.PKG))
            from build_run_manifests import claim_texts
            probs = src.cross_check_recon(v, cfg.V1_RECON / "packets_v4.jsonl", claim_texts())
            print(f"[{'OK' if not probs else 'FAIL'}] cross-check with packets_v4 and original claim texts: "
                  f"{len(probs)} differences" + (f" {probs[:5]}" if probs else ""))
            if probs:
                raise SystemExit(1)  # failed check must exit nonzero (plan 34.5 L1)
        return
    if a.cmd == "render-guide":
        draft = cfg.GUIDE_DRAFT.read_text(encoding="utf-8")
        text, log = gd.render(draft, cfg.GUIDE_DRAFT_SHA256)
        out = Path(a.out)
        bd.write_once(out, text.encode("utf-8"))
        rep = gd.change_report(cfg.GUIDE_DRAFT_SHA256, text, log)
        if a.previous:
            import difflib
            prev = Path(a.previous).read_text(encoding="utf-8")
            diff = "".join(difflib.unified_diff(prev.splitlines(True), text.splitlines(True), a.previous, str(out)))
            rep += (f"\n## Unified diff against {a.previous} (SHA-256 "
                    f"{hashlib.sha256(prev.encode()).hexdigest()})\n\n```diff\n{diff}```\n")
        bd.write_once(out.with_name(out.stem + "_CHANGES.md"), rep.encode("utf-8"))
        print(f"[OK] proposed rendering {out} (SHA-256 {hashlib.sha256(text.encode()).hexdigest()}); "
              f"{len(log)} changes")
        return
    guide = confirmed_guide()
    v, sample_sha = views()
    con = st.connect_v2(root / "store" / cfg.V2_STORE_NAME)
    keyp = root / "keys"
    if a.cmd == "register":
        bd.register(root, v, sample_sha)
    elif a.cmd == "stage1":
        bd.stage1_v2(root, v, sample_sha, guide)
    elif a.cmd == "import":
        key = json.loads((keyp / f"key_rater_{a.rater}_{a.release}.json").read_text(encoding="utf-8"))
        st.import_return_v2(con, key, a.results)
    elif a.cmd == "lock1":
        st.lock_stage1_v2(con, a.rater, json.loads((keyp / f"key_rater_{a.rater}_{cfg.RELEASE_STAGE1}.json")
                                                   .read_text(encoding="utf-8")))
    elif a.cmd == "stage2":
        bd.stage2_v2(root, v, sample_sha, guide, a.rater, con)
    elif a.cmd == "lock2":
        st.lock_stage2_v2(con, a.rater, [x["claim_id"] for x in v if x["stage"] == 2])
    elif a.cmd == "adjudicate":
        bd.adjudication_release(root, con, a.stage, guide)
    elif a.cmd == "import-adjudication":
        st.import_adjudication_return_v2(con, a.bundle, root, a.results)
    elif a.cmd == "check-release":
        probs = bd.check_release(root, con, a.plan)
        print("[OK] deliverable" if not probs else f"[FAIL] not deliverable: {probs}")
        if probs:
            raise SystemExit(1)  # failed check must exit nonzero (plan 34.5 L1)
    elif a.cmd == "status":
        for stage in (1, 2):
            exp = [x["claim_id"] for x in v if x["stage"] == stage]
            _, s = st.reference_v2(con, stage, exp)
            print(f"stage {stage}: {json.dumps(s)[:300]}")
        aud = st.f_audit(con)
        print("F cross-stage deviations:", len(aud["violations"]), "; F Stage-1 revisits:", len(aud["revisits"]))
        for r in cfg.RATERS:
            print(f"rater {r}: interval deviations {len(st.interval_violations(con, r))}, post-context revisions "
                  f"{len(st.post_context_revisions(con, r))}")


if __name__ == "__main__":
    main()

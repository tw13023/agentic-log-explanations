"""Round 3 case studies (Figs. 12-13): GPT-4.1 judge decisions for Table 13 candidate sessions outside the RQ2 sample.

Same judge as task T6 (pipelines/rq2_fair_baselines.py): GPT-4.1, temperature 0, the same system text, prompt and
evidence format (cited raw lines joined without source labels; a claim with an absent ID or no span is NO without a
call). Claims come from the Round 3 full runs. Decisions are cached after every reply (resumable).

Usage:
  python pipelines/judge_case_candidates.py BGL_04197890 HDFS_blk_6242147405758045288 ...
Output: results/r3_judge_validation/case_candidates_judge.json  {"<sid>|<i>": "YES"/"NO"/"NO_STRUCTURAL"}
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))
import rq2_fair_baselines as fb  # noqa: E402
from src.data_loader import BGLDataLoader, HDFSDataLoader  # noqa: E402
from src.llm_client import get_client  # noqa: E402

RUNS = {"BGL": ROOT / "results/round3_runs/BGL_screener_alllinlog_full/explanations.jsonl",
        "HDFS": ROOT / "results_HDFS/round3_runs/HDFS_screener_alllinlog_full/explanations.jsonl"}
OUT = ROOT / "results/r3_judge_validation/case_candidates_judge.json"
MAX_USD = 1.0


def main(sids):
    cache = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {}
    spent = cache.pop("_cost_usd", 0.0)
    for ds in ("BGL", "HDFS"):
        want = [s for s in sids if s.startswith(ds)]
        if not want:
            continue
        recs = {}
        for line in open(RUNS[ds], encoding="utf-8"):
            r = json.loads(line)
            if r["session_id"] in want:
                recs[r["session_id"]] = r
        need = set(want) | {e[2:] for r in recs.values() for k, e in r["evidence_id_mapping"].items() if k != "E0"}
        loader = (BGLDataLoader(log_file=str(ROOT / "logs/BGL.log"), windows_size=10, step_size=10,
                                split_protocol="screener") if ds == "BGL" else
                  HDFSDataLoader(log_file=str(ROOT / "logs/HDFS.log"),
                                 label_file=str(ROOT / "logs/anomaly_label_HDFS.csv"), split_protocol="screener")).load()
        lines = {s.session_id: s.lines for s in loader.get_sessions() if s.session_id in need}
        llm = get_client(**fb.JUDGE)
        for sid in want:
            r = recs[sid]
            for i, c in enumerate(r["explanation"]["claims"]):
                key = f"{sid}|{i}"
                if key in cache:
                    continue
                ev = fb.evidence_text(c, r["evidence_id_mapping"], lines)
                if ev is None:
                    cache[key] = "NO_STRUCTURAL"
                else:
                    if spent >= MAX_USD:
                        raise SystemExit(f"[FAIL] budget US${MAX_USD} reached; rerun with a higher cap")
                    resp = llm.chat(messages=[{"role": "system", "content": fb.JUDGE_SYSTEM},
                                              {"role": "user", "content": fb.judge_prompt(c.get("claim", ""), ev)}])
                    cache[key] = "YES" if resp.content.strip().upper().startswith("YES") else "NO"
                    spent += fb.usd(fb.JUDGE["model"], resp.prompt_tokens, resp.completion_tokens)
                fb.atomic_json({**cache, "_cost_usd": spent}, OUT)
            print(f"[OK] {sid}: " + " ".join(cache[f"{sid}|{i}"] for i in range(len(r["explanation"]["claims"]))))
    print(f"[OK] {OUT.relative_to(ROOT)}; cost so far US${spent:.4f} (conservative prices)")


if __name__ == "__main__":
    main(sys.argv[1:])

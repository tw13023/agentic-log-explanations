"""
Round 3 (task T9, author decision 15): full-frame judge sensitivity, GPT-4.1 (fresh) and GPT-6.1 Sol on every J0
packet of BGL RAG-on, HDFS RAG-on and HDFS C6 of the Round 3 RQ2 sample. Runs full_frame_sensitivity.py unchanged
with Round 3 inputs: the Round 3 packets (results/r3_judge_validation/<recon>), the Round 3 claim sources, the T6
GPT-4.1 decisions as the "published" reference, a new order seed, and Round 3 accounting: prior spend = the Round 3
study database (results/r3_judge_validation/study_state.sqlite) plus earlier Round 3 full-frame ledgers, under the
Round 3 study ceiling of US$40. The run is resumable (collection.sqlite).

  python pipelines/r2_judge_validation/r3_full_frame.py prepare --out results/r3_judge_validation/full_frame_<stamp>
  python pipelines/r2_judge_validation/r3_full_frame.py run     --out <same dir>
  python pipelines/r2_judge_validation/r3_full_frame.py report  --out <same dir>
"""
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import full_frame_sensitivity as ff  # noqa: E402

R3 = HERE.parents[1] / "results/r3_judge_validation"
ff.stats.RECON = R3 / "20261207_094731"
ff.legacy.configure_round3()
summ = json.load(open(HERE.parents[1] / "results/rq2_fair_screener/summary_fair_baselines.json", encoding="utf-8"))
sample = json.load(open(HERE.parents[1] / "results/rq2_fair_screener/rq2_sample.json", encoding="utf-8"))
ff.FRAMES = {(ds, cond): (len(sample[ds]), round(summ[ds]["summary"]["ref_rag_on" if cond == "rag_on" else cond]
                                                  ["faithfulness_mean"], 3))
             for ds, cond in (("BGL", "rag_on"), ("HDFS", "rag_on"), ("HDFS", "c6_no_structural"))}
ff.EXPECTED = sum(n for n, _ in ff.FRAMES.values()) * 3
ff.SEED = 20261207
ff.ext.STUDY_CAP_USD = 40.0


def r3_prior_spend(own=None):
    total = 0.0
    with closing(sqlite3.connect(f"file:{R3 / 'study_state.sqlite'}?mode=ro", uri=True)) as db:
        total += db.execute("SELECT COALESCE(SUM(COALESCE(cost_usd,reserved_usd)),0) FROM attempts").fetchone()[0]
    for path in R3.glob("full_frame_*/collection.sqlite"):
        if own is not None and path.resolve() == Path(own).resolve():
            continue
        with closing(ff.ext.pilot.ro(path)) as db:
            total += ff.ext.totals(db)[2]
    return total


ff.prior_spend = r3_prior_spend

if __name__ == "__main__":
    ff.main()

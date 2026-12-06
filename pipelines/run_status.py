"""Progress of explain_all.py run directories (read-only; safe to run while a run is in progress).

Usage:
    python pipelines/run_status.py results/round3_runs/BGL_screener_alllinlog_full [more run dirs ...]
    watch -n 60 python pipelines/run_status.py <run dir> ...      # refresh every minute
"""

import json
import sys
from datetime import datetime
from pathlib import Path

# GPT-5.1 list price used in Table 22 (US$ per 1M input / output tokens)
PRICE_IN, PRICE_OUT = 1.25, 10.0


def status(run_dir: Path) -> str:
    if not (run_dir / "run_config.json").exists():
        return f"{run_dir}: [WAIT] not started"
    outputs = run_dir / "screener_outputs.jsonl"
    if not outputs.exists():
        return f"{run_dir.name}: [WAIT] screening the test split"
    target = sum(json.loads(line)["pred"] == 1 for line in open(outputs, encoding="utf-8"))
    done, failed_ids, pin, pout, times, passed, done_ids = 0, set(), 0, 0, [], 0, set()
    expl = run_dir / "explanations.jsonl"
    if expl.exists():
        for line in open(expl, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done += 1
            done_ids.add(r["session_id"])
            pin += r["metrics"]["prompt_tokens"]
            pout += r["metrics"]["completion_tokens"]
            passed += bool(r.get("verification_passed"))
            times.append(datetime.fromisoformat(r["created_at"]))
    fail_path = run_dir / "failures.jsonl"
    if fail_path.exists():
        failed_ids = {json.loads(line)["session_id"] for line in open(fail_path, encoding="utf-8")} - done_ids
    cost = (pin * PRICE_IN + pout * PRICE_OUT) / 1e6
    eta = ""
    # Rate from the last 10 minutes only, so pauses between resumed sessions do not distort it
    recent = [t for t in sorted(times) if times and (max(times) - t).total_seconds() <= 600]
    if len(recent) >= 20 and done < target:
        rate = (len(recent) - 1) / max((recent[-1] - recent[0]).total_seconds(), 1e-9)
        eta = f", ETA ~{(target - done) / rate / 60:.0f} min at {rate:.2f}/s"
    state = "[DONE]" if (run_dir / "metrics.json").exists() and done >= target else "[RUN]"
    last = f", last record {max(times):%H:%M:%S}" if times else ""
    return (f"{run_dir.name}: {state} {done:,}/{target:,} ({done / target:.1%}), VPR {passed / max(done, 1):.1%}, "
            f"failed-and-pending {len(failed_ids):,}, cost ~US${cost:.2f}{eta}{last}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    for arg in sys.argv[1:]:
        print(status(Path(arg)))

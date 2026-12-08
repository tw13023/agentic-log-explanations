"""
Round-2 judge validation: judge fixed claims under several evidence-packet policies (GPT-4.1, published prompt).

Each (claim, policy) request is sent with the same model, temperature, system prompt and max_completion_tokens, so
policies differ only in the evidence block. Decisions are cached by request hash in a NEW run directory; published
caches are never read for writing. A persistent ledger (results/r2_judge_validation/judge_ledger.json) counts every
dispatched attempt and enforces --max-usd and --max-requests across runs; the worst-case cost of a request is reserved
before it is sent. At most one retry, and only for rate-limit, server or network errors; retries are counted.

Usage:
  python pipelines/r2_judge_validation/run_judge_variants.py --recon <run dir> --select jc_changed \
      --policies J0 JC --max-usd 2.5 --max-requests 700 --plan
  (same with --execute)
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT))
import packets as pk  # noqa: E402
from reconstruct_packets import JUDGE_SYSTEM, judge_prompt  # noqa: E402
from pilot_gpt41 import MODEL, TEMPERATURE, MAX_COMPLETION_TOKENS, PRICE_IN, PRICE_OUT, PRICE_SOURCE, URL, classify  # noqa: E402

LEDGER = REPO_ROOT / "results/r2_judge_validation/judge_ledger.json"
OUT_ROOT = REPO_ROOT / "results/r2_judge_validation"
SELECTIONS = {
    # HDFS RAG-on claims whose span genuinely covers a retrieved summary line (JC != J0)
    "jc_changed": lambda r: r["packets"]["JC"] is not None and r["packets"]["JC"]["changed"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True, type=Path)
    ap.add_argument("--select", required=True, choices=sorted(SELECTIONS))
    ap.add_argument("--policies", nargs="+", required=True, choices=["J0", "JS", "JC", "JA_gen"])
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--max-requests", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--authorization", default="", help="who approved this run and when (stored in the ledger)")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--out", type=Path, help="existing run directory to resume")
    args = ap.parse_args()
    recon = args.recon if args.recon.is_absolute() else REPO_ROOT / args.recon

    inv = [json.loads(x) for x in open(recon / "claims_inventory.jsonl", encoding="utf-8")]
    pkt = {}
    for x in open(recon / "packets.jsonl", encoding="utf-8"):
        r = json.loads(x)
        pkt[r["claim_id"]] = r
    claim_text = {}
    for x in open(REPO_ROOT / "inputs/FullRunExplained/explanations_HDFS_20260311_230513.jsonl", encoding="utf-8"):
        r = json.loads(x)
        for i, c in enumerate(r["explanation"]["claims"]):
            claim_text[f"HDFS|rag_on|{r['session_id']}|{i}"] = c["claim"]
    sel = [r for r in inv if SELECTIONS[args.select](r)]
    assert all(r["claim_id"] in claim_text for r in sel), "selection outside HDFS RAG-on is not supported yet"

    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    tasks = []
    for r in sel:
        for pol in args.policies:
            ev = pkt[r["claim_id"]][pol]
            user = judge_prompt(claim_text[r["claim_id"]], ev)
            est = len(enc.encode(JUDGE_SYSTEM)) + len(enc.encode(user)) + 10
            worst = ((est * 1.5 + 100) * PRICE_IN + MAX_COMPLETION_TOKENS * PRICE_OUT) / 1e6
            rsha = pk.request_hash(MODEL, TEMPERATURE, MAX_COMPLETION_TOKENS, JUDGE_SYSTEM, user, pol)
            tasks.append({"claim_id": r["claim_id"], "policy": pol, "user": user, "est": est, "worst": worst,
                          "request_sha": rsha})
    worst_total = sum(t["worst"] for t in tasks)
    print(f"[OK] {len(sel)} claims x {len(args.policies)} policies = {len(tasks)} requests; "
          f"est. input {sum(t['est'] for t in tasks):,} tokens; worst case ${worst_total:.4f}")
    if not args.execute:
        return

    out = args.out or OUT_ROOT / f"judge_{args.select}_{'_'.join(args.policies)}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    cache_p = out / "decisions.json"
    cache = json.load(open(cache_p, encoding="utf-8")) if cache_p.exists() else {}
    led = json.load(open(LEDGER, encoding="utf-8")) if LEDGER.exists() else {"price_source": PRICE_SOURCE,
                                                                            "runs": [], "attempts": []}
    led["runs"].append({"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "out": str(out.relative_to(REPO_ROOT)),
                        "select": args.select, "policies": args.policies, "max_usd": args.max_usd,
                        "max_requests": args.max_requests, "authorization": args.authorization,
                        "model": MODEL, "temperature": TEMPERATURE, "max_completion_tokens": MAX_COMPLETION_TOKENS})
    lock = threading.Lock()

    def counted():
        return sum(a["cost"] if a["cost"] is not None else a["worst"] for a in led["attempts"])

    def save():
        tmp = Path(str(LEDGER) + ".tmp")
        json.dump(led, open(tmp, "w", encoding="utf-8"), indent=1)
        tmp.replace(LEDGER)
        tmpc = Path(str(cache_p) + ".tmp")
        json.dump(cache, open(tmpc, "w", encoding="utf-8"), indent=1)
        tmpc.replace(cache_p)

    import requests
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("[FAIL] OPENAI_API_KEY is not set (value never printed)")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    stop = threading.Event()

    def work(t):
        k = f"{t['claim_id']}|{t['policy']}"
        for attempt in range(2):
            with lock:
                if stop.is_set():
                    return k, "STOPPED"
                if len(led["attempts"]) >= args.max_requests or counted() + t["worst"] > args.max_usd:
                    stop.set()
                    return k, "CAP"
                a = {"key": k, "request_sha": t["request_sha"], "attempt": attempt + 1, "worst": t["worst"],
                     "cost": None, "t": time.strftime("%H:%M:%S")}
                led["attempts"].append(a)
            payload = {"model": MODEL, "temperature": TEMPERATURE, "max_completion_tokens": MAX_COMPLETION_TOKENS,
                       "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                                    {"role": "user", "content": t["user"]}]}
            t0 = time.time()
            try:
                resp = requests.post(URL, json=payload, headers=headers, timeout=60)
            except requests.exceptions.RequestException as e:
                with lock:
                    a.update({"error": f"network: {type(e).__name__}"})
                time.sleep(5)
                continue
            body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            if resp.status_code != 200:
                kind, code, msg = classify(resp.status_code, body)
                with lock:
                    a.update({"error": kind, "http_status": resp.status_code,
                              "cost": 0.0 if resp.status_code in (401, 403, 404) else None})
                    if kind in ("authentication", "model_access"):
                        stop.set()
                        return k, f"FAIL_{kind}"
                time.sleep(5)
                continue
            u = body.get("usage", {})
            content = body["choices"][0]["message"]["content"]
            with lock:
                a.update({"cost": round((u.get("prompt_tokens", 0) * PRICE_IN + u.get("completion_tokens", 0)
                                         * PRICE_OUT) / 1e6, 7), "prompt_tokens": u.get("prompt_tokens"),
                          "completion_tokens": u.get("completion_tokens"), "model": body.get("model"),
                          "latency_ms": round((time.time() - t0) * 1000)})
                cache[k] = {"claim_id": t["claim_id"], "policy": t["policy"], "request_sha": t["request_sha"],
                            "content": content, "decision": "YES" if content.strip().upper().startswith("YES") else "NO",
                            "format_exact_yes_no": content.strip() in ("YES", "NO"), "resolved_model": body.get("model"),
                            "finish_reason": body["choices"][0].get("finish_reason")}
            return k, "OK"
        return k, "FAIL_after_retry"

    todo = [t for t in tasks if f"{t['claim_id']}|{t['policy']}" not in cache]
    print(f"[OK] output {out.relative_to(REPO_ROOT)}; {len(todo)} to send ({len(tasks) - len(todo)} cached)")
    status = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, f in enumerate(as_completed([ex.submit(work, t) for t in todo]), 1):
            k, s = f.result()
            status[s] = status.get(s, 0) + 1
            if n % 50 == 0 or n == len(todo):
                with lock:
                    save()
                print(f"  {n}/{len(todo)} {status} counted ${counted():.4f} {time.time() - t0:.0f}s", flush=True)
    with lock:
        led["runs"][-1].update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "status": status,
                                "ledger_total_usd_estimate": round(counted(), 6)})
        save()
    print(f"[{'OK' if set(status) <= {'OK'} else 'WARN'}] {status}; ledger total ${counted():.4f} (estimate)")


if __name__ == "__main__":
    main()

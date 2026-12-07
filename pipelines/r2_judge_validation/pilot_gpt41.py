"""
Round-2 judge validation: capped GPT-4.1 availability, response-format and cost pilot (action plan 16.A9).

Hard limits (author approval 2026-11-16): at most 10 requests INCLUDING retries and at most US$1 in total, over all
pilot runs. The persistent ledger results/r2_judge_validation/pilot_ledger.json counts every dispatched request, so a
new run directory cannot reset the allowance. No automatic retry: one HTTP attempt per request; a failure is
recorded and stops the run. No other model is tried.

Items are previously exposed audit claims (thesis/revision_notes/*_key.json), never a new sample. Packets come from a
reconstruction run (reconstruct_packets.py). Request cost is bounded before dispatch: worst-case input tokens
(cl100k count x 1.5 + 100) at the input price plus max_completion_tokens at the output price.

Usage:
  python pipelines/r2_judge_validation/pilot_gpt41.py --recon <run dir> --plan            (no call)
  python pipelines/r2_judge_validation/pilot_gpt41.py --recon <run dir> --execute --items 1
  python pipelines/r2_judge_validation/pilot_gpt41.py --recon <run dir> --execute --items 8
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT))
import packets as pk  # noqa: E402
from reconstruct_packets import JUDGE_SYSTEM, judge_prompt  # noqa: E402

MODEL = "gpt-4.1"
TEMPERATURE = 0.0
MAX_COMPLETION_TOKENS = 16  # published runs used 1024 (llm_client default); answers are YES/NO
PRICE_IN, PRICE_OUT = 2.00, 8.00  # USD per 1M tokens, OpenAI GPT-4.1 standard tier
PRICE_SOURCE = "https://developers.openai.com/api/docs/models/gpt-4.1 (checked 2026-11-16: $2.00 in / $8.00 out per 1M)"
MAX_REQUESTS, MAX_USD = 10, 1.00
LEDGER = REPO_ROOT / "results/r2_judge_validation/pilot_ledger.json"
URL = "https://api.openai.com/v1/chat/completions"

# Previously exposed audit claims only; order matters (item 1 is the small first request).
ITEMS = [
    ("HDFS|c1_norag_e0only|HDFS_blk_-3231662434156895996|2", "J0"),
    ("HDFS|rag_on|HDFS_blk_6627176676923715474|2", "J0"),
    ("HDFS|rag_on|HDFS_blk_6627176676923715474|2", "JS"),
    ("HDFS|rag_on|HDFS_blk_6627176676923715474|2", "JC"),
    ("HDFS|rag_on|HDFS_blk_6627176676923715474|2", "JA_gen"),
    ("BGL|rag_on|BGL_00529900|2", "J0"),
    ("BGL|rag_on|BGL_00529900|2", "JS"),
    ("HDFS|c1_norag_e0only|HDFS_blk_-3231662434156895996|2", "J0"),  # repeat of item 1 (determinism)
]


def load_ledger():
    if LEDGER.exists():
        return json.load(open(LEDGER, encoding="utf-8"))
    return {"limits": {"max_requests": MAX_REQUESTS, "max_usd": MAX_USD}, "price_source": PRICE_SOURCE,
            "requests": []}


def save_ledger(led):
    tmp = Path(str(LEDGER) + ".tmp")
    json.dump(led, open(tmp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    tmp.replace(LEDGER)


def spent(led):
    """Usage-based estimate where usage is known, the reserved worst case otherwise."""
    return sum(r["cost_usd_estimate"] if r.get("cost_usd_estimate") is not None else r["worst_case_usd"]
               for r in led["requests"])


def build_items(recon):
    inv = {}
    with open(recon / "claims_inventory.jsonl", encoding="utf-8") as f:
        for x in f:
            r = json.loads(x)
            inv[r["claim_id"]] = r
    pkt = {}
    with open(recon / "packets.jsonl", encoding="utf-8") as f:
        for x in f:
            r = json.loads(x)
            pkt[r["claim_id"]] = r
    claims = {}
    for cid in {c for c, _ in ITEMS}:
        ds, cond, sid, i = cid.split("|")
        src = (REPO_ROOT / "inputs/FullRunExplained" / {"BGL": "explanations_BGL_20260313_002116.jsonl",
                                                        "HDFS": "explanations_HDFS_20260311_230513.jsonl"}[ds]
               if cond == "rag_on" else REPO_ROOT / "results/rq2_fair" / ds / f"{cond}.jsonl")
        with open(src, encoding="utf-8") as f:
            for x in f:
                r = json.loads(x)
                if r["session_id"] == sid:
                    claims[cid] = r["explanation"]["claims"][int(i)]["claim"]
                    break
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    out = []
    for n, (cid, pol) in enumerate(ITEMS, 1):
        assert inv[cid]["exposed_previously"], cid
        ev = pkt[cid][pol]
        user = judge_prompt(claims[cid], ev)
        est_in = len(enc.encode(JUDGE_SYSTEM)) + len(enc.encode(user)) + 10
        worst = ((est_in * 1.5 + 100) * PRICE_IN + MAX_COMPLETION_TOKENS * PRICE_OUT) / 1e6
        out.append({"item": n, "claim_id": cid, "policy": pol, "user": user, "est_input_tokens_cl100k": est_in,
                    "worst_case_usd": round(worst, 6), "published_decision": inv[cid]["published_decision"],
                    "request_sha": pk.request_hash(MODEL, TEMPERATURE, MAX_COMPLETION_TOKENS, JUDGE_SYSTEM, user,
                                                   pol)})
    return out


def classify(status, body):
    msg = (body or {}).get("error", {}).get("message", "") if isinstance(body, dict) else str(body)[:300]
    code = (body or {}).get("error", {}).get("code") if isinstance(body, dict) else None
    if status == 401:
        kind = "authentication"
    elif status in (403, 404) or code == "model_not_found":
        kind = "model_access"
    elif status == 429:
        kind = "rate_limit_or_quota"
    elif status and status >= 500:
        kind = "server"
    else:
        kind = "other_http"
    return kind, code, msg[:300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True, type=Path)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--items", type=int, default=1, help="dispatch items 1..N that are not yet in the ledger")
    args = ap.parse_args()
    recon = args.recon if args.recon.is_absolute() else REPO_ROOT / args.recon
    items = build_items(recon)
    led = load_ledger()
    done = {(r["claim_id"], r["policy"], r["item"]) for r in led["requests"]}
    print(f"[OK] ledger: {len(led['requests'])} requests, ${spent(led):.6f} counted; "
          f"limits {MAX_REQUESTS} requests / ${MAX_USD:.2f}")
    for it in items:
        print(f"  item {it['item']}: {it['claim_id']} {it['policy']} est_in={it['est_input_tokens_cl100k']} "
              f"worst=${it['worst_case_usd']:.6f}" + ("  [done]" if (it["claim_id"], it["policy"], it["item"])
                                                      in done else ""))
    print(f"[OK] worst case of all {len(items)} items: ${sum(i['worst_case_usd'] for i in items):.6f}")
    if not args.execute:
        return

    import requests
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("[FAIL] OPENAI_API_KEY is not set (value never printed)")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/json"})

    for it in items[: args.items]:
        if (it["claim_id"], it["policy"], it["item"]) in done:
            continue
        if len(led["requests"]) >= MAX_REQUESTS:
            print("[WARN] request limit reached - stopping")
            break
        if spent(led) + it["worst_case_usd"] > MAX_USD:
            print("[WARN] worst case would exceed the US$ cap - stopping")
            break
        entry = {"item": it["item"], "claim_id": it["claim_id"], "policy": it["policy"],
                 "request_sha": it["request_sha"], "requested_model": MODEL, "temperature": TEMPERATURE,
                 "max_completion_tokens": MAX_COMPLETION_TOKENS, "est_input_tokens_cl100k": it["est_input_tokens_cl100k"],
                 "worst_case_usd": it["worst_case_usd"], "dispatched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "attempts": 1, "retries": 0, "cost_usd_estimate": None, "cost_basis": "usage x list price (estimate)"}
        led["requests"].append(entry)  # reserve before dispatch, so a crash still counts the request
        save_ledger(led)
        payload = {"model": MODEL, "temperature": TEMPERATURE, "max_completion_tokens": MAX_COMPLETION_TOKENS,
                   "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": it["user"]}]}
        t0 = time.time()
        try:
            resp = session.post(URL, json=payload, timeout=60)
            entry["latency_ms"] = round((time.time() - t0) * 1000, 1)
            entry["http_status"] = resp.status_code
            try:
                body = resp.json()
            except ValueError:
                body = resp.text[:300]
            if resp.status_code != 200:
                entry["error_kind"], entry["error_code"], entry["error_message"] = classify(resp.status_code, body)
                entry["cost_usd_estimate"] = 0.0 if resp.status_code in (401, 403, 404) else None
                save_ledger(led)
                print(f"[FAIL] item {it['item']}: HTTP {resp.status_code} {entry['error_kind']} - stopping")
                break
            usage = body.get("usage", {})
            content = body["choices"][0]["message"]["content"]
            entry.update({
                "resolved_model": body.get("model"), "system_fingerprint": body.get("system_fingerprint"),
                "response_id_present": bool(body.get("id")), "finish_reason": body["choices"][0].get("finish_reason"),
                "content": content, "format_exact_yes_no": content.strip() in ("YES", "NO"),
                "legacy_parse": "YES" if content.strip().upper().startswith("YES") else "NO",
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "published_decision_same_claim_and_policy": it["published_decision"] if it["policy"] == "J0" else None,
            })
            entry["cost_usd_estimate"] = round((usage.get("prompt_tokens", 0) * PRICE_IN
                                                + usage.get("completion_tokens", 0) * PRICE_OUT) / 1e6, 6)
            save_ledger(led)
            print(f"[OK] item {it['item']} {it['policy']}: model={entry['resolved_model']} reply={content!r} "
                  f"tokens={entry['prompt_tokens']}+{entry['completion_tokens']} ${entry['cost_usd_estimate']:.6f} "
                  f"{entry['latency_ms']:.0f} ms")
        except requests.exceptions.Timeout as e:
            entry.update({"error_kind": "network_timeout", "error_message": str(e)[:300]})
            save_ledger(led)
            print(f"[FAIL] item {it['item']}: timeout - stopping")
            break
        except requests.exceptions.ConnectionError as e:
            entry.update({"error_kind": "network_connection", "error_message": str(e)[:300]})
            save_ledger(led)
            print(f"[FAIL] item {it['item']}: connection error - stopping")
            break
    print(f"[OK] ledger: {len(led['requests'])} requests, ${spent(led):.6f} counted (estimate); "
          f"remaining ${MAX_USD - spent(led):.6f}, {MAX_REQUESTS - len(led['requests'])} requests")


if __name__ == "__main__":
    main()

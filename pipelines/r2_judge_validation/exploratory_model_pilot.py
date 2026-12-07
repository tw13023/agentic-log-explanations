"""Isolated, resumable model pilot authorized in chat on 2026-11-20. Never writes formal study artifacts."""
import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import analyze_human as ah
import templates as tp

SEED = 20261120
MODELS = ("gpt-6.1-sol", "gpt-4.1-2025-04-14")
RATE = {MODELS[0]: (2.5, 10.0), MODELS[1]: (2.0, 8.0)}  # conservative uncached/write input ceiling
ANN = ROOT / "results/r2_judge_validation/annotation"
SAMPLE = ROOT / "results/r2_judge_validation/sample/sample.json"
STUDY = ROOT / "results/r2_judge_validation/study_state.sqlite"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stamp():
    return datetime.now().astimezone().isoformat()


def ro(p):
    wal = Path(str(p) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise SystemExit("[STOP] nonempty source WAL; do not ignore uncheckpointed records")
    c = sqlite3.connect(Path(p).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    c.row_factory = sqlite3.Row
    return c


def historical_spend():
    with ro(STUDY) as c:
        return c.execute("SELECT COALESCE(SUM(usd),0) FROM historical").fetchone()[0] + c.execute(
            "SELECT COALESCE(SUM(COALESCE(cost_usd,reserved_usd)),0) FROM attempts").fetchone()[0]


def prepare(out):
    import tiktoken
    if out.exists() and any(out.iterdir()):
        raise SystemExit('[STOP] output is nonempty; use the frozen manifest, never redraw')
    out.mkdir(parents=True, exist_ok=True)
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    claims = sample["claims"]
    # Selection uses metadata only, before loading human or model outcomes.
    selected = []
    for ds in ("BGL", "HDFS"):
        for cond, typ in (("c1_norag_e0only", "contrast"), ("rag_on", "contrast"), ("rag_on", "pattern_match")):
            pool = sorted((c for c in claims if (c["dataset"], c["condition"], c["type"]) == (ds, cond, typ)),
                          key=lambda c: c["claim_id"])
            assert len(pool) >= 8
            random.Random(f"{SEED}|{ds}|{cond}|{typ}").shuffle(pool)
            selected.extend(pool[:8])
    assert len({c["claim_id"] for c in selected}) == 48
    source_files = [SAMPLE, ANN / "store/labels.sqlite", STUDY, HERE / "templates.py", HERE / "analyze_human.py"]
    source_files += sorted((ANN / "keys").glob("*.json"))
    source_files += sorted(ANN.glob("rater_bundles/rater_*/stage*/data/items.jsonl"))
    # Protect all formal v2 artifacts too, without reading v2 labels for analysis.
    source_files += [p for p in (ROOT / "results/r2_judge_validation/v2_clarified").rglob("*") if p.is_file()]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in source_files}
    with ro(ANN / "store/labels.sqlite") as c:
        refs, raters, status = ah.reference(c, 1, [x["claim_id"] for x in claims], keys=ah.key_map(ANN / "keys"))
    assert status["final"], status["problems"]
    items = {}
    key = json.loads((ANN / "keys/key_rater_A_stage1.json").read_text(encoding="utf-8"))
    for line in (ANN / "rater_bundles/rater_A/stage1/data/items.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        cid = key["items"][r["item_id"]]["claim_id"]
        assert hashlib.sha256(r["evidence"].encode()).hexdigest() == r["packet_sha256"]
        items[cid] = r
    prior_js = ah.judge_policy("JS-cited-v4", ("R4-HDFS-full", "R4-sampleJS"))
    prior_j0 = ah.judge_published()
    cases, jobs = [], []
    random.Random(f"{SEED}|dispatch").shuffle(selected)
    for n, meta in enumerate(selected):
        cid = meta["claim_id"]
        it = items[cid]
        messages = [{"role": "system", "content": tp.SYSTEM}, {"role": "user", "content": tp.TEMPLATE_S.format(
            evidence_text=it["evidence"], claim_text=it["claim"])}]
        cases.append({**meta, "claim": it["claim"], "evidence": it["evidence"], "packet_sha256": it["packet_sha256"],
                      "human_reference": refs[cid], "A": raters['A'].get(cid), "B": raters['B'].get(cid),
                      "prior_gpt41_JS": prior_js.get(cid), "published_J0_background_only": prior_j0.get(cid)})
        order = MODELS if n % 2 == 0 else MODELS[::-1]
        for model in order:
            payload = {"model": model, "messages": messages, "max_completion_tokens": 4096 if model == MODELS[0] else 16}
            if model == MODELS[0]:
                payload["reasoning_effort"] = "low"  # temperature unsupported for reasoning, per official guide
            else:
                payload["temperature"] = 0
            enc = tiktoken.get_encoding("o200k_base" if model == MODELS[0] else "cl100k_base")
            estimate = sum(len(enc.encode(m["content"])) for m in messages) + 32
            ri, rout = RATE[model]
            reserve = ((estimate * 2 + 256) * ri + payload["max_completion_tokens"] * rout) / 1e6
            jobs.append({"id": f"{n:02d}|{model}", "claim_id": cid, "model": model, "payload": payload,
                         "payload_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
                         "input_tokens_estimate": estimate, "reserved_usd": reserve})
    manifest = {"created": stamp(), "seed": SEED, "cap_usd": 2.0, "active_seconds_cap": 900,
                "historical_spend_at_prepare": historical_spend(), "study_cap": 40.0,
                "policy": "JS-cited-v4", "human": "locked A/B agreement else C final; original guide",
                "selection": "six metadata strata, 8 random claims each; no outcome-based selection",
                "settings_note": "Same messages; model-specific reasoning/temperature/output budgets differ and are disclosed.",
                "pricing_note": "Conservative input ceilings; output includes reasoning. Estimates, not invoice charges.",
                "sources_sha256": hashes, "cases": cases, "jobs": jobs}
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "manifest.sha256").write_text(digest(path) + "\n", encoding="utf-8")
    print(f"[OK] frozen 48 cases /96 jobs; estimated input tokens {sum(j['input_tokens_estimate'] for j in jobs)}")
    print(f"[OK] pilot ${manifest['cap_usd']:.2f}; historical ${manifest['historical_spend_at_prepare']:.6f}; {out}")


def load(out):
    assert digest(out / "manifest.json") == (out / "manifest.sha256").read_text().strip()
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for path, h in m["sources_sha256"].items():
        assert digest(ROOT / path) == h, f"Protected source changed: {path}"
    return m


def connect(out):
    c = sqlite3.connect(out / "pilot.sqlite")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA synchronous=FULL")
    c.execute("CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, job TEXT, model TEXT, status TEXT, "
              "reserve REAL, cost REAL, elapsed REAL, started TEXT, response TEXT)")
    c.commit()
    return c


def counted(c):
    return c.execute("SELECT COALESCE(SUM(COALESCE(cost,reserve)),0) FROM attempts").fetchone()[0]


def run(out, limit):
    import requests
    from dotenv import dotenv_values
    m = load(out)
    key = os.environ.get("OPENAI_API_KEY") or dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    assert key, "No key available; value never printed"
    lock = (out / "run.lock").open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    c = connect(out)
    if c.execute("SELECT COUNT(*) FROM attempts WHERE status IN ('inflight','unknown')").fetchone()[0]:
        c.close(); lock.close()
        raise SystemExit("[STOP] uncertain prior dispatch; never automatically resend it")
    if c.execute("SELECT COUNT(*) FROM attempts WHERE status IN ('http_error','invalid','model_mismatch')").fetchone()[0]:
        c.close(); lock.close()
        raise SystemExit("[STOP] prior API/format/model issue requires inspection; no silent settings change")
    done = {r[0] for r in c.execute("SELECT job FROM attempts WHERE status='ok'")}
    started = time.monotonic()
    accumulated = c.execute("SELECT COALESCE(SUM(elapsed),0) FROM attempts").fetchone()[0]
    n = 0
    for j in m["jobs"]:
        if j['id'] in done:
            continue
        if n >= limit:
            break
        elapsed = accumulated + time.monotonic() - started
        if elapsed + 65 >= m['active_seconds_cap']:
            print('[STOP] 15-minute execution cap'); break
        if counted(c) + j['reserved_usd'] > m['cap_usd'] or historical_spend() + counted(c) + j['reserved_usd'] > 40:
            print('[STOP] reservation would exceed pilot/study cap'); break
        if c.execute("SELECT COUNT(*) FROM attempts WHERE job=?", (j['id'],)).fetchone()[0] >= 3:
            print('[STOP] attempt limit'); break
        cur = c.execute("INSERT INTO attempts(job,model,status,reserve,started) VALUES(?,?,'inflight',?,?)",
                        (j['id'],j['model'],j['reserved_usd'],stamp()))
        aid = cur.lastrowid
        c.commit()  # durable reservation BEFORE dispatch
        t = time.monotonic()
        try:
            resp = requests.post('https://api.openai.com/v1/chat/completions', json=j['payload'],
                                 headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},timeout=(10,55))
            body = resp.json()
        except requests.exceptions.RequestException as e:
            # DNS/connect sandbox failures cannot have reached the API; never expose exception strings/headers.
            not_sent = isinstance(e,requests.exceptions.ConnectionError) and any(x in str(e).lower() for x in
                ('name resolution','failed to resolve','network is unreachable','operation not permitted'))
            st = 'not_sent' if not_sent else 'unknown'
            c.execute('UPDATE attempts SET status=?,cost=?,elapsed=?,response=? WHERE id=?',
                      (st,0.0 if not_sent else None,time.monotonic()-t,json.dumps({'exception':type(e).__name__}),aid))
            c.commit()
            print(f'[STOP] {st}: {type(e).__name__}; no automatic resend')
            break
        except ValueError:
            c.execute("UPDATE attempts SET status='unknown',elapsed=? WHERE id=?",(time.monotonic()-t,aid));c.commit()
            print('[STOP] non-JSON response; uncertain charge');break
        usage = body.get('usage',{})
        ri, rout = RATE[j['model']]
        cost = (usage['prompt_tokens'] * ri + usage['completion_tokens'] * rout) / 1e6 if 'prompt_tokens' in usage else None
        st, decision, reason = 'http_error',None,None
        if resp.status_code == 200:
            choices=body.get('choices',[])
            reason=choices[0].get('finish_reason') if choices else None
            content=choices[0].get('message',{}).get('content') if choices else None
            decision=content.strip() if isinstance(content,str) else None
            st='ok' if decision in ('YES','NO') and reason=='stop' else 'invalid'
            resolved=body.get('model','')
            if not resolved.startswith(j['model']): st='model_mismatch'
            prior={json.loads(r[0]).get('model') for r in c.execute("SELECT response FROM attempts WHERE model=? AND status='ok'",(j['model'],))}
            if prior and prior!={resolved}: st='model_mismatch'
        # API error messages are not printed; response files contain no request authorization header.
        c.execute('UPDATE attempts SET status=?,cost=?,elapsed=?,response=? WHERE id=?',
                  (st,cost,time.monotonic()-t,json.dumps(body,ensure_ascii=False),aid)); c.commit()
        n+=1
        print(f"[{st.upper()}] {j['id']} decision={decision} finish={reason} usage_est=${counted(c):.6f}",flush=True)
        if st!='ok':
            err=body.get('error',{})
            print(f"[STOP] HTTP {resp.status_code}; code={err.get('code')}; type={err.get('type')}");break
    print(f"[STATUS] complete={c.execute('SELECT COUNT(*) FROM attempts WHERE status=\'ok\'').fetchone()[0]}/96; "
          f"pilot accounted=${counted(c):.6f}; historical+pilot=${historical_spend()+counted(c):.6f}")
    c.close()
    lock.close()


def report(out):
    m=load(out)
    c=connect(out)
    decisions={}
    for r in c.execute("SELECT job,response FROM attempts WHERE status='ok'"):
        body=json.loads(r['response']); decisions[r['job']]=body['choices'][0]['message']['content'].strip()
    rows=[]
    for n,case in enumerate(m['cases']):
        row={**case,'decisions':{model:decisions.get(f'{n:02d}|{model}') for model in MODELS}}
        rows.append(row)
    def stats(cases,model):
        counts=Counter()
        for x in cases:
            h,j=x['human_reference'],x['decisions'][model]
            if j is None:counts['missing_model']+=1;continue
            if h not in ('supported','unsupported'):counts['human_U_or_unresolved']+=1;continue
            counts[('TP' if j=='YES' else 'FN') if h=='supported' else ('FP' if j=='YES' else 'TN')]+=1
        a=counts['TP']+counts['TN']; den=a+counts['FP']+counts['FN']
        counts=dict(counts)
        def ratio(a,b):return a/b if b else None
        return {**counts,'agreement':ratio(a,den),'n_binary':den,
                'FAR':ratio(counts.get('FP',0),counts.get('FP',0)+counts.get('TN',0)),
                'FRR':ratio(counts.get('FN',0),counts.get('FN',0)+counts.get('TP',0))}
    paired=Counter()
    for x in rows:
        h=x['human_reference'];d=x['decisions']
        if h not in ('supported','unsupported') or any(d[v] is None for v in MODELS):continue
        truth='YES' if h=='supported' else 'NO'
        a,b=(d[v]==truth for v in MODELS)
        paired['both_correct' if a and b else 'sol_only_correct' if a else 'gpt41_only_correct' if b else 'both_wrong']+=1
    summary={'created':stamp(),'models':{model:stats(rows,model) for model in MODELS},'paired':dict(paired),
             'per_stratum':{},'cost_accounted_conservative_usd':counted(c),
             'status_counts':dict(c.execute('SELECT status,COUNT(*) FROM attempts GROUP BY status').fetchall()),
             'limitations':['Exploratory 48-case selected-stratum pilot, not population accuracy.',
             'Agreement with original-guide A/B/C is not proof of correct grounding under clarified guide.',
             'Reasoning effort, sampling support and output budgets differ by model; messages/evidence identical.',
             'Historical J0 uses a different evidence policy and is background only.']}
    for label in sorted({(x['dataset'],x['condition'],x['type']) for x in rows}):
        cs=[x for x in rows if (x['dataset'],x['condition'],x['type'])==label]
        summary['per_stratum']['/'.join(label)]={model:stats(cs,model) for model in MODELS}
    (out/'case_results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','run','report']);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--limit',type=int,default=96);a=ap.parse_args()
    {'prepare':prepare,'run':lambda p:run(p,a.limit),'report':report}[a.command](a.out)

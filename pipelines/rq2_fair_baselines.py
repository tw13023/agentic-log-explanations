"""
RQ2 revision (R1.2, R1.3, R3.2): fairer no-RAG and retrieval baselines
-----------------------------------------------------------------------
Runs the Reasoner (GPT-5.1, same settings as the full run) on the RQ2 stratified sample
(the sessions of results*/ablation_no_rag_{BGL,HDFS}.jsonl) under new conditions:

  c1_norag_e0only      no evidence; every claim must be supported by E0 only (3 claims kept)  [R3.2a, R1.3]
  c2_norag_omit        no evidence; pattern_match / contrast may be omitted                   [R3.2b, R1.3]
  c3_random            4 random anomalous + 1 random normal training sessions as E1-E5        [R3.2c]
  c4_anomaly_only      original E1-E4 only (no E5); contrast may be omitted                   [R3.2d]
  c5_normal_only       original E5 only; pattern_match may be omitted                         [R3.2e]
  c6_no_structural     HDFS only: STRUCTURAL summary removed from E0, evidence and BM25 index [R1.2]
  c7_rule_retrieval    rule-based retrieval: Jaccard overlap of normalized line sets instead of BM25 [R1.2]
  c8_rag_omit          original E1-E5; pattern_match / contrast may be omitted (RAG counterpart of c2)    [R1.3]
  ref_norag            the paper's original no-RAG condition (notebook 11): production prompt without evidence,
                       no override, placeholder Screener output (prob [0, 1], margin 1.0); screener protocol only,
                       written to <out>/<DATASET>/ref_norag.jsonl (Round 3 reference for Table 16)

The original RAG-on (full run) and no-RAG results on the same sessions are the reference conditions.
E1-E5 of the full run are first reproduced with the production BM25 retriever (sanity check); c3/c4/c5/c7
start from those hits, and retrieval-variant hits show the same displayed scores as the original slots,
so that only the tested factor changes.

Then judges every claim with GPT-4.1 exactly as in notebook 11, Section 8 (same prompt and evidence format), so the
results are comparable with the paper's RAG-on / no-RAG judgements (reference conditions ref_* can be re-judged if needed).

Usage:
  python pipelines/rq2_fair_baselines.py run   --dataset BGL --conditions c1_norag_e0only c3_random --limit 10
  python pipelines/rq2_fair_baselines.py judge --dataset BGL --conditions c1_norag_e0only c3_random
Outputs: results/rq2_fair/<DATASET>/<condition>.jsonl, judge_<condition>.json, run_log.txt
Resumable: every result is appended to its JSONL immediately; re-running skips finished sessions (a truncated
last line is ignored). Judge decisions are cached atomically every 25 claims. A persistent cost ledger
(results/rq2_fair/cost_ledger.json) enforces --max-cost (default 100 USD) across all runs.
"""

import argparse
import ast
import fcntl
import hashlib
import json
import random
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import BGLDataLoader, HDFSDataLoader  # noqa: E402
from src.evidence_store import EvidenceStore  # noqa: E402
from src.llm_client import get_client  # noqa: E402
from src.normalizer import get_normalizer  # noqa: E402
from src.prompt_builder import (PromptBuilder, TraceExplanation, ExplanationResult,  # noqa: E402
                                format_evidence_block)
from src.retriever import BM25Retriever, RetrievalHit  # noqa: E402
from src.screener import ScreenerOutput  # noqa: E402
sys.path.insert(0, str(REPO_ROOT / "pipelines"))
from split_artifacts import add_split_args, artifacts, require  # noqa: E402

FULL_RUN = {"BGL": REPO_ROOT / "inputs" / "FullRunExplained" / "explanations_BGL_20260313_002116.jsonl",
            "HDFS": REPO_ROOT / "inputs" / "FullRunExplained" / "explanations_HDFS_20260311_230513.jsonl"}
NORAG = {"BGL": REPO_ROOT / "results" / "ablation_no_rag_BGL.jsonl",
         "HDFS": REPO_ROOT / "results_HDFS" / "ablation_no_rag_HDFS.jsonl"}
STORE = {"BGL": REPO_ROOT / "results" / "evidence_store_BGL.json",
         "HDFS": REPO_ROOT / "results_HDFS" / "evidence_store_HDFS.json"}
OUT_ROOT = REPO_ROOT / "results" / "rq2_fair"
# Set from the command line in main(): split protocol and (screener protocol) the RQ2 sample file.
SPLIT_PROTOCOL = "legacy"
SAMPLE_FILE = None
MOCK_JUDGE = False  # --mock-judge: deterministic YES/NO without an API call (resume tests only)
RUN_ONLY_REF = ["ref_norag"]
ALL_CONDITIONS = ["c1_norag_e0only", "c2_norag_omit", "c3_random", "c4_anomaly_only", "c5_normal_only",
                  "c6_no_structural", "c7_rule_retrieval", "c8_rag_omit"]
REASONER = dict(provider="openai", model="gpt-5.1", temperature=0.1)
JUDGE = dict(provider="openai", model="gpt-4.1", temperature=0.0)
# USD per 1M tokens used for the budget ledger. Deliberately conservative (>= list prices): GPT-5.1 list is
# $1.25 in / $10 out, GPT-4.1 list is $2 in / $8 out. Computed here from token counts, not from llm_client.
PRICE = {"gpt-5.1": (2.00, 10.00), "gpt-4.1": (2.00, 8.00)}


def usd(model, prompt_tokens, completion_tokens):
    pin, pout = PRICE[model]
    return prompt_tokens / 1e6 * pin + completion_tokens / 1e6 * pout
SEED = 42

OVERRIDES = {
    "c1_norag_e0only": (
        "=== EXPERIMENTAL CONDITION: NO REFERENCE EVIDENCE (overrides any conflicting rule above) ===\n"
        "No reference evidence (E1-E5) is provided. Every claim MUST be supported by E0 alone: use evidence_ids "
        "[\"E0\"] and E0-L<n> spans only, and NEVER cite E1, E2, E3, E4 or E5. Keep the three claim types: "
        "\"observation\" (what E0 contains), \"pattern_match\" (which known anomaly type the E0 lines indicate, "
        "argued from the E0 lines themselves) and \"contrast\" (how E0 deviates from expected normal behaviour, "
        "argued from the E0 lines themselves). signature.matched_evidence_ids MUST be []."),
    "c2_norag_omit": (
        "=== EXPERIMENTAL CONDITION: NO REFERENCE EVIDENCE (overrides any conflicting rule above) ===\n"
        "No reference evidence (E1-E5) is provided. Output only the claim types that the available evidence "
        "supports: one \"observation\" claim citing E0 is required; \"pattern_match\" and \"contrast\" claims MAY be "
        "omitted because no anomaly exemplars and no normal session are available (rule 10 does not apply). "
        "NEVER cite E1, E2, E3, E4 or E5. Output 1 to 3 claims. signature.matched_evidence_ids MUST be []."),
    # Same wording as c2_norag_omit; the only differences are that E1-E5 are provided and may be cited.
    "c8_rag_omit": (
        "=== EXPERIMENTAL CONDITION: CLAIM TYPES OPTIONAL (overrides any conflicting rule above) ===\n"
        "Reference evidence (E1-E5) is provided. Output only the claim types that the available evidence "
        "supports: one \"observation\" claim citing E0 is required; \"pattern_match\" and \"contrast\" claims MAY be "
        "omitted if the provided evidence does not support them (rule 10 does not apply). "
        "Output 1 to 3 claims."),
    "c4_anomaly_only": (
        "=== EXPERIMENTAL CONDITION: ANOMALY EXEMPLARS ONLY (overrides any conflicting rule above) ===\n"
        "Only anomaly exemplars E1-E4 are provided; there is NO normal session (no E5). The \"contrast\" claim MAY "
        "be omitted (rule 10 does not apply to it); NEVER cite E5."),
    "c5_normal_only": (
        "=== EXPERIMENTAL CONDITION: NORMAL SESSION ONLY (overrides any conflicting rule above) ===\n"
        "Only one normal session (E5) is provided; there are NO anomaly exemplars (no E1-E4). The \"pattern_match\" "
        "claim MAY be omitted (rule 10 does not apply to it); NEVER cite E1, E2, E3 or E4. "
        "signature.matched_evidence_ids MUST be []."),
}
STRUCTURAL_GUIDANCE = ('  - If E0 has a "STRUCTURAL:" summary line, use the operation counts and\n'
                       '    tags to describe the anomaly (e.g. INCOMPLETE_PIPELINE, EXCESS_REPLICATION)\n'
                       '  - If no STRUCTURAL line, explain that the screener detected a subtle\n'
                       '    statistical anomaly in the operation sequence and cite the full E0\n'
                       '    log range as evidence\n')
STRUCTURAL_GUIDANCE_NEW = ('  - Explain that the screener detected a subtle statistical anomaly in the\n'
                           '    operation sequence and cite the relevant E0 log lines as evidence\n')


def log(msg, path=None):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def load_jsonl(p):
    """Read JSONL; a truncated last line (interrupted write) is skipped, not fatal."""
    out = []
    with open(p, encoding="utf-8") as f:
        for x in f:
            if x.strip():
                try:
                    out.append(json.loads(x))
                except json.JSONDecodeError:
                    print(f"[WARN] skipped a truncated line in {Path(p).name}")
    return out


def atomic_json(obj, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    tmp.replace(path)


class Ledger:
    """Persistent cost ledger shared by all runs (reasoner + judge); enforces --max-cost."""
    def __init__(self, max_cost):
        self.path = OUT_ROOT / "cost_ledger.json"
        self.lockfile = OUT_ROOT / "cost_ledger.lock"
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.max_cost = max_cost
        self.lock = threading.Lock()

    def _read(self):
        return json.load(open(self.path, encoding="utf-8")) if self.path.exists() else {}

    @property
    def total(self):
        return sum(self._read().values())

    def add(self, key, amount):
        """Read-merge-write under an inter-process file lock, so concurrent runs never overwrite each other."""
        with self.lock, open(self.lockfile, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            data = self._read()
            data[key] = data.get(key, 0.0) + amount
            atomic_json(data, self.path)
            fcntl.flock(lf, fcntl.LOCK_UN)

    def exceeded(self):
        return self.total >= self.max_cost


class NoStructural:
    """Normalizer wrapper that keeps normalization but drops the STRUCTURAL summary."""
    def __init__(self, inner):
        self._inner = inner

    def structural_summary(self, session):
        return None

    def __getattr__(self, name):
        return getattr(self._inner, name)


def strip_structural(text):
    return "\n".join(l for l in text.split("\n") if not l.startswith("STRUCTURAL:"))


def slot_block(slot_hits):
    """Format evidence with explicit slot names (e.g. only E5), reusing the production formatter."""
    if not slot_hits:
        return "No evidence retrieved."
    parts = []
    for slot, hit in slot_hits:
        b = format_evidence_block([hit])
        parts.append(re.sub(r"\bE1(?=[-\]])", slot, b))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------
class Context:
    def __init__(self, ds, need_bm25, no_structural=False, out_log=None):
        self.ds = ds
        self.out_log = out_log
        self.full = {r["session_id"]: r for r in load_jsonl(FULL_RUN[ds])}
        self.sample_ids = sample_ids(ds)
        log(f"[{ds}] sample: {len(self.sample_ids)} sessions", out_log)
        if ds == "BGL":
            loader = BGLDataLoader(log_file=str(REPO_ROOT / "logs" / "BGL.log"), windows_size=10, step_size=10,
                                   train_ratio=0.7, split_protocol=SPLIT_PROTOCOL).load()
        else:
            loader = HDFSDataLoader(log_file=str(REPO_ROOT / "logs" / "HDFS.log"),
                                    label_file=str(REPO_ROOT / "logs" / "anomaly_label_HDFS.csv"),
                                    train_ratio=0.7, split_protocol=SPLIT_PROTOCOL).load()
        self.sessions = {s.session_id: s for s in loader.get_sessions()}
        self.store = EvidenceStore(ds).load(str(STORE[ds]))
        self.docs = {d.evidence_id: d for d in self.store.documents}
        self.normalizer = get_normalizer(ds)
        if no_structural:
            for d in self.store.documents:
                d.text = strip_structural(d.text)
            self.normalizer_used = NoStructural(self.normalizer)
        else:
            self.normalizer_used = self.normalizer
        self.retriever = None
        if need_bm25:
            self.retriever = BM25Retriever(self.store)
            self.retriever.normalizer = self.normalizer_used  # c6: query without STRUCTURAL
            self.retriever.build_index()
        self.anom_ids = [d.evidence_id for d in self.store.documents if d.metadata.get("label") == 1]
        self.norm_ids = [d.evidence_id for d in self.store.documents if d.metadata.get("label") == 0]
        self._jaccard = None

    def screener(self, sid):
        s = self.full[sid]["screener"]
        s = ast.literal_eval(s) if isinstance(s, str) else s  # stored as a python-literal string in the full run
        return ScreenerOutput(session_id=sid, pred=1, logits=s["logits"], prob=s["prob"], margin=s["margin"])

    def hit(self, evidence_id, score, rank):
        d = self.docs[evidence_id]
        return RetrievalHit(evidence_id=d.evidence_id, score=score, text=d.text, rank=rank,
                            evidence_type=d.evidence_type, metadata=d.metadata)

    def jaccard_hits(self, session, scores):
        """Rule-based retrieval: Jaccard overlap of normalized line sets (STRUCTURAL lines ignored)."""
        if self._jaccard is None:
            inv = defaultdict(list)
            sets = {}
            for d in self.store.documents:
                if d.metadata.get("label") not in (0, 1):
                    continue
                s = {l for l in strip_structural(d.text).split("\n") if l.strip()}
                sets[d.evidence_id] = s
                for l in s:
                    inv[l].append(d.evidence_id)
            self._jaccard = (inv, sets)
        inv, sets = self._jaccard
        q = {l for l in self.normalizer.normalize_session(session).normalized_text.split("\n") if l.strip()}
        cand = defaultdict(int)
        for l in q:
            for eid in inv.get(l, ()):
                cand[eid] += 1
        own = f"E_{session.session_id}"
        ranked = sorted(((inter / len(q | sets[eid]), eid) for eid, inter in cand.items() if eid != own),
                        key=lambda x: (-x[0], x[1]))
        anom = [e for _, e in ranked if self.docs[e].metadata.get("label") == 1][:4]
        norm = [e for _, e in ranked if self.docs[e].metadata.get("label") == 0][:1]
        if len(anom) < 4 or not norm:  # no shared normalized line: fall back to shared word tokens
            anom, norm = self._token_fallback(session, anom, norm, own)
        return [self.hit(e, scores[i], i + 1) for i, e in enumerate(anom + norm)]

    def _token_fallback(self, session, anom, norm, own):
        """Rule-based fallback: Jaccard overlap of word-token sets (used when no normalized line is shared)."""
        if not hasattr(self, "_tok"):
            inv = defaultdict(list)
            sizes = {}
            for d in self.store.documents:
                if d.metadata.get("label") not in (0, 1):
                    continue
                toks = set(strip_structural(d.text).lower().split())
                sizes[d.evidence_id] = len(toks)
                for t in toks:
                    inv[t].append(d.evidence_id)
            self._tok = (inv, sizes)
        inv, sizes = self._tok
        q = set(self.normalizer.normalize_session(session).normalized_text.lower().split())
        cnt = defaultdict(int)
        for t in q:
            for eid in inv.get(t, ()):
                cnt[eid] += 1
        ranked = sorted(((k / (len(q) + sizes[e] - k), e) for e, k in cnt.items() if e != own),
                        key=lambda x: (-x[0], x[1]))
        for _, e in ranked:
            lab = self.docs[e].metadata.get("label")
            if lab == 1 and len(anom) < 4 and e not in anom:
                anom.append(e)
            elif lab == 0 and not norm:
                norm.append(e)
            if len(anom) == 4 and norm:
                break
        return anom, norm


# ---------------------------------------------------------------------------
# Reasoner runs
# ---------------------------------------------------------------------------
def build(ctx, cond, sid, rng, orig_hits):
    session = ctx.sessions[sid]
    so = ctx.screener(sid)
    if cond == "ref_norag":  # notebook 11 ran the original no-RAG condition with a placeholder Screener output
        so = ScreenerOutput(session_id=sid, pred=1, logits=[0.0, 1.0], prob=[0.0, 1.0], margin=1.0)
    pb = PromptBuilder(dataset=ctx.ds, normalizer=ctx.normalizer_used)
    system_prompt, user_prompt = pb.build_prompt(session=session, screener_output=so, evidence_hits=[])
    scores = [h.score for h in orig_hits] + [0.0] * 5
    if cond in ("c1_norag_e0only", "c2_norag_omit", "ref_norag"):
        slots = []
    elif cond == "c3_random":
        picks = rng.sample(ctx.anom_ids, 4) + rng.sample(ctx.norm_ids, 1)
        slots = [(f"E{i + 1}", ctx.hit(e, scores[i], i + 1)) for i, e in enumerate(picks)]
    elif cond == "c8_rag_omit":
        slots = [(f"E{i + 1}", h) for i, h in enumerate(orig_hits)]
    elif cond == "c4_anomaly_only":
        slots = [(f"E{i + 1}", h) for i, h in enumerate(orig_hits[:4])]
    elif cond == "c5_normal_only":
        slots = [("E5", orig_hits[4])] if len(orig_hits) > 4 else []
    elif cond == "c6_no_structural":
        hits = ctx.retriever.retrieve_for_session_mixed(session, top_k_anomaly=4, top_k_normal=1)
        slots = [(f"E{i + 1}", h) for i, h in enumerate(hits)]
    elif cond == "c7_rule_retrieval":
        slots = [(f"E{i + 1}", h) for i, h in enumerate(ctx.jaccard_hits(session, scores))]
    else:
        raise ValueError(cond)
    user_prompt = user_prompt.replace("No evidence retrieved.", slot_block(slots))
    if cond in OVERRIDES:
        system_prompt = system_prompt + "\n\n" + OVERRIDES[cond]
    if cond == "c6_no_structural":
        assert STRUCTURAL_GUIDANCE in system_prompt
        system_prompt = system_prompt.replace(STRUCTURAL_GUIDANCE, STRUCTURAL_GUIDANCE_NEW)
        assert "STRUCTURAL:" not in user_prompt
    mapping = {"E0": sid, **{slot: h.evidence_id for slot, h in slots}}
    return session, so, system_prompt, user_prompt, [h for _, h in slots], mapping


def sample_ids(ds):
    """RQ2 sample: the sessions of the legacy no-RAG ablation, or the ids in --sample-file (screener protocol)."""
    if SAMPLE_FILE:
        return list(json.load(open(SAMPLE_FILE, encoding="utf-8"))[ds])
    return [r["session_id"] for r in load_jsonl(NORAG[ds])]


def run(args):
    """Returns the number of sessions that failed (0 = complete)."""
    ds = args.dataset
    ledger = Ledger(args.max_cost)
    failed_total = 0
    out_dir = OUT_ROOT / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    run_log = out_dir / "run_log.txt"
    if ledger.exceeded():
        log(f"[FAIL] budget ${ledger.max_cost:.0f} reached (ledger ${ledger.total:.2f}) - nothing to do.", run_log)
        return 0
    conds = [c for c in args.conditions if not (c == "c6_no_structural" and ds != "HDFS")]
    if "c6_no_structural" in conds and len(conds) > 1:
        sys.exit("[FAIL] run c6_no_structural on its own (it rebuilds the evidence index without STRUCTURAL)")
    no_structural = conds == ["c6_no_structural"]
    ctx = Context(ds, need_bm25=True, no_structural=no_structural, out_log=run_log)

    ids = ctx.sample_ids[: args.limit] if args.limit else ctx.sample_ids
    orig = {}
    if not no_structural:
        # Reproduced production hits are cached (BM25 over the full store is slow: ~3-8 s per session)
        cache_p = out_dir / "reproduced_hits.json"
        rep_cache = json.load(open(cache_p, encoding="utf-8")) if cache_p.exists() else {}
        missing = [sid for sid in ids if sid not in rep_cache]
        log(f"[{ds}] reproduced-hits cache: {len(ids) - len(missing)} cached, {len(missing)} to compute", run_log)
        for n, sid in enumerate(missing, 1):
            hits = ctx.retriever.retrieve_for_session_mixed(ctx.sessions[sid], top_k_anomaly=4, top_k_normal=1)
            rep_cache[sid] = [[h.evidence_id, h.score] for h in hits]
            if n % 25 == 0 or n == len(missing):
                atomic_json(rep_cache, cache_p)
                log(f"[{ds}] reproduced {n}/{len(missing)}", run_log)
        mismatches = 0
        for sid in ids:
            hits = [ctx.hit(e, sc, i + 1) for i, (e, sc) in enumerate(rep_cache[sid])]
            m = ctx.full[sid]["evidence_id_mapping"]
            want = ast.literal_eval(m) if isinstance(m, str) else m
            got = {"E0": sid, **{f"E{i + 1}": h.evidence_id for i, h in enumerate(hits)}}
            if got != want:
                mismatches += 1
            orig[sid] = hits
        log(f"[{ds}] reproduced full-run E1-E5 for {len(ids) - mismatches}/{len(ids)} sessions", run_log)
        if mismatches:
            log(f"[WARN] {mismatches} sessions retrieve different evidence than the full run", run_log)

    for cond in conds:
        out = out_dir / f"{cond}.jsonl"
        done = {r["session_id"] for r in load_jsonl(out)} if out.exists() else set()
        todo = [sid for sid in ids if sid not in done]
        log(f"[{ds}/{cond}] {len(todo)} to run ({len(done)} already done)", run_log)
        lock = threading.Lock()
        cost = [0.0]
        tokens = [0]

        def work(sid):
            if ledger.exceeded():
                return sid, None, "BUDGET"
            rng = random.Random(f"{SEED}|{ds}|{cond}|{sid}")
            session, so, sp, up, hits, mapping = build(ctx, cond, sid, rng, orig.get(sid, []))
            llm = get_client(**REASONER)
            json_errors = 0
            for attempt in range(3):
                try:
                    parsed, resp = llm.generate_json(prompt=up, system_prompt=sp)
                    break
                except json.JSONDecodeError as e:
                    json_errors += 1
                    if attempt == 2:
                        # Persistent malformed JSON (deterministic at temperature 0.1): record it as a parse
                        # failure so that it counts as done and is reported in the analysis, not retried forever.
                        res = {"session_id": sid, "condition": cond, "parse_error": str(e),
                               "evidence_id_mapping": mapping, "normalized_signature": "PARSE_ERROR",
                               "explanation": {"prediction": "anomaly", "summary": "", "signature": None,
                                               "claims": [], "insufficient_evidence": False},
                               "metrics": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                                           "latency_ms": 0.0},
                               "cost_usd": 0.0}
                        return sid, res, None
                    time.sleep(5 * (attempt + 1))
                except Exception as e:  # noqa: BLE001
                    if attempt == 2:
                        return sid, None, str(e)
                    time.sleep(5 * (attempt + 1))
            expl = TraceExplanation.from_dict(parsed)
            expl.raw_response = resp.content
            if expl.signature and expl.signature.name:
                expl.signature.name = ctx.normalizer.normalize_signature(expl.signature.name)
            res = ExplanationResult(session_id=sid, session=session, screener_output=so, evidence_hits=hits,
                                    explanation=expl, evidence_id_mapping=mapping,
                                    prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
                                    total_tokens=resp.total_tokens, latency_ms=resp.latency_ms).to_dict()
            res["condition"] = cond
            res["cost_usd"] = usd(REASONER["model"], resp.prompt_tokens, resp.completion_tokens)
            return sid, res, None

        errors = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(work, sid) for sid in todo]
            for n, f in enumerate(as_completed(futs), 1):
                sid, res, err = f.result()
                with lock:
                    if res is None:
                        if err == "BUDGET":
                            continue
                        errors += 1
                        log(f"[WARN] {cond} {sid}: {err[:200]}", run_log)
                        continue
                    cost[0] += res["cost_usd"]
                    ledger.add(f"reasoner|{ds}|{cond}", res["cost_usd"])
                    tokens[0] += res["metrics"]["total_tokens"]
                    with open(out, "a", encoding="utf-8") as fo:
                        fo.write(json.dumps(res, default=str) + "\n")
                if n % 50 == 0 or n == len(todo):
                    log(f"[{ds}/{cond}] {n}/{len(todo)} done | cost so far ${cost[0]:.2f} | "
                        f"tokens {tokens[0]:,} | {time.time() - t0:.0f}s", run_log)
        log(f"[OK] {ds}/{cond}: {len(todo) - errors} new results, {errors} errors, ${cost[0]:.2f}, "
            f"{tokens[0]:,} tokens | ledger total ${ledger.total:.2f} / ${ledger.max_cost:.0f}", run_log)
        failed_total += errors
        if ledger.exceeded():
            log(f"[FAIL] budget ${ledger.max_cost:.0f} reached - stopping. Re-run with a higher --max-cost to continue.", run_log)
            return failed_total
    return failed_total


# ---------------------------------------------------------------------------
# Judge (same prompt and span parsing as notebook 11, Section 8)
# ---------------------------------------------------------------------------
JUDGE_SYSTEM = "You are an expert log anomaly analyst evaluating explanation accuracy."
SPAN_RE = re.compile(r"(E\w+)-L(\d+)(?:\s+to\s+E\w+-L(\d+))?")


# Judge input = the paper's original format (notebook 11, Section 8): cited lines joined without source labels.
# A source-labelled variant was piloted on 2026-10-28 and NOT adopted: in a blind author audit of 20 claims where the
# two formats disagreed, the original format agreed with the author more often (11/20 vs 9/20); the labelled format
# mainly made the judge more lenient. See thesis/revision_notes/judge_audit_pilot_result.json.
JUDGE_FORMAT = "original"


def judge_prompt(claim_text, evidence_text):
    return (f"EVIDENCE (cited log lines):\n{evidence_text}\n\n"
            f"CLAIM:\n{claim_text}\n\n"
            "Is this claim factually supported by the cited evidence log lines?\n"
            "- Accept if error type, pattern, and key details are correct.\n"
            "- Reject if the claim states facts that contradict or are absent from the evidence.\n"
            "Answer with exactly YES or NO.")


def evidence_text(claim, mapping, sid_to_lines):
    for eid in claim.get("evidence_ids", []):
        if eid not in mapping:
            return None
    spans = claim.get("evidence_spans", [])
    if not spans:
        return None
    out = []
    for sp in spans:
        m = SPAN_RE.match(str(sp).strip())
        if not m:
            continue
        eid, a = m.group(1), int(m.group(2))
        b = int(m.group(3)) if m.group(3) else a
        if eid not in mapping:
            return None
        raw = mapping[eid]
        lines = sid_to_lines.get(raw[2:] if raw.startswith("E_") else raw, [])
        out.extend(lines[i - 1] for i in range(a, b + 1) if 1 <= i <= len(lines))
    return "\n".join(out) if out else None


REF_CONDITIONS = ["ref_rag_on", "ref_norag_orig"]


def condition_records(ds, cond, out_dir):
    """Records to judge. ref_* = the paper's original RAG-on (full run, sample sessions) and no-RAG outputs."""
    def norm(r):
        return {"session_id": r["session_id"],
                "explanation": ast.literal_eval(r["explanation"]) if isinstance(r["explanation"], str) else r["explanation"],
                "evidence_id_mapping": ast.literal_eval(r["evidence_id_mapping"])
                if isinstance(r["evidence_id_mapping"], str) else r["evidence_id_mapping"]}
    if cond == "ref_norag_orig":
        return [norm(r) for r in load_jsonl(NORAG[ds])]
    if cond == "ref_rag_on":
        ids = set(sample_ids(ds))
        return [norm(r) for r in load_jsonl(FULL_RUN[ds]) if r["session_id"] in ids]
    src = out_dir / f"{cond}.jsonl"
    return [norm(r) for r in load_jsonl(src)] if src.exists() else []


def judge(args):
    """Returns the number of claims left unjudged because of API errors (0 = complete)."""
    ds = args.dataset
    ledger = Ledger(args.max_cost)
    failed_total = 0
    out_dir = OUT_ROOT / ds
    out_dir.mkdir(parents=True, exist_ok=True)  # judge-only roots (R3.2) have no run step
    run_log = out_dir / "run_log.txt"
    if ledger.exceeded():
        log(f"[FAIL] budget ${ledger.max_cost:.0f} reached (ledger ${ledger.total:.2f}) - nothing to do.", run_log)
        return 0
    if ds == "BGL":
        loader = BGLDataLoader(log_file=str(REPO_ROOT / "logs" / "BGL.log"), windows_size=10, step_size=10,
                               train_ratio=0.7, split_protocol=SPLIT_PROTOCOL).load()
    else:
        loader = HDFSDataLoader(log_file=str(REPO_ROOT / "logs" / "HDFS.log"),
                                label_file=str(REPO_ROOT / "logs" / "anomaly_label_HDFS.csv"), train_ratio=0.7, split_protocol=SPLIT_PROTOCOL).load()
    sid_to_lines = {s.session_id: s.lines for s in loader.get_sessions()}
    for cond in args.conditions:
        records = condition_records(ds, cond, out_dir)
        if args.limit:  # same first-N sample sessions as `run --limit N`
            keep = set(sample_ids(ds)[: args.limit])
            records = [r for r in records if r["session_id"] in keep]
        if not records:
            continue
        cache_p = out_dir / f"judge_{cond}.json"
        cache = json.load(open(cache_p, encoding="utf-8")) if cache_p.exists() else {}
        tasks = []
        for r in records:
            mapping = r["evidence_id_mapping"]
            for i, c in enumerate(r["explanation"].get("claims", [])):
                key = f"{r['session_id']}|{i}"
                if key in cache:
                    continue
                ev = evidence_text(c, mapping, sid_to_lines)
                tasks.append((key, c.get("claim", ""), ev))
        log(f"[{ds}/{cond}] judge: {len(tasks)} claims to judge ({len(cache)} cached)", run_log)

        def work(t):
            key, claim, ev = t
            if ev is None:
                return key, "NO_STRUCTURAL", 0.0
            if MOCK_JUDGE:
                time.sleep(0.02)
                return key, ("YES" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2 else "NO"), 0.0
            if ledger.exceeded():
                return key, None, 0.0
            llm = get_client(**JUDGE)
            for attempt in range(3):
                try:
                    resp = llm.chat(messages=[{"role": "system", "content": JUDGE_SYSTEM},
                                              {"role": "user", "content": judge_prompt(claim, ev)}])
                    ans = "YES" if resp.content.strip().upper().startswith("YES") else "NO"
                    return key, ans, usd(JUDGE["model"], resp.prompt_tokens, resp.completion_tokens)
                except Exception:  # noqa: BLE001
                    time.sleep(5 * (attempt + 1))
            return key, None, 0.0

        cost = 0.0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for n, f in enumerate(as_completed([ex.submit(work, t) for t in tasks]), 1):
                key, ans, c = f.result()
                cost += c
                if c:
                    ledger.add(f"judge|{ds}|{cond}", c)
                if ans is not None:
                    cache[key] = ans
                elif not ledger.exceeded():
                    failed_total += 1
                if n % 25 == 0 or n == len(tasks):
                    atomic_json(cache, cache_p)
                    log(f"[{ds}/{cond}] judge {n}/{len(tasks)} | ${cost:.2f}", run_log)
        atomic_json(cache, cache_p)
        log(f"[OK] {ds}/{cond} judge done, ${cost:.2f} | ledger total ${ledger.total:.2f}", run_log)
        if ledger.exceeded():
            log(f"[FAIL] budget ${ledger.max_cost:.0f} reached - stopping judge.", run_log)
            return failed_total
    return failed_total


def configure_split(args):
    """Point the module paths at the artifacts of the chosen split protocol."""
    global SPLIT_PROTOCOL, SAMPLE_FILE, OUT_ROOT, MOCK_JUDGE
    SPLIT_PROTOCOL = args.split_protocol
    MOCK_JUDGE = args.mock_judge
    if args.mock_judge and (args.mode != "judge" or not args.out_root
                            or Path(args.out_root).resolve().name.startswith("rq2_fair")):
        sys.exit("[FAIL] --mock-judge needs judge mode and a scratch --out-root (never a rq2_fair* directory)")
    if args.out_root and SPLIT_PROTOCOL == "legacy":
        sys.exit("[FAIL] --out-root is not available for the legacy protocol")
    if SPLIT_PROTOCOL == "legacy":
        return
    if not args.sample_file:
        sys.exit("[FAIL] --sample-file is required with --split-protocol screener")
    SAMPLE_FILE = args.sample_file
    art = artifacts(args.dataset, SPLIT_PROTOCOL, args.run_dir)
    FULL_RUN[args.dataset] = require(art, "full_run", args.dataset)
    STORE[args.dataset] = art["evidence_store"]
    OUT_ROOT = (Path(args.out_root).resolve() if args.out_root
                else REPO_ROOT / "results" / f"rq2_fair_{SPLIT_PROTOCOL}")
    # Round 3 reference no-RAG outputs live next to the other conditions
    NORAG[args.dataset] = OUT_ROOT / args.dataset / "ref_norag.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "judge"])
    ap.add_argument("--dataset", choices=["BGL", "HDFS"], required=True)
    ap.add_argument("--conditions", nargs="+", default=[c for c in ALL_CONDITIONS if c != "c6_no_structural"])
    ap.add_argument("--limit", type=int, default=0, help="first N sample sessions only (pilot)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cost", type=float, default=100.0, help="USD cap over ALL runs (cost_ledger.json)")
    ap.add_argument("--sample-file", default=None,
                    help='JSON {"BGL": [session ids], "HDFS": [...]}: the RQ2 sample (required for screener)')
    ap.add_argument("--out-root", default=None,
                    help="output root with its own cost ledger (default results/rq2_fair_<protocol>); "
                         "R3.2 judge runs use results/r32_judge/<split>_<screener>")
    ap.add_argument("--mock-judge", action="store_true", help="no API call; deterministic answers (resume tests)")
    add_split_args(ap, per_dataset_run_dirs=False)
    args = ap.parse_args()
    configure_split(args)
    allowed = set(ALL_CONDITIONS) | (set(REF_CONDITIONS) if args.mode == "judge" else set(RUN_ONLY_REF))
    unknown = set(args.conditions) - allowed
    if unknown:
        sys.exit(f"[FAIL] unknown conditions: {unknown}")
    if args.mode == "run" and "ref_norag" in args.conditions and SPLIT_PROTOCOL == "legacy":
        sys.exit("[FAIL] ref_norag is generated only for the screener protocol (legacy uses the frozen file)")
    failed = run(args) if args.mode == "run" else judge(args)
    if failed:
        print(f"[WARN] {failed} items failed; re-run the same command to fill them in")
        sys.exit(3)


if __name__ == "__main__":
    main()

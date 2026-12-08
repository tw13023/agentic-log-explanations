"""
Explain-All Pipeline (Baseline)

This is the baseline pipeline that explains ALL predicted anomalies.
Supports two gating modes (see src/gating.py):
  Mode a (explain-all): every predicted anomaly is explained (default).
  Mode b (top-K):       only the K most uncertain anomalies are explained.
"""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from tqdm import tqdm
import numpy as np

# Ensure repo root is on sys.path when running as pipelines/explain_all.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import all components
from src.data_loader import Session, BGLDataLoader, HDFSDataLoader, get_data_loader
from src.normalizer import get_normalizer
from src.screener import Screener, ScreenerOutput
from src.evidence_store import EvidenceStore, EvidenceDoc, build_evidence_store
from src.retriever import Retriever, RetrievalHit
from src.prompt_builder import (PromptBuilder, TraceExplanation, Claim, Signature,
                                ExplanationResult)
from src.llm_client import LLMClient, LLMResponse
from src.verifier import Verifier, VerificationResult
from src.gating import GatingMode, GatingConfig, gate
from src.config_loader import load_config, get_llm_kwargs


CHRONO_MODEL = {"BGL": "./results/screener_chrono/BGL/best_model/best_model_20261027_213745.pth",
                "HDFS": "./results/screener_chrono/HDFS/best_model_HDFS/best_model_HDFS20261028_083313.pth"}
TFIDF_PREDS = {"screener": "random", "chrono": "chrono"}  # tfidf_lr_preds_<DS>_<split>_*.json per protocol


class PrecomputedScreener:
    """TF-IDF + LR Screener (R3.2): per-session anomaly probabilities stored by pipelines/baseline_tfidf_lr.py.

    pred = p > 0.5, prob = [1 - p, p], margin = |2p - 1| (= |p_anom - p_norm|, as for AllLinLog), logits = the log
    probabilities. Sessions outside the stored test set raise an error."""

    def __init__(self, dataset: str, split_protocol: str):
        import glob
        split = TFIDF_PREDS[split_protocol]
        root = Path(__file__).resolve().parent.parent
        files = sorted(glob.glob(str(root / "results" / "baselines" / f"tfidf_lr_preds_{dataset}_{split}_*.json")))
        if not files:
            raise FileNotFoundError(f"[FAIL] no stored TF-IDF + LR predictions for {dataset} ({split})")
        self.source = files[-1]
        d = json.load(open(self.source, encoding="utf-8"))
        conv = (lambda i: f"BGL_{int(i) * 10:08d}") if dataset == "BGL" else (lambda b: f"HDFS_{b}")
        self.prob = {conv(i): float(p) for i, p in zip(d["ids"], d["prob_anomaly"])}
        print(f"  TF-IDF + LR Screener: {len(self.prob):,} stored probabilities from {Path(self.source).name}")

    def screen_sessions(self, sessions) -> List[ScreenerOutput]:
        out = []
        for s in sessions:
            if s.session_id not in self.prob:
                raise KeyError(f"[FAIL] {s.session_id} has no stored TF-IDF + LR probability")
            p = min(max(self.prob[s.session_id], 1e-12), 1 - 1e-12)
            out.append(ScreenerOutput(s.session_id, int(p > 0.5), [float(np.log(1 - p)), float(np.log(p))],
                                      [1 - p, p], abs(2 * p - 1)))
        return out


@dataclass
class PipelineConfig:
    """Configuration for the Explain-All pipeline."""
    # Dataset
    dataset: str = "BGL"
    log_file: str = "./logs/BGL.log"
    model_path: str = "./best_model/best_model_20250724_072857.pth"
    
    # RAG settings
    top_k: int = 5
    top_k_anomaly: int = 4  # Number of anomaly evidence to retrieve
    top_k_normal: int = 1   # Number of normal evidence for contrast claims
    use_mixed_retrieval: bool = True  # Enable mixed retrieval (anomaly + normal)
    retriever_method: str = "bm25"
    
    # LLM settings
    llm_provider: str = "openai"
    llm_model: str = "gpt-5.1"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048
    llm_timeout: int = 120
    
    # Patterns (data-driven signature cards)
    patterns_dir: Optional[str] = None  # default: ./patterns (legacy) or ./patterns/screener_split
    
    # Output
    output_dir: str = "./results/explanations"
    save_evidence_store: bool = True
    
    # Gating
    gating_mode: str = "explain_all"  # "explain_all" or "top_k"
    gating_budget: float = 1.0         # fraction of anomalies to explain
    
    # "screener" = the Screener's own train/val/test split; "legacy" only reproduces Round 1/2 results;
    # "chrono" = the chronological split (R3.2)
    split_protocol: str = "screener"
    # "alllinlog" (the Linformer Screener) or "tfidf_lr" (R3.2 baseline: stored per-session probabilities of
    # pipelines/baseline_tfidf_lr.py, threshold 0.5, margin |2p - 1|; no retraining)
    screener: str = "alllinlog"

    # 0.0 = the canonical full run (notebook 06); only WARNING outcomes depend on it, VPR does not
    verifier_min_keyword_match_ratio: float = 0.0
    # Deterministic offline stand-in for the LLM (tests and dry runs; no API calls, no cost)
    mock_llm: bool = False

    # Limits (for testing)
    max_sessions: Optional[int] = None  # None = process all
    session_ids: Optional[List[str]] = None  # Filter to specific session IDs
    
    @classmethod
    def from_config(
        cls,
        dataset: str,
        config_path: Optional[str] = None,
        **overrides,
    ) -> "PipelineConfig":
        """Create a PipelineConfig with LLM/RAG settings from configs/config.yaml.

        Args:
            dataset:     "BGL" or "HDFS"
            config_path: Override path to config file (default: configs/config.yaml)
            **overrides: Any PipelineConfig field to override after loading.

        Example:
            config = PipelineConfig.from_config("BGL")
            config = PipelineConfig.from_config("HDFS", max_sessions=100)
        """
        cfg = load_config(config_path)
        llm = cfg.get("llm",      {})
        rag = cfg.get("rag",      {})
        ds  = cfg.get("datasets", {}).get(dataset.upper(), {})

        dataset_up = dataset.upper()
        if dataset_up == "BGL":
            default_log   = "./logs/BGL.log"
            default_model = "./best_model/best_model_20250724_072857.pth"
            default_out   = "./results"
        else:
            default_log   = "./logs/HDFS.log"
            default_model = "./best_model_HDFS/best_model_HDFS20250804_201746.pth"
            default_out   = "./results_HDFS"

        kwargs = dict(
            dataset=dataset_up,
            log_file=ds.get("log_file",   default_log),
            model_path=ds.get("model_path", default_model),
            output_dir=default_out,
            llm_provider=llm.get("provider",    "openai"),
            llm_model=llm.get("model",       "gpt-5.1"),
            llm_temperature=llm.get("temperature", 0.1),
            llm_max_tokens=llm.get("max_tokens",  2048),
            llm_timeout=llm.get("timeout",     120),
            top_k=rag.get("top_k", 5),
            retriever_method=rag.get("retriever", "bm25"),
        )
        kwargs.update(overrides)
        if kwargs.get("split_protocol") == "chrono" and "model_path" not in overrides:
            kwargs["model_path"] = CHRONO_MODEL[dataset_up]  # the Screener trained on the chronological split
        return cls(**kwargs)

    def to_dict(self) -> Dict:
        return {
            "dataset": self.dataset,
            "log_file": self.log_file,
            "model_path": self.model_path,
            "top_k": self.top_k,
            "top_k_anomaly": self.top_k_anomaly,
            "top_k_normal": self.top_k_normal,
            "use_mixed_retrieval": self.use_mixed_retrieval,
            "retriever_method": self.retriever_method,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_temperature": self.llm_temperature,
            "llm_max_tokens": self.llm_max_tokens,
            "patterns_dir": self.patterns_dir,
            "split_protocol": self.split_protocol,
            "screener": self.screener,
            "verifier_min_keyword_match_ratio": self.verifier_min_keyword_match_ratio,
            "mock_llm": self.mock_llm,
            "max_sessions": self.max_sessions,
            "gating_mode": self.gating_mode,
            "gating_budget": self.gating_budget,
        }


@dataclass
class PipelineMetrics:
    """Metrics collected during pipeline execution."""
    # Counts
    total_sessions: int = 0
    anomaly_sessions: int = 0
    explained_sessions: int = 0
    successful_explanations: int = 0
    failed_explanations: int = 0
    
    # Verification
    verification_passed: int = 0
    verification_failed: int = 0
    verification_warnings: int = 0
    
    # Signatures (NEW)
    signature_counts: Dict[str, int] = field(default_factory=dict)
    
    # Tokens & Latency
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    latencies: List[float] = field(default_factory=list)
    
    # Timing
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    
    @property
    def avg_tokens_per_explanation(self) -> float:
        if self.successful_explanations == 0:
            return 0.0
        return self.total_tokens / self.successful_explanations
    
    @property
    def avg_latency_ms(self) -> float:
        if not self.latencies:
            return 0.0
        return np.mean(self.latencies)
    
    @property
    def p95_latency_ms(self) -> float:
        if not self.latencies:
            return 0.0
        return np.percentile(self.latencies, 95)
    
    @property
    def total_time_seconds(self) -> float:
        if self.start_time is None or self.end_time is None:
            return 0.0
        return self.end_time - self.start_time
    
    @property
    def trigger_rate(self) -> float:
        """Fraction of sessions that triggered explanation."""
        if self.total_sessions == 0:
            return 0.0
        return self.anomaly_sessions / self.total_sessions
    
    @property
    def success_rate(self) -> float:
        """Fraction of explanations that succeeded."""
        if self.explained_sessions == 0:
            return 0.0
        return self.successful_explanations / self.explained_sessions
    
    @property
    def verification_pass_rate(self) -> float:
        """Fraction of explanations that passed verification."""
        total_verified = self.verification_passed + self.verification_failed
        if total_verified == 0:
            return 0.0
        return self.verification_passed / total_verified
    
    def to_dict(self) -> Dict:
        return {
            "counts": {
                "total_sessions": self.total_sessions,
                "anomaly_sessions": self.anomaly_sessions,
                "explained_sessions": self.explained_sessions,
                "successful_explanations": self.successful_explanations,
                "failed_explanations": self.failed_explanations
            },
            "verification": {
                "passed": self.verification_passed,
                "failed": self.verification_failed,
                "warnings": self.verification_warnings,
                "pass_rate": self.verification_pass_rate
            },
            "signatures": {
                "unique_count": len(self.signature_counts),
                "distribution": self.signature_counts
            },
            "tokens": {
                "total": self.total_tokens,
                "avg_per_explanation": self.avg_tokens_per_explanation
            },
            "latency": {
                "avg_ms": self.avg_latency_ms,
                "p95_ms": self.p95_latency_ms,
                "total_llm_ms": self.total_latency_ms
            },
            "rates": {
                "trigger_rate": self.trigger_rate,
                "success_rate": self.success_rate
            },
            "total_time_seconds": self.total_time_seconds
        }


class ExplainAllPipeline:
    """
    Baseline Explain-All Pipeline.
    
    Flow:
    1. Load data and split
    2. Run Screener on test set
    3. Build Evidence Store from train set
    4. For each predicted anomaly:
       a. Retrieve top-k evidence
       b. Build prompt
       c. Call LLM for explanation
       d. Parse and verify explanation
    5. Save results and metrics
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.metrics = PipelineMetrics()
        
        # Components (initialized in setup)
        self.data_loader = None
        self.screener = None
        self.evidence_store = None
        self.retriever = None
        self.prompt_builder = None
        self.llm_client = None
        self.verifier = None
        
        # Results
        self.results: List[ExplanationResult] = []
        self.verifications: List[VerificationResult] = []
    
    def setup(self) -> "ExplainAllPipeline":
        """Initialize all pipeline components."""
        print("="*60)
        print("EXPLAIN-ALL PIPELINE SETUP")
        print("="*60)
        
        # 1. Data Loader
        print(f"\n[1/6] Loading {self.config.dataset} data...")
        if self.config.dataset.upper() == "BGL":
            self.data_loader = BGLDataLoader(
                log_file=self.config.log_file, split_protocol=self.config.split_protocol
            )
        else:
            # For HDFS, need label file too
            self.data_loader = HDFSDataLoader(
                log_file=self.config.log_file,
                label_file="./logs/anomaly_label_HDFS.csv",
                split_protocol=self.config.split_protocol,
            )
        self.data_loader.load()
        self.data_loader.print_stats()
        
        # 2. Screener
        print(f"\n[2/6] Loading Screener model...")
        if self.config.screener == "tfidf_lr":
            self.screener = PrecomputedScreener(self.config.dataset, self.config.split_protocol)
        else:
            self.screener = Screener.from_pretrained(
                dataset=self.config.dataset,
                model_path=self.config.model_path
            )
        
        # 3. Evidence Store (train split only; a cached store is reused only if it was built from this train split)
        print(f"\n[3/6] Building Evidence Store...")
        suffix = "" if self.config.split_protocol == "legacy" else f"_{self.config.split_protocol}"
        evidence_path = Path(self.config.output_dir) / f"evidence_store_{self.config.dataset}{suffix}.json"
        train_ids = {s.session_id for s in self.data_loader.get_train()}
        if evidence_path.exists():
            print(f"  Loading from {evidence_path}")
            self.evidence_store = EvidenceStore(self.config.dataset)
            self.evidence_store.load(str(evidence_path))
            cached_ids = {d.session_id for d in self.evidence_store.get_documents_by_type("session")}
            if cached_ids != train_ids:
                raise RuntimeError(
                    f"[FAIL] {evidence_path} was not built from the current '{self.config.split_protocol}' train "
                    f"split ({len(cached_ids - train_ids):,} extra, {len(train_ids - cached_ids):,} missing "
                    f"sessions). Delete or move it to rebuild."
                )
        else:
            self.evidence_store = build_evidence_store(
                self.data_loader,
                self.config.dataset,
                save_path=str(evidence_path) if self.config.save_evidence_store else None
            )
        
        # 4. Normalizer (needed by PromptBuilder and Retriever)
        self.normalizer = get_normalizer(self.config.dataset)
        
        # 5. Signature cards — add BEFORE building BM25 index so cards are searchable
        self._load_signature_cards()
        
        # 6. Retriever — build index AFTER signature cards are in the evidence store
        print(f"\n[4/7] Building Retriever...")
        self.retriever = Retriever(
            self.evidence_store,
            method=self.config.retriever_method
        )
        self.retriever.build_index()
        
        # 7. Prompt Builder (with normalizer for structural summary injection)
        print(f"\n[5/7] Initializing Prompt Builder...")
        self.prompt_builder = PromptBuilder(
            dataset=self.config.dataset,
            normalizer=self.normalizer,
        )
        
        # 8. LLM Client
        print(f"\n[6/7] Initializing LLM Client...")
        self._thread_local = threading.local()
        self.llm_client = self._make_llm_client()
        
        if self.config.mock_llm:
            print("  [OK] Mock LLM (offline, no API calls)")
        elif not self.llm_client.is_available():
            print(f"  [WARN] LLM ({self.config.llm_model}) is not available!")
            if self.config.llm_provider == "ollama":
                print(f"    Start Ollama with: ollama serve")
                print(f"    Pull model with: ollama pull {self.config.llm_model}")
            else:
                print(f"    Check API key and network connectivity for provider: {self.config.llm_provider}")
        else:
            print(f"  [OK] LLM ({self.config.llm_model}) is available")
        
        # 9. Verifier
        self.verifier = Verifier(
            min_keyword_match_ratio=self.config.verifier_min_keyword_match_ratio,
            dataset=self.config.dataset,
        )
        
        print("\n" + "="*60)
        print("SETUP COMPLETE")
        print("="*60)
        
        return self
    
    def _make_llm_client(self):
        if self.config.mock_llm:
            return MockLLMClient(self.config.llm_model)
        return LLMClient(
            provider=self.config.llm_provider,
            model=self.config.llm_model,
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
            timeout=self.config.llm_timeout
        )

    def _thread_llm_client(self):
        """One client per worker thread (requests.Session is not guaranteed to be thread-safe)."""
        client = getattr(self._thread_local, "client", None)
        if client is None:
            client = self._thread_local.client = self._make_llm_client()
        return client

    def _load_signature_cards(self) -> None:
        """Load data-driven patterns from JSON and add as signature cards.
        
        IMPORTANT: Must be called BEFORE retriever.build_index() so that
        signature cards are included in the BM25 index and can be retrieved.
        """
        dataset = self.config.dataset.lower()
        patterns_dir = self.config.patterns_dir or (
            "./patterns" if self.config.split_protocol == "legacy" else f"./patterns/{self.config.split_protocol}_split"
        )
        patterns_file = Path(patterns_dir) / f"{dataset}_patterns.json"
        
        if not patterns_file.exists():
            if self.config.split_protocol != "legacy":
                raise FileNotFoundError(
                    f"[FAIL] {patterns_file} missing. Signature cards must be derived from the "
                    f"'{self.config.split_protocol}' train split (notebooks/05_signature_audit.ipynb)."
                )
            print(f"\n[SIG] No patterns file found at {patterns_file} -- skipping signature cards")
            return
        
        print(f"\n[SIG] Loading signature cards from {patterns_file}...")
        with open(patterns_file, 'r', encoding='utf-8') as f:
            patterns = json.load(f)
        for pattern_id, info in patterns.items():
            # BGL uses 'fingerprint', HDFS uses 'merge_key'
            pattern_key = info.get('merge_key', info.get('fingerprint', 'N/A'))
            sig_text = f"""ERROR SIGNATURE: {info['name']}
Description: {info['description']}

Key Indicators: {', '.join(info['keywords'])}
Frequency: {info['frequency']} occurrences in training data

Pattern Characteristics:
  - Fingerprint: {pattern_key}
"""
            doc = EvidenceDoc(
                evidence_id=f"E_SIG_{pattern_id}",
                session_id=pattern_id,
                text=sig_text,
                evidence_type="signature",
                metadata={
                    "label": 1,
                    "dataset": self.config.dataset,
                    "signature_name": info['name'],
                    "frequency": info['frequency'],
                    "keywords": info['keywords'],
                }
            )
            self.evidence_store.documents.append(doc)
            self.evidence_store._id_to_doc[doc.evidence_id] = doc
        
        print(f"  Added {len(patterns)} signature cards")
        print(f"  Evidence store now has {len(self.evidence_store.documents):,} documents")
    
    def run(self) -> "ExplainAllPipeline":
        """Run the full pipeline."""
        self.metrics.start_time = time.time()
        
        print("\n" + "="*60)
        print("RUNNING EXPLAIN-ALL PIPELINE")
        print("="*60)
        
        # Get test sessions
        test_sessions = self.data_loader.get_test()
        if self.config.session_ids:
            id_set = set(self.config.session_ids)
            test_sessions = [s for s in test_sessions if s.session_id in id_set]
        elif self.config.max_sessions:
            test_sessions = test_sessions[:self.config.max_sessions]
        
        self.metrics.total_sessions = len(test_sessions)
        print(f"\nProcessing {len(test_sessions)} test sessions...")
        
        # Step 1: Screen all sessions
        print("\n[Step 1] Running Screener...")
        screener_outputs = self.screener.screen_sessions(test_sessions)
        
        # Get anomalies (apply gating)
        gating_cfg = GatingConfig(
            mode=GatingMode(self.config.gating_mode),
            budget=self.config.gating_budget,
        )
        anomaly_pairs = gate(test_sessions, screener_outputs, gating_cfg)
        all_anomalies = sum(1 for o in screener_outputs if o.is_anomaly)
        self.metrics.anomaly_sessions = all_anomalies
        if gating_cfg.mode == GatingMode.TOP_K and gating_cfg.budget < 1.0:
            print(f"  Found {all_anomalies} predicted anomalies, "
                  f"gated to {len(anomaly_pairs)} (B={gating_cfg.budget:.0%})")
        else:
            print(f"  Found {len(anomaly_pairs)} predicted anomalies ({len(anomaly_pairs)/len(test_sessions):.1%})")
        
        # Step 2: Explain each anomaly
        print(f"\n[Step 2] Explaining anomalies...")
        
        for session, screener_output in tqdm(anomaly_pairs, desc="Explaining"):
            self.metrics.explained_sessions += 1
            
            try:
                result = self._explain_session(session, screener_output)
                self.results.append(result)
                self.metrics.successful_explanations += 1
                self.metrics.total_tokens += result.total_tokens
                self.metrics.total_latency_ms += result.latency_ms
                self.metrics.latencies.append(result.latency_ms)
                
                # Track signature (NEW)
                if result.explanation.signature:
                    sig_name = result.explanation.signature.name
                    self.metrics.signature_counts[sig_name] = self.metrics.signature_counts.get(sig_name, 0) + 1
                
            except Exception as e:
                self.metrics.failed_explanations += 1
                print(f"\n  [FAIL] Failed to explain {session.session_id}: {e}")
        
        # Step 3: Verify explanations (with E0 text for keyword matching)
        print(f"\n[Step 3] Verifying explanations...")
        self._verify_all_explanations()
        
        self.metrics.end_time = time.time()
        
        # Print summary
        self._print_summary()
        
        return self
    
    def _verify_all_explanations(self) -> None:
        """Verify all explanations with E0 text for accurate keyword matching."""
        for result in self.results:
            query_session_text = "\n".join(result.session.lines)
            v = self.verifier.verify(
                explanation=result.explanation,
                evidence_hits=result.evidence_hits,
                evidence_id_mapping=result.evidence_id_mapping,
                query_session_text=query_session_text
            )
            v.session_id = result.session_id
            self.verifications.append(v)
            result.verification = v.to_dict()
            
            if v.passed:
                self.metrics.verification_passed += 1
            else:
                self.metrics.verification_failed += 1
            self.metrics.verification_warnings += v.warning_checks
    
    def _explain_session(
        self,
        session: Session,
        screener_output: ScreenerOutput,
        llm_client=None,
    ) -> ExplanationResult:
        """Generate explanation for a single session."""
        llm_client = llm_client or self.llm_client
        # Retrieve evidence (mixed or standard)
        if self.config.use_mixed_retrieval:
            # Mixed retrieval: anomaly exemplars + normal for contrast claims
            evidence_hits = self.retriever.retrieve_for_session_mixed(
                session,
                top_k_anomaly=self.config.top_k_anomaly,
                top_k_normal=self.config.top_k_normal
            )
        else:
            # Standard retrieval: top-k any label
            evidence_hits = self.retriever.retrieve_for_session(
                session,
                top_k=self.config.top_k
            )
        
        # Build prompt
        system_prompt, user_prompt = self.prompt_builder.build_prompt(
            session, screener_output, evidence_hits
        )
        evidence_id_mapping = self.prompt_builder.build_evidence_id_mapping(session, evidence_hits)
        
        # Call LLM
        try:
            parsed_json, llm_response = llm_client.generate_json(
                prompt=user_prompt,
                system_prompt=system_prompt
            )
            explanation = TraceExplanation.from_dict(parsed_json)
            explanation.raw_response = llm_response.content
            
            # Normalize signature name (strip severity, canonical error types)
            if explanation.signature and explanation.signature.name:
                explanation.signature.name = self.normalizer.normalize_signature(
                    explanation.signature.name
                )
            
        except json.JSONDecodeError as e:
            # Try to salvage partial response
            explanation = TraceExplanation(
                prediction="anomaly",
                summary=f"JSON parse error: {e}",
                claims=[],
                insufficient_evidence=True,
                raw_response=llm_response.content if 'llm_response' in dir() else ""
            )
            llm_response = LLMResponse(
                content="",
                model=self.config.llm_model,
                latency_ms=0
            )
        
        return ExplanationResult(
            session_id=session.session_id,
            session=session,
            screener_output=screener_output,
            evidence_hits=evidence_hits,
            explanation=explanation,
            evidence_id_mapping=evidence_id_mapping,
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
            total_tokens=llm_response.total_tokens,
            latency_ms=llm_response.latency_ms
        )
    
    def _print_summary(self) -> None:
        """Print pipeline execution summary."""
        print("\n" + "="*60)
        print("PIPELINE SUMMARY")
        print("="*60)
        
        m = self.metrics
        
        print(f"\nSessions:")
        print(f"  Total: {m.total_sessions:,}")
        print(f"  Anomalies (trigger): {m.anomaly_sessions:,} ({m.trigger_rate:.1%})")
        
        print(f"\nExplanations:")
        print(f"  Attempted: {m.explained_sessions:,}")
        print(f"  Successful: {m.successful_explanations:,} ({m.success_rate:.1%})")
        print(f"  Failed: {m.failed_explanations:,}")
        
        print(f"\nVerification:")
        print(f"  Passed: {m.verification_passed:,}")
        print(f"  Failed: {m.verification_failed:,}")
        print(f"  Warnings: {m.verification_warnings:,}")
        print(f"  Pass rate: {m.verification_pass_rate:.1%}")
        
        # Signature distribution (NEW)
        if m.signature_counts:
            print(f"\nSignatures ({len(m.signature_counts)} unique):")
            sorted_sigs = sorted(m.signature_counts.items(), key=lambda x: -x[1])
            for sig_name, count in sorted_sigs[:10]:  # Top 10
                print(f"  {sig_name}: {count:,}")
            if len(sorted_sigs) > 10:
                print(f"  ... and {len(sorted_sigs) - 10} more")
        
        print(f"\nTokens:")
        print(f"  Total: {m.total_tokens:,}")
        print(f"  Avg/explanation: {m.avg_tokens_per_explanation:.0f}")
        
        print(f"\nLatency:")
        print(f"  Total LLM time: {m.total_latency_ms/1000:.1f}s")
        print(f"  Avg/explanation: {m.avg_latency_ms:.0f}ms")
        print(f"  P95: {m.p95_latency_ms:.0f}ms")
        print(f"  Total pipeline time: {m.total_time_seconds:.1f}s")
    
    def save_results(self, output_path: Optional[str] = None) -> str:
        """Save results to JSONL file."""
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = Path(self.config.output_dir) / f"explanations_{self.config.dataset}_{timestamp}.jsonl"
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            for result in self.results:
                f.write(result.to_json() + "\n")
        
        print(f"\n[OK] Results saved to: {output_path}")
        
        # Also save metrics
        metrics_path = output_path.with_suffix(".metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump({
                "config": self.config.to_dict(),
                "metrics": self.metrics.to_dict()
            }, f, indent=2)
        
        print(f"[OK] Metrics saved to: {metrics_path}")
        
        return str(output_path)

    # ------------------------------------------------------------------
    # Resumable, concurrent run (Round 3)
    # ------------------------------------------------------------------
    # Settings that must not change when a run directory is resumed.
    _IDENTITY_KEYS = (
        "dataset", "split_protocol", "model_path", "llm_provider", "llm_model", "llm_temperature",
        "llm_max_tokens", "top_k", "top_k_anomaly", "top_k_normal", "use_mixed_retrieval", "retriever_method",
        "patterns_dir", "gating_mode", "gating_budget", "verifier_min_keyword_match_ratio", "mock_llm", "screener",
    )
    # Defaults for identity keys added later, so that earlier run directories still resume
    _IDENTITY_DEFAULTS = {"screener": "alllinlog"}

    def run_resumable(
        self,
        run_dir: str,
        workers: int = 8,
        max_anomalies: Optional[int] = None,
        max_consecutive_failures: int = 20,
    ) -> Dict:
        """Explain the gated anomalies concurrently, appending one JSONL record per finished session.

        Rerunning with the same run_dir skips sessions that already have a record, so completed (paid) calls are
        never repeated. Failed sessions are logged to failures.jsonl and retried on the next run.
        """
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        self._check_run_identity(run_dir)

        test_sessions, screener_outputs = self._load_or_screen(run_dir)
        gating_cfg = GatingConfig(mode=GatingMode(self.config.gating_mode), budget=self.config.gating_budget)
        anomaly_pairs = gate(test_sessions, screener_outputs, gating_cfg)
        if max_anomalies:
            anomaly_pairs = anomaly_pairs[:max_anomalies]

        expl_path = run_dir / "explanations.jsonl"
        done = self._completed_ids(expl_path)
        pending = [(s, o) for s, o in anomaly_pairs if s.session_id not in done]
        print(f"\n[RESUME] {len(anomaly_pairs):,} sessions selected; {len(done):,} already done; "
              f"{len(pending):,} to explain with {workers} workers")

        def work(session, output):
            return self._explain_session(session, output, llm_client=self._thread_llm_client())

        handled, consecutive = set(), 0
        with open(expl_path, "a", encoding="utf-8") as fout, \
                open(run_dir / "failures.jsonl", "a", encoding="utf-8") as ffail:

            def handle(future, session):
                nonlocal consecutive
                handled.add(session.session_id)
                try:
                    result = future.result()
                except Exception as e:
                    consecutive += 1
                    ffail.write(json.dumps({"session_id": session.session_id, "error": str(e)[:500],
                                            "time": datetime.now().isoformat()}) + "\n")
                    ffail.flush()
                    return
                consecutive = 0
                fout.write(json.dumps(self._verified_record(result), ensure_ascii=False) + "\n")
                fout.flush()
                os.fsync(fout.fileno())

            executor = ThreadPoolExecutor(max_workers=workers)
            futures = {executor.submit(work, s, o): s for s, o in pending}
            try:
                for future in tqdm(as_completed(futures), total=len(futures), desc="Explaining"):
                    handle(future, futures[future])
                    if consecutive >= max_consecutive_failures:
                        raise RuntimeError(
                            f"[FAIL] {consecutive} consecutive failures (see failures.jsonl); stopping. "
                            f"Rerun the same command to resume."
                        )
            finally:
                # Keep every call that already finished (it is paid); drop calls that have not started.
                executor.shutdown(wait=True, cancel_futures=True)
                for future, session in futures.items():
                    if future.done() and not future.cancelled() and session.session_id not in handled:
                        handle(future, session)

        return self._finalize_run(run_dir, test_sessions, screener_outputs, anomaly_pairs)

    def _verified_record(self, result: ExplanationResult) -> Dict:
        v = self.verifier.verify(
            explanation=result.explanation,
            evidence_hits=result.evidence_hits,
            evidence_id_mapping=result.evidence_id_mapping,
            query_session_text="\n".join(result.session.lines),
        )
        v.session_id = result.session_id
        result.verification = v.to_dict()
        record = result.to_dict()
        # Same top-level fields as the canonical full-run JSONL (notebook 06)
        record["verification_passed"] = v.passed
        record["verification_checks"] = v.total_checks
        record["verification_failed_checks"] = v.failed_checks
        return record

    def _run_identity(self) -> Dict:
        cfg = self.config
        return {k: getattr(cfg, k) for k in self._IDENTITY_KEYS}

    def _check_run_identity(self, run_dir: Path) -> None:
        path = run_dir / "run_config.json"
        identity = self._run_identity()
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                    cwd=Path(__file__).resolve().parent.parent).stdout.strip()
        except OSError:
            commit = ""
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            diff = {k: (saved["identity"].get(k, self._IDENTITY_DEFAULTS.get(k)), v) for k, v in identity.items()
                    if saved["identity"].get(k, self._IDENTITY_DEFAULTS.get(k)) != v}
            if diff:
                raise RuntimeError(f"[FAIL] {run_dir} was created with different settings: {diff}")
            if saved.get("git_commit") != commit:
                print(f"  [WARN] code commit changed since this run started: {saved.get('git_commit')} -> {commit}")
            return
        path.write_text(json.dumps({"identity": identity, "config": self.config.to_dict(), "git_commit": commit,
                                    "created": datetime.now().isoformat(timespec="seconds")}, indent=2),
                        encoding="utf-8")

    def _load_or_screen(self, run_dir: Path):
        """Screen the test split once per run directory and reuse the stored outputs on resume."""
        test_sessions = self.data_loader.get_test()
        if self.config.session_ids:
            id_set = set(self.config.session_ids)
            test_sessions = [s for s in test_sessions if s.session_id in id_set]
        path = run_dir / "screener_outputs.jsonl"
        if path.exists():
            stored = {}
            with open(path, encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    stored[d["session_id"]] = ScreenerOutput(d["session_id"], d["pred"], d["logits"], d["prob"],
                                                             d["margin"])
            if set(stored) != {s.session_id for s in test_sessions}:
                raise RuntimeError(f"[FAIL] {path} does not cover exactly the current test sessions")
            print(f"  [RESUME] reusing {len(stored):,} stored Screener outputs")
            return test_sessions, [stored[s.session_id] for s in test_sessions]
        print(f"\n[Screener] scoring {len(test_sessions):,} test sessions...")
        outputs = self.screener.screen_sessions(test_sessions)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for s, o in zip(test_sessions, outputs):
                f.write(json.dumps({**o.to_dict(), "label": s.label}) + "\n")
        tmp.replace(path)
        return test_sessions, outputs

    @staticmethod
    def _completed_ids(path: Path) -> set:
        """Session ids with a complete record; a torn last line (crash mid-write) is cut off."""
        if not path.exists():
            return set()
        done, good_bytes = set(), 0
        with open(path, "rb") as f:
            for raw in f:
                try:
                    done.add(json.loads(raw)["session_id"])
                except (json.JSONDecodeError, KeyError, UnicodeDecodeError):
                    break
                good_bytes += len(raw)
        if good_bytes < path.stat().st_size:
            print(f"  [WARN] truncating an incomplete last record in {path}")
            with open(path, "r+b") as f:
                f.truncate(good_bytes)
        return done

    def _finalize_run(self, run_dir: Path, test_sessions, screener_outputs, anomaly_pairs) -> Dict:
        records = {}
        with open(run_dir / "explanations.jsonl", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                records[d["session_id"]] = d
        selected = [s.session_id for s, _ in anomaly_pairs]
        recs = [records[i] for i in selected if i in records]
        failed_open = [i for i in selected if i not in records]

        labels = np.array([s.label for s in test_sessions])
        preds = np.array([o.pred for o in screener_outputs])
        tp = int(((preds == 1) & (labels == 1)).sum()); fp = int(((preds == 1) & (labels == 0)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum()); tn = int(((preds == 0) & (labels == 0)).sum())

        def f1(p, r):
            return 2 * p * r / (p + r) if p + r else 0.0
        p1 = tp / (tp + fp) if tp + fp else 0.0; r1 = tp / (tp + fn) if tp + fn else 0.0
        p0 = tn / (tn + fn) if tn + fn else 0.0; r0 = tn / (tn + fp) if tn + fp else 0.0

        prompt_t = [r["metrics"]["prompt_tokens"] for r in recs]
        compl_t = [r["metrics"]["completion_tokens"] for r in recs]
        lat = [r["metrics"]["latency_ms"] for r in recs]
        sig_counts: Dict[str, int] = {}
        for r in recs:
            sig_counts[r["normalized_signature"]] = sig_counts.get(r["normalized_signature"], 0) + 1
        price_in, price_out = TABLE22_PRICE_PER_M.get(self.config.llm_model, (0.0, 0.0))
        passed = sum(bool(r["verification_passed"]) for r in recs)

        metrics = {
            "config": self.config.to_dict(),
            "complete": not failed_open,
            "screener_test": {"sessions": len(test_sessions), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                              "macro_precision": (p0 + p1) / 2, "macro_recall": (r0 + r1) / 2,
                              "macro_f1": (f1(p0, r0) + f1(p1, r1)) / 2},
            "explanations": {"selected": len(selected), "done": len(recs), "missing_or_failed": len(failed_open),
                             "verification_passed": passed, "vpr": passed / len(recs) if recs else 0.0,
                             "warning_checks": sum(r["verification"].get("warning_checks", 0) for r in recs)},
            "signatures": {"unique": len(sig_counts),
                           "distribution": dict(sorted(sig_counts.items(), key=lambda kv: -kv[1]))},
            "tokens": {"prompt_mean": float(np.mean(prompt_t)) if recs else 0.0,
                       "completion_mean": float(np.mean(compl_t)) if recs else 0.0,
                       "prompt_total": int(sum(prompt_t)), "completion_total": int(sum(compl_t))},
            "latency_ms": {"mean": float(np.mean(lat)) if recs else 0.0,
                           "median": float(np.median(lat)) if recs else 0.0,
                           "p95": float(np.percentile(lat, 95)) if recs else 0.0},
            "cost_usd_table22_price": (sum(prompt_t) * price_in + sum(compl_t) * price_out) / 1e6,
        }
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        e = metrics["explanations"]
        print(f"\n[{'OK' if metrics['complete'] else 'WARN'}] {e['done']:,}/{e['selected']:,} explained; "
              f"VPR {e['vpr']:.1%}; {metrics['signatures']['unique']} signatures; "
              f"mean tokens {metrics['tokens']['prompt_mean']:.0f} + {metrics['tokens']['completion_mean']:.0f}; "
              f"cost ~US${metrics['cost_usd_table22_price']:.2f}; metrics -> {run_dir / 'metrics.json'}")
        return metrics


# GPT-5.1 list price used for Table 22 (US$ per 1M input / output tokens, October 2026)
TABLE22_PRICE_PER_M = {"gpt-5.1": (1.25, 10.0)}


class MockLLMClient:
    """Deterministic offline LLM stand-in: a schema-valid explanation derived from the prompt, no API calls."""

    def __init__(self, model: str = "mock"):
        self.model = model

    def is_available(self) -> bool:
        return True

    def generate_json(self, prompt: str, system_prompt: Optional[str] = None, **_):
        digest = hashlib.sha256((system_prompt or "").encode("utf-8") + prompt.encode("utf-8")).hexdigest()
        time.sleep(0.02)
        parsed = {
            "prediction": "anomaly",
            "summary": f"mock {digest[:12]}",
            "signature": {"name": f"MOCK__SIG_{int(digest[:2], 16) % 7}", "matched_evidence_ids": ["E1"]},
            "claims": [
                {"type": "observation", "claim": "mock observation", "evidence_ids": ["E0"], "evidence_spans": ["E0-L1"]},
                {"type": "pattern_match", "claim": "mock pattern", "evidence_ids": ["E1"], "evidence_spans": ["E1-L1"]},
                {"type": "contrast", "claim": "mock contrast", "evidence_ids": ["E5"], "evidence_spans": ["E5-L1"]},
            ],
            "insufficient_evidence": False,
        }
        content = json.dumps(parsed)
        n_in = len(prompt) // 4
        return parsed, LLMResponse(content=content, model=self.model, prompt_tokens=n_in, completion_tokens=100,
                                   total_tokens=n_in + 100, latency_ms=20.0)


def run_explain_all_pipeline(
    dataset: str = "BGL",
    max_sessions: Optional[int] = None,
    config_path: Optional[str] = None,
) -> ExplainAllPipeline:
    """
    Convenience function to run the Explain-All pipeline.
    LLM settings are read from configs/config.yaml (llm.provider, llm.model, ...).
    To switch models, edit configs/config.yaml instead of changing code.

    Args:
        dataset:      "BGL" or "HDFS"
        max_sessions: Limit number of test sessions (for testing)
        config_path:  Override path to config file (default: configs/config.yaml)

    Returns:
        Completed pipeline object
    """
    config = PipelineConfig.from_config(
        dataset, config_path=config_path, max_sessions=max_sessions
    )
    pipeline = ExplainAllPipeline(config)
    pipeline.setup()
    pipeline.run()
    pipeline.save_results()
    return pipeline


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run the Explain-All pipeline (concurrent and resumable). Rerun the same command to resume."
    )
    parser.add_argument("--dataset", type=str, default="BGL", choices=["BGL", "HDFS"])
    parser.add_argument("--split-protocol", default="screener", choices=["screener", "legacy", "chrono"])
    parser.add_argument("--screener", default="alllinlog", choices=["alllinlog", "tfidf_lr"],
                        help="alllinlog (Linformer; chrono split loads the chronological checkpoint) or tfidf_lr")
    parser.add_argument("--max-anomalies", type=int, default=None,
                        help="Explain only the first N gated anomalies of the test split (pilot runs)")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent LLM calls")
    parser.add_argument("--run-dir", type=str, default=None,
                        help="Run directory; reuse it to resume (default: <output_dir>/round3_runs/<name>)")
    parser.add_argument("--mock-llm", action="store_true", help="Offline deterministic LLM stand-in (no cost)")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config.yaml (default: configs/config.yaml)")

    args = parser.parse_args()

    config = PipelineConfig.from_config(
        args.dataset, config_path=args.config, split_protocol=args.split_protocol, mock_llm=args.mock_llm,
        screener=args.screener,
    )
    run_dir = args.run_dir or str(
        Path(config.output_dir) / "round3_runs" / (
            f"{args.dataset}_{args.split_protocol}_{args.screener}_{'mock_' if args.mock_llm else ''}"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
    )
    print(f"Run directory: {run_dir}")
    pipeline = ExplainAllPipeline(config)
    pipeline.setup()
    pipeline.run_resumable(run_dir, workers=args.workers, max_anomalies=args.max_anomalies)

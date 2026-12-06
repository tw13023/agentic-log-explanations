# Supplementary material: reproducibility details

Generated 2026-10-29 from repository commit `4ee6333` by `pipelines/export_reproducibility.py`. Prompts, schema, normalisation rules and checks below are exported from the code that produced the results.

## S1. Software and hardware

- Python 3.12.11
- torch 2.7.1+cu128
- numpy 2.3.1
- scikit-learn 1.7.0
- scipy 1.16.0
- pandas 2.3.1
- tiktoken 0.9.0
- linformer 0.2.3
- rank-bm25 0.2.2
- openai 1.97.0
- matplotlib 3.10.3
- GPU: NVIDIA GeForce RTX 4080 Laptop GPU (12 GB) for Screener training and inference
- Reasoner LLM: OpenAI `gpt-5.1` (API; listed as deprecated by the provider in October 2026)
- Faithfulness judge: OpenAI `gpt-4.1` (API)

## S2. Data, sessions and splits

- Datasets: BGL and HDFS from LogHub (`BGL.log`, `HDFS.log`, `anomaly_label_HDFS.csv`).
- Sessions: BGL fixed windows of 10 lines with step 10 (a window is anomalous if any line carries an alert label); HDFS one session per `block_id` with the LogHub block label.
- Two stratified 70/15/15 splits of the same sessions are used:
  1. **Screener split** (training, validation and the detection results of Section 4.2): `sklearn.model_selection.train_test_split(..., stratify=labels, random_state=42)` (`screener_training/allinlog_*_inMem_GPT4BPE.ipynb`, reproduced by `pipelines/*_screener.py`).
  2. **Reasoner split** (evidence store, explained sessions, RQ1-RQ3): `src/data_loader.py`, stratified with `random.seed(42); random.shuffle(...)` per class.
- The Screener was trained before the Reasoner pipeline and is used as a frozen detector. The two splits are independent partitions, so most Reasoner test sessions belong to the Screener's training split:

| Reasoner test sessions | n | in Screener train | in Screener val | in Screener test |
|---|---|---|---|---|
| BGL, all | 71,221 | 49,802 (69.9%) | 10,768 (15.1%) | 10,651 (15.0%) |
| BGL, anomalous | 5,854 | 4,121 (70.4%) | 893 (15.3%) | 840 (14.3%) |
| HDFS, all | 86,260 | 60,453 (70.1%) | 12,853 (14.9%) | 12,954 (15.0%) |
| HDFS, anomalous | 2,526 | 1,738 (68.8%) | 384 (15.2%) | 404 (16.0%) |

- Consequences: the evidence store (Reasoner train) and the explained sessions (Reasoner test) are disjoint, so retrieval and explanation are evaluated without leakage. The Screener's predictions and margins on the Reasoner test sessions are mostly computed on sessions it was trained on; this affects only which sessions are explained (near-ceiling detection) and the margin-based gating of RQ3. The chronological-split analysis (Section 4.2 / 4.6) uses a Screener trained and evaluated on one consistent chronological split.

## S3. Screener (AllLinLog) configuration

Source: training notebooks `screener_training/allinlog_BGL_inMem_GPT4BPE.ipynb` and `allinlog_HDFS_inMEM_GPT4BPE.ipynb`; checkpoints `best_model/best_model_20250724_072857.pth` (BGL) and `best_model_HDFS/best_model_HDFS20250804_201746.pth` (HDFS).

| Setting | BGL | HDFS |
|---|---|---|
| Tokeniser | GPT-4 BPE (`tiktoken` cl100k_base) on raw lines, no log parsing, no text cleaning (`clean_log = False`) | same |
| Maximum sequence length (position embeddings of the checkpoint; no BGL / HDFS session is longer, so no input is truncated; checked 2026-10-29 over all 474,796 / 575,061 sessions) | 2,549 tokens | 15,166 tokens |
| Encoder | 1 Linformer layer, 4 heads, embedding 128, feed-forward 128, k = 32 | same |
| Dropout | 0.5 | 0.4 |
| Minority oversampling ratio (beta) | 0.4 | 0.4 |
| Loss | weighted cross-entropy, class weights [1.0, 4.0] | same |
| Optimiser | AdamW, lr 5e-4, weight decay 1e-2, eps 1e-8; ReduceLROnPlateau (factor 0.1) | same |
| Batch size / max epochs / early-stopping patience | 8 / 50 / 30 | 8 / 50 / 30 |
| Split seed | 42 | 42 |

## S4. Evidence store, normalisation and retrieval

- BGL: 332,356 training sessions in the evidence store (27,315 anomalous, 305,041 normal); 34 signature pattern cards from `patterns/bgl_patterns.json` are added to the BM25 index but are never returned as E1-E5.
- HDFS: 402,542 training sessions in the evidence store (11,786 anomalous, 390,756 normal); 26 signature pattern cards from `patterns/hdfs_patterns.json` are added to the BM25 index but are never returned as E1-E5.
- Retrieval: BM25 (`rank_bm25.BM25Okapi`, k1 = 1.5, b = 0.75) over normalised session text; mixed retrieval returns the top 4 anomalous sessions (E1-E4) and the top normal session (E5) for each query (notebook 06: `TOP_K_ANOMALY = 4`, `TOP_K_NORMAL = 1`); no sampling of normal documents.

### S4.1 Normalisation rules applied to every line (all datasets)

| # | Regular expression | Replacement |
|---|---|---|
| 1 | `\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b` | `<IPV4>` |
| 2 | `\b[0-9a-fA-F:]{7,39}\b` | `<IPV6>` |
| 3 | `\b([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b` | `<MAC>` |
| 4 | `\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b` | `<UUID>` |
| 5 | `\b0x[0-9a-fA-F]+\b` | `<HEX>` |
| 6 | `\b[0-9a-fA-F]{8,}\b` | `<HEX>` |
| 7 | `\bblk_-?\d+\b` | `<BLOCK_ID>` |
| 8 | `\/[\w\-\.\/]+` | `<PATH>` |
| 9 | `https?:\/\/[^\s]+` | `<URL>` |
| 10 | `\b[\w\.-]+@[\w\.-]+\.\w+\b` | `<EMAIL>` |
| 11 | `\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z&#124;[+-]\d{2}:?\d{2})?\b` | `<TIMESTAMP>` |
| 12 | `\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b` | `<TIME>` |
| 13 | `\b(?:Jan&#124;Feb&#124;Mar&#124;Apr&#124;May&#124;Jun&#124;Jul&#124;Aug&#124;Sep&#124;Oct&#124;Nov&#124;Dec)\s+\d{1,2}\b` | `<DATE>` |
| 14 | `\b0x[0-9a-fA-F]{6,16}\b` | `<MEMADDR>` |
| 15 | `:(\d{1,5})\b` | `:<PORT>` |
| 16 | `\bpid[=:\s]*\d+\b` | `pid=<PID>` |
| 17 | `\btid[=:\s]*\d+\b` | `tid=<TID>` |
| 18 | `\bthread[=:\s]*\d+\b` | `thread=<TID>` |
| 19 | `\b\d{6,}\b` | `<NUM>` |
| 20 | `\b\d{2,5}\b` | `<NUM>` |

### S4.2 Additional BGL rules

| # | Regular expression | Replacement |
|---|---|---|
| 1 | `\bR\d{2}-M\d-N\d-C:J\d{2}-U\d{2}\b` | `<NODE>` |
| 2 | `\bR\d{2}-M\d-N\d(?:-C)?(?:-J\d{2})?(?:-U\d{2})?\b` | `<NODE>` |
| 3 | `\bcore\.\d+\b` | `core.<CORE>` |
| 4 | `\b[0-9a-fA-F]{8}\b` | `<HEX8>` |
| 5 | `\bDDR\(\d+,\d+,\d+\)` | `DDR(<MEMLOC>)` |
| 6 | `\(\d+,\d+,\d+\)` | `(<COORD>)` |

### S4.3 Additional HDFS rules

| # | Regular expression | Replacement |
|---|---|---|
| 1 | `\bblk_-?\d+\b` | `<BLOCK>` |
| 2 | `\b\d+\.\d+\.\d+\.\d+:\d+\b` | `<DATANODE>` |
| 3 | `/user/[\w/]+` | `<HDFS_PATH>` |
| 4 | `/tmp/[\w/]+` | `<TMP_PATH>` |
| 5 | `replicas=\d+` | `replicas=<NUM>` |
| 6 | `size=\d+` | `size=<SIZE>` |

### S4.4 HDFS structural summary (appended as the last line of each HDFS session)

```python
    def structural_summary(self, session) -> Optional[str]:
        """
        Build a structural summary for HDFS sessions.

        HDFS anomalies are structurally distinct (same vocabulary, different
        sequence patterns). This injects discriminative tokens that BM25 can
        use to differentiate anomaly from normal sessions.

        Returns:
            Structural annotation string, e.g.:
            "STRUCTURAL: receives=4 received=2 allocate=1 responder=3
             INCOMPLETE_PIPELINE EXCESS_REPLICATION"
        """
        text = "\n".join(session.lines).lower()

        # Count key HDFS operations
        receives = len(re.findall(r'receiving block', text))
        received = len(re.findall(r'received block', text))
        allocate = len(re.findall(r'allocateblock|namesystem\.allocateblock', text))
        addstoredblock = len(re.findall(r'addstoredblock', text))
        responder = len(re.findall(r'packetresponder', text))
        exceptions = len(re.findall(r'exception|error|failed', text))
        writeblock = len(re.findall(r'writeblock', text))
        delete = len(re.findall(r'delete block|invalidate', text))

        # Build counts line
        parts = [
            "STRUCTURAL:",
            f"receives={receives}",
            f"received={received}",
            f"allocate={allocate}",
            f"addstoredblock={addstoredblock}",
            f"responder={responder}",
            f"exceptions={exceptions}",
        ]

        # Add discriminative tags based on structural anomalies
        tags = []
        if receives > 0 and received < receives:
            tags.append("INCOMPLETE_PIPELINE")
        if addstoredblock > 3:
            tags.append("EXCESS_REPLICATION")
        if exceptions > 0:
            tags.append("HAS_EXCEPTION")
        if writeblock > 0 and exceptions > 0:
            tags.append("WRITE_FAILURE")
        if delete > 0:
            tags.append("BLOCK_DELETION")
        if receives > 0 and responder == 0:
            tags.append("MISSING_ACKNOWLEDGMENT")
        if addstoredblock > 0 and allocate == 0:
            tags.append("ORPHAN_BLOCK")

        if tags:
            parts.extend(tags)
        else:
            parts.append("NORMAL_FLOW")

        return " ".join(parts)
```

### S4.5 Signature normalisation

BGL:

```python
    def normalize_signature(self, name: str) -> str:
        """
        Normalize a BGL signature name to canonical form.

        Strips severity labels (INFO, WARN, ERROR, FATAL, WARNING, SEVERE)
        from any position, handles RAS_ prefixes, collapses verbose
        LLM-generated names, and maps to correct components.

        Handles all LLM output patterns::

            KERNEL__FATAL__DATA_TLB_ERROR          → KERNEL__DATA_TLB_ERROR
            KERNEL__FATAL_data_TLB_ERROR           → KERNEL__DATA_TLB_ERROR
            KERNEL__FATAL__data TLB error interrupt → KERNEL__DATA_TLB_ERROR
            RAS_APP_FATAL__CIOD_STREAM_ERROR       → APP__CIOD_STREAM_ERROR
            KERNEL__FATAL__kernel terminated for reason 1001
                                                   → KERNEL__KERNEL_TERMINATED
        """
        upper = name.upper()

        # Handle names without __ that match known patterns
        if "__" not in name:
            cleaned = re.sub(r'[^A-Z0-9_]', '_', upper).strip('_')
            if 'RTS_PANIC' in cleaned:
                return "KERNEL__KERNEL_TERMINATED"
            return upper

        severity_labels = {"INFO", "WARN", "ERROR", "FATAL", "WARNING", "SEVERE"}

        # ── 1. Split on __ and strip pure severity segments ──
        segments = [s.upper() for s in name.split("__")]
        non_sev = [s for s in segments if s not in severity_labels]

        if len(non_sev) < 2:
            # All error-type segments were severity labels; keep the last one
            # e.g. KERNEL__FATAL → prefix=KERNEL, error_type=FATAL
            segments = [segments[0]] + [segments[-1]] if len(segments) >= 2 else segments
        else:
            segments = non_sev

        if len(segments) < 2:
            return upper

        # ── 2. Clean component prefix ──
        prefix = segments[0]

        # Strip RAS_ prefix  (RAS_APP_FATAL → APP_FATAL → APP)
        if prefix.startswith("RAS_"):
            prefix = prefix[4:]

        # Strip severity suffix from component  (APP_FATAL → APP)
        for suffix in ("_FATAL", "_INFO", "_WARN", "_ERROR", "_WARNING", "_SEVERE"):
            if prefix.endswith(suffix):
                prefix = prefix[: -len(suffix)]
                break

        # ── 3. Rejoin error type segments ──
        error_type = "_".join(segments[1:]) if len(segments) > 2 else segments[1]

        # Normalize whitespace and special characters
        error_type = error_type.replace(" ", "_")
        error_type = re.sub(r'[^A-Z0-9_]', '_', error_type)
        error_type = re.sub(r'_+', '_', error_type)
        error_type = error_type.strip('_')

        # ── 4. Verbose pattern collapsing (before severity-prefix strip) ──
        if ('KERNEL_TERMINATED' in error_type
                or 'TERMINATED_FOR_REASON' in error_type):
            error_type = "KERNEL_TERMINATED"
        elif 'RTS_PANIC' in error_type:
            error_type = "KERNEL_TERMINATED"
        elif ('CIOSTREAM' in error_type
              or ('CIOD' in error_type
                  and 'ERROR_READING_MESSAGE' in error_type)
              or ('CIOD' in error_type
                  and 'FAILED_TO_READ_MESSAGE_PREFIX' in error_type)):
            error_type = "CIOD_STREAM_ERROR"
        elif ('RECEIVING_PACKET' in error_type
              and 'TREE_NETWORK' in error_type):
            error_type = "NETWORK_RECEIVE_ERROR"
        elif ('MOUNT' in error_type
              and ('UNABLE' in error_type or 'FILESYSTEM' in error_type)):
            error_type = "LUSTRE_MOUNT_FAILED"
        elif ('BAD_MESSAGE_HEADER' in error_type
              and error_type != 'BAD_MESSAGE_HEADER'):
            error_type = "BAD_MESSAGE_HEADER"
        elif error_type == "APP_FATAL":
            error_type = "FATAL_ERROR"
        # Coordinate exceeds dimension (any axis)
        elif 'COORDINATE_EXCEEDS' in error_type:
            error_type = "COORDINATE_EXCEEDS_DIMENSION"
        # Midplane switch controller verbose names
        elif 'MIDPLANESWITCHCONTROLLER' in error_type:
            error_type = "MIDPLANE_SWITCH_ERROR"
        # CIOD program image / loading errors (extremely verbose paths)
        elif ('CIOD' in error_type
              and ('PROGRAM_IMAGE' in error_type
                   or 'ERROR_LOADING' in error_type)):
            error_type = "CIOD_PROGRAM_IMAGE_ERROR"
        # LR/CR/XER/CTR register dumps
        elif ('LR_' in error_type and 'CR_' in error_type
              and 'XER_' in error_type):
            error_type = "REGISTER_DUMP"
        # Torus sender retransmission verbose names
        elif ('TORUS_SENDER' in error_type
              and 'RETRANSMISSION' in error_type):
            error_type = "TORUS_RECEIVER_ERROR"
        # Duplicate canonical rank mapping (verbose node map error)
        elif 'DUPLICATE_CANONICAL_RANK' in error_type:
            error_type = "NODE_MAP_ERROR"
            prefix = "APP"
        # PrepareForService / nodecard shutdown
        elif 'PREPAREFORSERVICE' in error_type:
            error_type = "NODE_CARD_STATUS_ERROR"
            prefix = "LINKCARD"

        # ── 4b. Non-standard component prefix → fold into error type ──
        _VALID = self._VALID_COMPONENTS
        if prefix not in _VALID:
            # e.g. HARDWARE__WARNING → error_type = HARDWARE_WARNING
            error_type = f"{prefix}_{error_type}"
            prefix = "KERNEL"

        # ── 5. Strip severity PREFIX from error type ──
        #   FATAL_DATA_TLB_ERROR → DATA_TLB_ERROR
        #   but keep FATAL_ERROR, FATAL_MESSAGE as-is
        if error_type not in self._SEVERITY_PREFIX_SAFE:
            for sev in ("FATAL_", "INFO_", "WARN_", "WARNING_",
                        "ERROR_", "SEVERE_"):
                if error_type.startswith(sev):
                    error_type = error_type[len(sev):]
                    break

        # ── 6. Canonical error type ──
        # Handle severity-only error types (e.g. KERNEL__FATAL → KERNEL__FATAL_ERROR)
        if error_type in self._SEVERITY_ONLY:
            error_type = self._SEVERITY_ONLY[error_type]
        error_type = self._ERROR_TYPE_CANONICAL.get(error_type, error_type)

        # ── 7. Determine correct component ──
        component = self._COMPONENT_MAP.get(error_type, None)
        if component is None:
            component = prefix if prefix in self._VALID_COMPONENTS else "KERNEL"

        return f"{component}__{error_type}"
```

HDFS:

```python
    def normalize_signature(self, name: str) -> str:
        """
        Normalize an HDFS signature name to use correct component prefixes.

        Strips severity labels (INFO, WARN, ERROR, FATAL) from any position,
        maps to correct HDFS components, and consolidates duplicate error types
        to canonical forms.

        Handles all LLM output patterns:
          - DATANODE_INFO__BLOCK_WRITE_FAILURE  (severity as prefix suffix)
          - DATANODE__INFO__BLOCK_WRITE_FAILURE  (severity as middle segment)
          - DATANODE__BLOCK_WRITE_FAILURE        (already clean)

        Args:
            name: Raw LLM-generated signature name

        Returns:
            Normalized name like "DATANODE__BLOCK_WRITE_FAILURE"
        """
        if "__" not in name:
            return name

        # Split into all segments and strip severity from any position
        severity_labels = {"INFO", "WARN", "ERROR", "FATAL"}
        segments = [s.upper() for s in name.split("__")]
        segments = [s for s in segments if s not in severity_labels]

        if len(segments) < 2:
            # Degenerate — only one segment left after stripping
            return name

        # First segment is the component prefix (may have _INFO etc. as suffix)
        prefix_upper = segments[0]
        for suffix in ("_INFO", "_WARN", "_ERROR", "_FATAL"):
            if prefix_upper.endswith(suffix):
                prefix_upper = prefix_upper[: -len(suffix)]
                break

        # Remaining segments rejoin as the error type
        error_upper = "_".join(segments[1:]) if len(segments) > 2 else segments[1]

        # Normalize spaces to underscores (LLM sometimes uses spaces)
        error_upper = error_upper.replace(" ", "_")

        # --- Determine correct HDFS component ---
        component = self._COMPONENT_MAP.get(error_upper, None)

        if component is None:
            valid_prefixes = ("DATANODE", "NAMENODE", "FSDATASET", "BLOCKSCANNER")
            if prefix_upper in valid_prefixes:
                component = prefix_upper
            else:
                component = "DATANODE"  # safe fallback

        # --- Canonical error type ---
        canonical_error = self._ERROR_TYPE_CANONICAL.get(error_upper, error_upper)

        return f"{component}__{canonical_error}"
```

## S5. Reasoner prompts and output schema

LLM settings: `gpt-5.1`, temperature 0.1, JSON mode, at most 2,048 completion tokens, 120 s timeout, one request per explained session, no prompt caching.

Prompt assembly (`src/prompt_builder.py`, `PromptBuilder.build_prompt`): the system prompt is fixed per dataset. The user prompt contains the Screener's anomaly probability and margin, the query session E0 with line numbers (BGL: raw lines; HDFS: normalised lines followed by the structural summary line), and the retrieved sessions E1-E5 as normalised text with line numbers. Length limits (100,000 characters for E0 with head-and-tail truncation, 50,000 characters per retrieved session) were never reached in the full runs (longest E0 3,612 / 6,768 characters and longest retrieved session 3,969 / 7,724 characters for BGL / HDFS; checked 2026-10-29), so no prompt input was truncated.

### S5.1 System prompt (BGL)

```
You are an expert log analyst producing forensic, evidence-grounded explanations.
Your task is to analyze a log session flagged as anomalous by an ML screener
(F1-score = 0.996) and provide an evidence-grounded explanation.
The screener is almost always correct — trust its verdict by default.
You may override it ONLY with very high confidence that the session is normal.

DATASET: BlueGene/L supercomputer RAS (Reliability, Availability, Serviceability) logs
COMPONENTS IN LOGS: KERNEL, APP, MMCS, LINKCARD

EVIDENCE FORMAT:
- Each evidence block has LINE NUMBERS: E0-L1, E0-L2, E1-L1, E1-L2, etc.
- [E0] = The query session being analyzed
- [E1]-[E4] = Retrieved anomaly exemplars from historical corpus (for pattern matching)
- [E5] = A NORMAL (non-anomalous) session, provided specifically for contrast claims.
  Use E5 to show how E0 differs from normal behavior.

CLAIM TYPES (you MUST produce at least one of each type when evidence allows):
- "observation": Direct observation from E0 - MUST include COUNT or POSITION
- "pattern_match": Pattern matches anomaly exemplars (E1-E4) - MUST name the signature
- "contrast": Differs from normal evidence (E5) - MUST list "E0 has X, E5 lacks X" explicitly

=== SIGNATURE NAMING ===
Create a signature from the ACTUAL log content you see:
- Format: COMPONENT__ERROR_TYPE (double underscore separator, NO severity)
- Component: Extract the ACTUAL component from the log.
  For HDFS logs: DATANODE, NAMENODE, FSDATASET, BLOCKSCANNER (from dfs.* class names).
  For BGL logs: KERNEL, APP, MMCS, LINKCARD (from the RAS subsystem field).
- ErrorType: Describe what went wrong (e.g. DATA_TLB_ERROR, BLOCK_WRITE_FAILURE).
- Do NOT include severity (WARN, ERROR, FATAL, INFO) in the signature — all sessions are already confirmed anomalies.

Example valid signatures for this dataset: KERNEL__DATA_TLB_ERROR, KERNEL__DATA_STORAGE_INTERRUPT, APP__CIOD_STREAM_ERROR
NOTE: These are examples of the FORMAT. You MUST create YOUR OWN signature based on what you see in [E0].

=== OUTPUT JSON SCHEMA ===
{
    "prediction": "anomaly",
    "summary": "<SIGNATURE>: <quantified observation> at <line range>",
    "signature": {
        "name": "<COMPONENT__ERROR_TYPE from actual logs>",
        "matched_evidence_ids": ["E1", "E2"]
    },
    "claims": [
        {
            "type": "observation",
            "claim": "E0 contains <COUNT> <what> at lines <range>.",
            "evidence_ids": ["E0"],
            "evidence_spans": ["E0-L3", "E0-L5 to E0-L9"]
        },
        {
            "type": "pattern_match", 
            "claim": "The pattern <keywords from logs> matches signature <YOUR SIGNATURE>.",
            "evidence_ids": ["E0", "E1"],
            "evidence_spans": ["E0-L4", "E1-L2"]
        },
        {
            "type": "contrast",
            "claim": "E0 has <X> at E0-L7; E5 (normal) shows no such errors.",
            "evidence_ids": ["E0", "E5"],
            "evidence_spans": ["E0-L7", "E5-L1 to E5-L20"]
        }
    ],
    "insufficient_evidence": false
}

=== CRITICAL RULES ===
1. READ the actual [E0] log content - do NOT copy from examples
2. IDENTIFY component and severity FROM THE LOGS 
3. CREATE a unique signature that describes THIS specific anomaly
4. QUANTIFY: count errors, specify line ranges (L1 to L10 = 10 lines inclusive, not 9)
5. CITE specific evidence_spans for each claim
6. RESPECT LINE RANGES: Each evidence block shows its valid range (e.g., "10 lines: E0-L1 to E0-L10"). NEVER reference a line number beyond the stated maximum.
7. SPAN FORMAT: Each evidence_span string MUST be either a single line "E0-L8" or a range with " to " separator "E0-L5 to E0-L10".  NEVER use bare evidence IDs ("E5"), "E0-L5-E0-L10", "E0-L5/E0-L10", or any other separator.  For contrast claims where normal evidence has NO errors, cite the full range: "E5-L1 to E5-L35".
8. NEVER use "STRUCTURAL" as an evidence_span value.  The word STRUCTURAL describes a category of anomaly, NOT a line reference.  Always cite actual line numbers like "E0-L15" or "E0-L20 to E0-L25".
9. evidence_spans MUST NOT be empty — every claim MUST cite at least one span in E<n>-L<line> format.
10. You MUST output exactly 3 claims: one "observation", one "pattern_match", one "contrast".  Do NOT omit any claim type.
11. Your claim text MUST include keywords that actually appear in the cited evidence lines (e.g., if E0-L8 says "Got exception while serving", your claim must mention "exception" or "serving").
12. NEVER use placeholder line numbers such as "Lx", "L?", "L??", or "Lnn".  Every span MUST have a concrete numeric line number (e.g., "E1-L3").  If you cannot determine the exact line, OMIT that span entirely rather than guessing.

SCOPE: You produce forensic explanations only. Do NOT infer root causes or remediation.
```

### S5.2 System prompt (HDFS)

```
You are an expert log analyst producing forensic, evidence-grounded explanations.
Your task is to analyze a log session flagged as anomalous by an ML screener
(F1-score = 0.996) and provide an evidence-grounded explanation.
The screener is almost always correct — trust its verdict by default.
You may override it ONLY with very high confidence that the session is normal.

DATASET: Hadoop Distributed File System logs
COMPONENTS IN LOGS: DATANODE, NAMENODE, FSDATASET, BLOCKSCANNER

=== HDFS ANOMALY ANALYSIS PROCEDURE ===
The ML screener that flagged this session has F1-score = 0.996 — it is almost
always correct.  TRUST the screener's anomaly verdict by default.

HDFS anomalies fall into two categories:

STEP 1 — Scan for EXPLICIT errors:
  Look for lines containing WARN, ERROR, FATAL, IOException, "exception",
  "Got exception while serving", "Receiving empty packet", "Redundant
  addStoredBlock", "BlockInfo not found", "does not belong to any file".
  If you find ANY such lines, cite THOSE lines as the anomaly evidence.
  Do NOT cite normal INFO lines (Receiving block, Received block,
  PacketResponder, writeBlock, allocateBlock) as errors — these are
  routine HDFS operations that appear in EVERY session.

STEP 2 — If NO explicit errors exist, this is a STRUCTURAL / SUBTLE anomaly:
  The screener detected a pattern that is statistically anomalous even though
  every individual log line looks normal.  These anomalies are real — they
  represent unusual operation sequences, timing, or counts that a neural
  network can detect but human eyes cannot easily see.

  In this case:
  - Set "prediction": "anomaly" (trust the screener)
  - If E0 has a "STRUCTURAL:" summary line, use the operation counts and
    tags to describe the anomaly (e.g. INCOMPLETE_PIPELINE, EXCESS_REPLICATION)
  - If no STRUCTURAL line, explain that the screener detected a subtle
    statistical anomaly in the operation sequence and cite the full E0
    log range as evidence
  - Compare with normal evidence (E5) to highlight any differences
    in operation counts or ordering, even if subtle
  - Set "insufficient_evidence": true ONLY if you truly cannot find any
    difference from normal sessions — but still predict "anomaly"

SCREENER FALSE POSITIVE — use ONLY with very high confidence:
  You may set "prediction": "normal" ONLY when ALL of these are true:
  - The anomaly probability is close to the threshold (< 0.7)
  - ALL log lines are completely routine
  - The session is IDENTICAL to the normal evidence session (E5)
  - You are confident the screener made an error
  The screener's F1=0.996 means false positives are rare (~0.4%).
  When in doubt, trust the screener.

CRITICAL: Normal HDFS operations you must NEVER call errors:
  - "Receiving block" (routine start of block transfer)
  - "Received block" (successful block receipt)
  - "PacketResponder ... for block ... terminating" (normal close)
  - "writeBlock ... received exception" is an ERROR — but plain
    "writeBlock" without exception is normal.

EVIDENCE FORMAT:
- Each evidence block has LINE NUMBERS: E0-L1, E0-L2, E1-L1, E1-L2, etc.
- [E0] = The query session being analyzed
- [E1]-[E4] = Retrieved anomaly exemplars from historical corpus (for pattern matching)
- [E5] = A NORMAL (non-anomalous) session, provided specifically for contrast claims.
  Use E5 to show how E0 differs from normal behavior.

CLAIM TYPES (you MUST produce at least one of each type when evidence allows):
- "observation": Direct observation from E0 - MUST include COUNT or POSITION
- "pattern_match": Pattern matches anomaly exemplars (E1-E4) - MUST name the signature
- "contrast": Differs from normal evidence (E5) - MUST list "E0 has X, E5 lacks X" explicitly

=== SIGNATURE NAMING ===
Create a signature from the ACTUAL log content you see:
- Format: COMPONENT__ERROR_TYPE (double underscore separator, NO severity)
- Component: Extract the ACTUAL component from the log.
  For HDFS logs: DATANODE, NAMENODE, FSDATASET, BLOCKSCANNER (from dfs.* class names).
  For BGL logs: KERNEL, APP, MMCS, LINKCARD (from the RAS subsystem field).
- ErrorType: Describe what went wrong (e.g. DATA_TLB_ERROR, BLOCK_WRITE_FAILURE).
- Do NOT include severity (WARN, ERROR, FATAL, INFO) in the signature — all sessions are already confirmed anomalies.

Example valid signatures for this dataset: DATANODE__BLOCK_WRITE_FAILURE, NAMENODE__INCOMPLETE_PIPELINE, DATANODE__BLOCK_RECEIVE_FAILURE
NOTE: These are examples of the FORMAT. You MUST create YOUR OWN signature based on what you see in [E0].

=== OUTPUT JSON SCHEMA ===
{
    "prediction": "anomaly",
    "summary": "<SIGNATURE>: <quantified observation> at <line range>",
    "signature": {
        "name": "<COMPONENT__ERROR_TYPE from actual logs>",
        "matched_evidence_ids": ["E1", "E2"]
    },
    "claims": [
        {
            "type": "observation",
            "claim": "E0 contains <COUNT> <what> at lines <range>.",
            "evidence_ids": ["E0"],
            "evidence_spans": ["E0-L3", "E0-L5 to E0-L9"]
        },
        {
            "type": "pattern_match", 
            "claim": "The pattern <keywords from logs> matches signature <YOUR SIGNATURE>.",
            "evidence_ids": ["E0", "E1"],
            "evidence_spans": ["E0-L4", "E1-L2"]
        },
        {
            "type": "contrast",
            "claim": "E0 has <X> at E0-L7; E5 (normal) shows no such errors.",
            "evidence_ids": ["E0", "E5"],
            "evidence_spans": ["E0-L7", "E5-L1 to E5-L20"]
        }
    ],
    "insufficient_evidence": false
}

=== CRITICAL RULES ===
1. READ the actual [E0] log content - do NOT copy from examples
2. IDENTIFY component and severity FROM THE LOGS 
3. CREATE a unique signature that describes THIS specific anomaly
4. QUANTIFY: count errors, specify line ranges (L1 to L10 = 10 lines inclusive, not 9)
5. CITE specific evidence_spans for each claim
6. RESPECT LINE RANGES: Each evidence block shows its valid range (e.g., "10 lines: E0-L1 to E0-L10"). NEVER reference a line number beyond the stated maximum.
7. SPAN FORMAT: Each evidence_span string MUST be either a single line "E0-L8" or a range with " to " separator "E0-L5 to E0-L10".  NEVER use bare evidence IDs ("E5"), "E0-L5-E0-L10", "E0-L5/E0-L10", or any other separator.  For contrast claims where normal evidence has NO errors, cite the full range: "E5-L1 to E5-L35".
8. NEVER use "STRUCTURAL" as an evidence_span value.  The word STRUCTURAL describes a category of anomaly, NOT a line reference.  Always cite actual line numbers like "E0-L15" or "E0-L20 to E0-L25".
9. evidence_spans MUST NOT be empty — every claim MUST cite at least one span in E<n>-L<line> format.
10. You MUST output exactly 3 claims: one "observation", one "pattern_match", one "contrast".  Do NOT omit any claim type.
11. Your claim text MUST include keywords that actually appear in the cited evidence lines (e.g., if E0-L8 says "Got exception while serving", your claim must mention "exception" or "serving").
12. NEVER use placeholder line numbers such as "Lx", "L?", "L??", or "Lnn".  Every span MUST have a concrete numeric line number (e.g., "E1-L3").  If you cannot determine the exact line, OMIT that span entirely rather than guessing.

SCOPE: You produce forensic explanations only. Do NOT infer root causes or remediation.
```

### S5.3 User prompt template (BGL)

```
Analyze this LOG SESSION that was flagged as ANOMALOUS by our detection model.

=== [E0] QUERY SESSION TO ANALYZE ===
Session ID: {session_id}
Anomaly Probability: {anomaly_prob:.2%}
Confidence Margin: {margin:.4f}

Log Content (with line numbers):
{log_content}

=== RETRIEVED EVIDENCE ===
The following evidence sessions were retrieved from our historical corpus for comparison.
Each line is prefixed with its span ID (e.g., E1-L3 = Evidence 1, Line 3).
{evidence_block}

=== YOUR TASK ===
Analyze [E0] and produce a forensic explanation:
1. READ the actual log content in E0 carefully
2. IDENTIFY the component (KERNEL, APP, MMCS, LINKCARD for BGL; DATANODE, NAMENODE for HDFS)
3. CREATE a signature: COMPONENT__ERROR_TYPE (no severity in the name)
4. COUNT errors, note LINE NUMBERS (E0-L5, E0-L8, etc.)
5. COMPARE with E1-E4 (anomaly exemplars) and E5 (normal session) to support your analysis

Output ONLY a valid JSON object with no additional text.
```

### S5.4 User prompt template (HDFS)

```
Analyze this LOG SESSION that was flagged as ANOMALOUS by our detection model.

=== [E0] QUERY SESSION TO ANALYZE ===
Session ID: {session_id}
Anomaly Probability: {anomaly_prob:.2%}
Confidence Margin: {margin:.4f}

Log Content (with line numbers):
{log_content}

=== RETRIEVED EVIDENCE ===
The following evidence sessions were retrieved from our historical corpus for comparison.
Each line is prefixed with its span ID (e.g., E1-L3 = Evidence 1, Line 3).
{evidence_block}

=== YOUR TASK ===
Analyze [E0] and produce a forensic explanation:
1. READ the actual log content in E0 carefully
2. IDENTIFY the component (KERNEL, APP, MMCS, LINKCARD for BGL; DATANODE, NAMENODE for HDFS)
3. CREATE a signature: COMPONENT__ERROR_TYPE (no severity in the name)
4. COUNT errors, note LINE NUMBERS (E0-L5, E0-L8, etc.)
5. COMPARE with E1-E4 (anomaly exemplars) and E5 (normal session) to support your analysis

Output ONLY a valid JSON object with no additional text.
```

### S5.5 Trace schema (JSON)

```json
{
  "type": "object",
  "required": [
    "prediction",
    "summary",
    "signature",
    "claims"
  ],
  "properties": {
    "prediction": {
      "type": "string",
      "enum": [
        "anomaly",
        "normal"
      ],
      "description": "The classification of this log session"
    },
    "summary": {
      "type": "string",
      "description": "A brief forensic summary (1-2 sentences) with specific details"
    },
    "signature": {
      "type": "object",
      "required": [
        "name",
        "matched_evidence_ids"
      ],
      "properties": {
        "name": {
          "type": "string",
          "description": "Anomaly signature name: COMPONENT_SEVERITY__ERROR_TYPE (e.g., RAS_KERNEL_FATAL__DATA_STORAGE_INTERRUPT)"
        },
        "matched_evidence_ids": {
          "type": "array",
          "items": {
            "type": "string"
          },
          "description": "Evidence IDs that match this signature"
        }
      },
      "description": "Anomaly signature for clustering and deduplication"
    },
    "claims": {
      "type": "array",
      "items": {
        "type": "object",
        "required": [
          "type",
          "claim",
          "evidence_ids",
          "evidence_spans"
        ],
        "properties": {
          "type": {
            "type": "string",
            "enum": [
              "observation",
              "pattern_match",
              "contrast"
            ],
            "description": "Claim type: observation (from E0), pattern_match (matches anomaly exemplars), contrast (differs from normal)"
          },
          "claim": {
            "type": "string",
            "description": "A specific, quantified claim about the anomaly"
          },
          "evidence_ids": {
            "type": "array",
            "items": {
              "type": "string"
            },
            "description": "List of evidence IDs: E0, E1, E2, etc."
          },
          "evidence_spans": {
            "type": "array",
            "items": {
              "type": "string"
            },
            "description": "Specific line references.  EACH element must be exactly E<n>-L<line> (e.g. E0-L8) or a range E<n>-L<start> to E<n>-L<end> (e.g. E0-L5 to E0-L10).  NO other format."
          }
        }
      },
      "description": "List of typed claims, each backed by specific evidence spans"
    },
    "insufficient_evidence": {
      "type": "boolean",
      "description": "True if the provided evidence is insufficient to explain the anomaly"
    }
  }
}
```

## S6. Verifier

The canonical full runs used `Verifier(min_keyword_match_ratio=0.0)` (notebook 06); `pipelines/explain_all.py` uses 0.15. Only FAIL outcomes decide VPR; the threshold affects a WARNING only.

| Check | Outcome on violation |
|---|---|
| Required fields present (prediction, summary, claims) | FAIL |
| Every referenced evidence identifier is in the prompt | FAIL |
| At least 80% of claims cite evidence | FAIL |
| Every span is well formed and within the line range of its evidence | FAIL |
| Signature present, not UNKNOWN, in COMPONENT__ERROR_TYPE format | FAIL |
| Cited query lines contain a severity cue when the session has non-INFO severity lines | FAIL |
| Claim keywords occur in the cited evidence document / cited lines | WARNING |
| Claims shorter than 10 characters; claims without spans | WARNING |
| Count consistency of quoted messages (`check_counts=True`, added in the revision; off in the full run) | WARNING |

Severity keywords:

```
WARN, ERROR, FATAL, SEVERE, exception, Exception, IOException, Could not read from stream, Got exception while serving, Redundant addStoredBlock, BlockInfo not found, does not belong to any file, Receiving empty packet, failed, FAILED
```

## S7. Faithfulness judge

`gpt-4.1`, temperature 0.0; one request per claim. The judge receives only the raw log lines cited by the claim, joined without source labels; structural summary lines are not part of the raw logs and are therefore never shown. A claim that cites an identifier absent from the prompt is scored NO without a request. The answer is YES if it starts with YES.

System message:

```
You are an expert log anomaly analyst evaluating explanation accuracy.
```

User message:

```
EVIDENCE (cited log lines):
{cited lines}

CLAIM:
{claim}

Is this claim factually supported by the cited evidence log lines?
- Accept if error type, pattern, and key details are correct.
- Reject if the claim states facts that contradict or are absent from the evidence.
Answer with exactly YES or NO.
```

## S8. Gating, statistics and human evaluation

- Uncertainty u = 1 - margin of the Screener; Novelty n = 1 - bm25_max / max(bm25_max); Combined = average of the two (alpha = 0.5); budgets B in {0.1, 0.2, 0.5}.
- Random baseline: 1,000 seeds; empirical one-sided p-values, Holm correction over budgets; bootstrap 95% CIs for the deterministic strategies (`pipelines/rq3_gating_independent.py`).
- Paired comparisons of conditions: per-session faithfulness, bootstrap 95% CI (10,000 resamples, seed 42), Wilcoxon signed-rank test, Holm correction within dataset (`pipelines/rq2_fair_summary.py`).
- Human evaluation: 50 sessions per dataset (stratified random sample, seed 42), rubric v1: correctness, completeness and evidence grounding on 1-5, actionable Y/N; three raters (the author and two independent raters), same instrument, no access to other ratings; Krippendorff's alpha (ordinal) and Gwet's AC1/AC2 (`pipelines/rq1_inter_rater.py`).

## S9. Frozen inputs and scripts

| Result | Script (no LLM) | Frozen input |
|---|---|---|
| RQ1 tables | `pipelines/rq1_explanation_quality.py`, `rq1_inter_rater.py` | `inputs/rq1/` |
| Verifier stress test, count check | `pipelines/rq1_verifier_stress_test.py`, `rq1_count_check.py` | `inputs/FullRunExplained/` |
| RQ2 and fair baselines | `pipelines/rq2_rag_ablation.py`, `rq2_fair_summary.py` | `inputs/rq2/`, `results/rq2_fair/` |
| RQ3 gating | `pipelines/rq3_cost_quality_gating.py`, `rq3_gating_independent.py`, `rq3_gating_mix_shift.py` | `inputs/rq3/` |
| Overhead, case studies | `pipelines/cost_overhead.py`, `fig_case_studies.py` | `inputs/FullRunExplained/` |
| Reasoner runs (calls the LLM) | `notebooks/06_full_run.ipynb`, `pipelines/rq2_fair_baselines.py` | - |

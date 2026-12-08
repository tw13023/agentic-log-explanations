"""
Session Data Loader for BGL and HDFS datasets.

Provides unified Session objects for all downstream modules.

Split protocols
---------------
- "screener" (default): the session construction and the stratified 70/15/15 split of the Screener training
  notebooks (screener_training/allinlog_*_GPT4BPE.ipynb), i.e. two sklearn.train_test_split calls with
  random_state=42. The Reasoner, the evidence store and gating then use exactly the Screener's train/val/test sets.
- "legacy": the per-class random.shuffle split (and, for HDFS, the looser line grouping) that produced the
  Round 1 and Round 2 Reasoner results. Use it only to reproduce those frozen results.
- "chrono": the chronological 70/15/15 split of the chronological Screener notebooks and
  pipelines/baseline_tfidf_lr.py chrono_split (Reviewer 3, R3.2). Sessions are built as for "screener"; BGL keeps
  log order, HDFS blocks are ordered by their first timestamp (stable sort over first appearance in the log);
  train = first int(n*0.7), val = next int(n*0.15), test = the rest. No shuffling, no stratification.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional, Literal, Iterator, Sequence, Tuple, TypeVar
from pathlib import Path
import random
import re
from tqdm import tqdm

SPLIT_PROTOCOLS = ("screener", "legacy", "chrono")
SplitProtocol = Literal["screener", "legacy", "chrono"]
_T = TypeVar("_T")


def screener_split(
    items: Sequence[_T],
    labels: Sequence[int],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[_T], List[_T], List[_T]]:
    """Reproduce the Screener notebooks' stratified split; `items` must be in session-construction order."""
    from sklearn.model_selection import train_test_split

    train, temp, _, temp_labels = train_test_split(
        list(items), list(labels), test_size=(1 - train_ratio), stratify=list(labels), random_state=seed
    )
    # The notebooks compute the val/test share of `temp` exactly like this (BGL writes it as the literal 0.5).
    val_relative = val_ratio / (val_ratio + test_ratio)
    val, test, _, _ = train_test_split(
        temp, temp_labels, test_size=(1 - val_relative), stratify=temp_labels, random_state=seed
    )
    return train, val, test


def _legacy_split(sessions: List["Session"], train_ratio: float, val_ratio: float, seed: int):
    random.seed(seed)
    normal = [s for s in sessions if s.label == 0]
    anomaly = [s for s in sessions if s.label == 1]
    random.shuffle(normal)
    random.shuffle(anomaly)

    def split_list(lst: List):
        n = len(lst)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        return lst[:train_end], lst[train_end:val_end], lst[val_end:]

    parts = [a + b for a, b in zip(split_list(normal), split_list(anomaly))]
    for part in parts:
        random.shuffle(part)
    return parts


def chrono_split(sessions: List["Session"], train_ratio: float, val_ratio: float):
    """Chronological split; `sessions` must already be in time order."""
    n = len(sessions)
    n_train, n_val = int(n * train_ratio), int(n * val_ratio)
    return sessions[:n_train], sessions[n_train:n_train + n_val], sessions[n_train + n_val:]


def _assign_splits(
    sessions: List["Session"],
    protocol: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, List["Session"]]:
    if protocol == "screener":
        parts = screener_split(sessions, [s.label for s in sessions], train_ratio, val_ratio, test_ratio, seed)
    elif protocol == "legacy":
        parts = _legacy_split(sessions, train_ratio, val_ratio, seed)
    elif protocol == "chrono":
        if sessions and sessions[0].metadata.get("dataset") == "HDFS":
            sessions = sorted(sessions, key=lambda s: s.metadata["first_ts"])  # stable: ties keep log order
        parts = chrono_split(sessions, train_ratio, val_ratio)
    else:
        raise ValueError(f"Unknown split_protocol {protocol!r}; expected one of {SPLIT_PROTOCOLS}")
    out = {}
    for name, part in zip(("train", "val", "test"), parts):
        for s in part:
            s.split = name
            s.metadata["split_protocol"] = protocol
        out[name] = list(part)
    return out


@dataclass
class Session:
    """Unified session object for log anomaly detection."""
    session_id: str
    split: Literal["train", "val", "test"]
    label: int  # 0=normal, 1=anomaly (only for analysis, not given to LLM)
    lines: List[str]  # Original log lines
    metadata: Dict = field(default_factory=dict)  # For dataset-specific info
    
    def __len__(self) -> int:
        return len(self.lines)
    
    def __repr__(self) -> str:
        return f"Session(id={self.session_id}, split={self.split}, label={self.label}, lines={len(self.lines)})"


class BGLDataLoader:
    """
    BGL Dataset Loader using sliding window approach.
    
    BGL log format: each line starts with label indicator:
    - Lines starting with "-" are normal
    - Lines starting with other characters are anomalous
    """
    
    def __init__(
        self,
        log_file: str,
        windows_size: int = 10,
        step_size: int = 10,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42,
        split_protocol: SplitProtocol = "screener",
        test_ratio: float = 0.15,
    ):
        self.log_file = Path(log_file)
        self.windows_size = windows_size
        self.step_size = step_size
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self.split_protocol = split_protocol
        
        self._sessions: Dict[str, List[Session]] = {
            "train": [], "val": [], "test": []
        }
        self._loaded = False
    
    def load(self) -> "BGLDataLoader":
        """Load and split the BGL dataset."""
        if self._loaded:
            return self
            
        print(f"Loading BGL logs from: {self.log_file}")
        
        # Read all logs
        with open(self.log_file, mode="r", encoding="utf8") as f:
            logs = [x.strip() for x in tqdm(f, desc="Reading BGL logs")]
        
        print(f"Loaded {len(logs)} log lines")
        
        # Create sessions using sliding window
        all_sessions = []
        for i in tqdm(
            range(0, len(logs) - self.windows_size, self.step_size),
            desc="Creating sessions"
        ):
            lines = []
            label = 0
            
            for j in range(i, i + self.windows_size):
                content = logs[j]
                # Check if anomalous (line not starting with "-")
                if content[0] != "-":
                    label = 1
                # Remove the label prefix for the actual content
                content = content[content.find(' ') + 1:]
                lines.append(content)
            
            session = Session(
                session_id=f"BGL_{i:08d}",
                split="train",  # Will be updated after split
                label=label,
                lines=lines,
                metadata={"start_idx": i, "dataset": "BGL"}
            )
            all_sessions.append(session)
        
        self._sessions = _assign_splits(
            all_sessions, self.split_protocol, self.train_ratio, self.val_ratio, self.test_ratio, self.seed
        )
        self._loaded = True
        
        return self
    
    def get_sessions(self, split: Optional[str] = None) -> List[Session]:
        """Get sessions for a specific split or all sessions."""
        if not self._loaded:
            self.load()
        
        if split is None:
            return (
                self._sessions["train"] + 
                self._sessions["val"] + 
                self._sessions["test"]
            )
        return self._sessions[split]
    
    def get_train(self) -> List[Session]:
        return self.get_sessions("train")
    
    def get_val(self) -> List[Session]:
        return self.get_sessions("val")
    
    def get_test(self) -> List[Session]:
        return self.get_sessions("test")
    
    def stats(self) -> Dict:
        """Return dataset statistics."""
        if not self._loaded:
            self.load()
        
        stats = {}
        for split_name, sessions in self._sessions.items():
            normal = sum(1 for s in sessions if s.label == 0)
            anomaly = sum(1 for s in sessions if s.label == 1)
            avg_lines = sum(len(s) for s in sessions) / len(sessions) if sessions else 0
            
            stats[split_name] = {
                "total": len(sessions),
                "normal": normal,
                "anomaly": anomaly,
                "anomaly_ratio": anomaly / len(sessions) if sessions else 0,
                "avg_lines": avg_lines
            }
        
        return stats
    
    def print_stats(self) -> None:
        """Pretty print dataset statistics."""
        stats = self.stats()
        print("\n" + "="*60)
        print("BGL Dataset Statistics")
        print("="*60)
        
        for split_name, s in stats.items():
            print(f"\n{split_name.upper()}:")
            print(f"  Total sessions: {s['total']:,}")
            print(f"  Normal: {s['normal']:,} | Anomaly: {s['anomaly']:,}")
            print(f"  Anomaly ratio: {s['anomaly_ratio']:.2%}")
            print(f"  Avg lines/session: {s['avg_lines']:.1f}")


class HDFSDataLoader:
    """
    HDFS Dataset Loader using block_id based sessions.
    
    HDFS uses block_id to group log lines into sessions.
    Labels are provided in a separate CSV file.
    """
    
    def __init__(
        self,
        log_file: str,
        label_file: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42,
        split_protocol: SplitProtocol = "screener",
        test_ratio: float = 0.15,
    ):
        self.log_file = Path(log_file)
        self.label_file = Path(label_file)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self.split_protocol = split_protocol
        
        self._sessions: Dict[str, List[Session]] = {
            "train": [], "val": [], "test": []
        }
        self._loaded = False
    
    def load(self) -> "HDFSDataLoader":
        """Load and split the HDFS dataset."""
        if self._loaded:
            return self
        
        import pandas as pd
        
        print(f"Loading HDFS logs from: {self.log_file}")
        print(f"Loading labels from: {self.label_file}")
        
        # Load labels
        labels_df = pd.read_csv(self.label_file)
        block_labels = dict(zip(labels_df["BlockId"], labels_df["Label"]))
        
        first_ts: Dict[str, float] = {}
        if self.split_protocol in ("screener", "chrono"):
            block_logs = self._group_lines_screener(first_ts)
        else:
            block_logs = self._group_lines_legacy()
        
        print(f"Found {len(block_logs)} unique blocks")
        
        # Create sessions
        all_sessions = []
        for block_id, lines in block_logs.items():
            label = block_labels.get(block_id, 0)
            # Convert label: "Normal" -> 0, "Anomaly" -> 1
            if isinstance(label, str):
                label = 1 if label.lower() == "anomaly" else 0
            
            session = Session(
                session_id=f"HDFS_{block_id}",
                split="train",
                label=label,
                lines=lines,
                metadata={"block_id": block_id, "dataset": "HDFS",
                          **({"first_ts": first_ts[block_id]} if self.split_protocol == "chrono" else {})}
            )
            all_sessions.append(session)
        
        self._sessions = _assign_splits(
            all_sessions, self.split_protocol, self.train_ratio, self.val_ratio, self.test_ratio, self.seed
        )
        self._loaded = True
        
        return self

    def _group_lines_screener(self, first_ts: Optional[Dict[str, float]] = None) -> Dict[str, List[str]]:
        """Group lines exactly as the Screener notebook: parseable timestamp, one block id, sorted by time."""
        block_events: Dict[str, List[Tuple[float, str]]] = {}
        block_pattern = re.compile(r"(blk_-?\d+)")
        with open(self.log_file, mode="r", encoding="utf8") as f:
            for line in tqdm(f, desc="Reading HDFS logs"):
                line = line.strip()
                tokens = line.split()
                if len(tokens) < 2:
                    continue
                try:
                    timestamp = datetime.strptime(" ".join(tokens[:2]), "%y%m%d %H%M%S").timestamp()
                except ValueError:
                    continue
                blk_ids = set(block_pattern.findall(line))
                if len(blk_ids) != 1:
                    continue
                block_events.setdefault(blk_ids.pop(), []).append((timestamp, line))
        out = {}
        for block_id, events in block_events.items():
            events.sort(key=lambda x: x[0])
            out[block_id] = [line for _, line in events]
            if first_ts is not None:
                first_ts[block_id] = events[0][0]
        return out

    def _group_lines_legacy(self) -> Dict[str, List[str]]:
        block_logs: Dict[str, List[str]] = {}
        block_pattern = re.compile(r"(blk_-?\d+)")
        with open(self.log_file, mode="r", encoding="utf8") as f:
            for line in tqdm(f, desc="Reading HDFS logs"):
                line = line.strip()
                match = block_pattern.search(line)
                if match:
                    block_logs.setdefault(match.group(1), []).append(line)
        return block_logs
    
    def get_sessions(self, split: Optional[str] = None) -> List[Session]:
        if not self._loaded:
            self.load()
        
        if split is None:
            return (
                self._sessions["train"] + 
                self._sessions["val"] + 
                self._sessions["test"]
            )
        return self._sessions[split]
    
    def get_train(self) -> List[Session]:
        return self.get_sessions("train")
    
    def get_val(self) -> List[Session]:
        return self.get_sessions("val")
    
    def get_test(self) -> List[Session]:
        return self.get_sessions("test")
    
    def stats(self) -> Dict:
        if not self._loaded:
            self.load()
        
        stats = {}
        for split_name, sessions in self._sessions.items():
            normal = sum(1 for s in sessions if s.label == 0)
            anomaly = sum(1 for s in sessions if s.label == 1)
            avg_lines = sum(len(s) for s in sessions) / len(sessions) if sessions else 0
            
            stats[split_name] = {
                "total": len(sessions),
                "normal": normal,
                "anomaly": anomaly,
                "anomaly_ratio": anomaly / len(sessions) if sessions else 0,
                "avg_lines": avg_lines
            }
        
        return stats
    
    def print_stats(self) -> None:
        stats = self.stats()
        print("\n" + "="*60)
        print("HDFS Dataset Statistics")
        print("="*60)
        
        for split_name, s in stats.items():
            print(f"\n{split_name.upper()}:")
            print(f"  Total sessions: {s['total']:,}")
            print(f"  Normal: {s['normal']:,} | Anomaly: {s['anomaly']:,}")
            print(f"  Anomaly ratio: {s['anomaly_ratio']:.2%}")
            print(f"  Avg lines/session: {s['avg_lines']:.1f}")


def get_data_loader(dataset: str, **kwargs):
    """Factory function to get the appropriate data loader."""
    if dataset.upper() == "BGL":
        return BGLDataLoader(**kwargs)
    elif dataset.upper() == "HDFS":
        return HDFSDataLoader(**kwargs)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


# Quick test
if __name__ == "__main__":
    # Test BGL loader
    loader = BGLDataLoader(
        log_file="./logs/BGL.log",
        windows_size=10,
        step_size=10
    )
    loader.load()
    loader.print_stats()
    
    # Sample sessions
    print("\nSample sessions:")
    for session in loader.get_test()[:3]:
        print(f"\n{session}")
        print(f"  First line: {session.lines[0][:80]}...")

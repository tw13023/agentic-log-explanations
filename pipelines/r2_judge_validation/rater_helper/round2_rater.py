"""
Round-2 claim-evidence evaluation: rater-side helper shipped inside each notebook bundle (standard library only).

Storage (all in the bundle's results/ folder, append-only JSON Lines, fsync after every write; file names carry the
rater and release, e.g. labels_rater_A_stage1.jsonl, so returned files are identifiable by name alone):
  exposures_rater_<R>_<release>.jsonl  one record per display of an item (display_id, item, packet hash, time)
  labels_rater_<R>_<release>.jsonl     one record per saved answer; a changed answer is a new revision
Every record carries `rec_sha256` over its content. On open, a torn last line (interrupted write) is removed and
reported; a corrupt line elsewhere stops with an error instead of silently losing data.

A saved answer must carry the DisplayToken returned by show(): it names the item actually displayed and its packet
hash, so changing a notebook variable or index cannot send an answer to another item. Timestamps are timezone-aware.
"""

import hashlib
import html
import json
import os
from datetime import datetime
from pathlib import Path

LABELS = ("supported", "unsupported", "unable_to_assess")
SCHEMA = "round2-rater-v1"


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class Log:
    """Append-only JSONL with per-record checksums, fsync and torn-tail recovery."""

    def __init__(self, path):
        self.path = Path(path)
        self.records = []
        self.recovered_tail = False
        if self.path.exists():
            raw = self.path.read_bytes()
            lines = raw.split(b"\n")
            good_end = 0
            for i, line in enumerate(lines):
                if not line.strip():
                    if i < len(lines) - 1:
                        good_end += len(line) + 1
                    continue
                try:
                    rec = json.loads(line.decode("utf-8"))
                    body = {k: v for k, v in rec.items() if k != "rec_sha256"}
                    ok = rec.get("rec_sha256") == _sha(body)
                except (ValueError, UnicodeDecodeError):
                    ok = False
                last = i == len(lines) - 1 or (i == len(lines) - 2 and not lines[-1].strip())
                if not ok:
                    if last:
                        self.recovered_tail = True
                        break
                    raise RuntimeError(f"[FAIL] corrupt record at line {i + 1} of {self.path.name}; "
                                       "do not edit results files by hand - contact the study author")
                self.records.append(rec)
                good_end += len(line) + 1
            if self.recovered_tail or len(raw) > good_end:
                with open(self.path, "r+b") as f:  # drop the never-acknowledged torn tail
                    f.truncate(min(good_end, len(raw)))
                    f.flush()
                    os.fsync(f.fileno())

    def append(self, body):
        rec = dict(body)
        rec["rec_sha256"] = _sha(body)
        line = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
        with open(self.path, "ab") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self.records.append(rec)
        return rec


def result_files(rater, release):
    """Names of a bundle's two result files (shared with the author-side import)."""
    return f"labels_rater_{rater}_{release}.jsonl", f"exposures_rater_{rater}_{release}.jsonl"


def display_id(meta, n):
    """Display ID of the n-th display in a bundle. Stage 1 keeps its delivered format (A-S1-D00001); later stages
    include the bundle ID so that partial releases (stage2_r1, r2, ...) never reuse an ID (plan 24.2 C3)."""
    if meta["stage"] == 1:
        return f"{meta['rater']}-S1-D{n:05d}"
    return f"{meta['rater']}-S{meta['stage']}-{meta['bundle_id']}-D{n:05d}"


class DisplayToken(dict):
    """Returned by show(); pass it to save()."""


class Rater:
    def __init__(self, bundle_dir=None, expected_rater=None):
        root = Path(bundle_dir) if bundle_dir else Path.cwd()
        if not (root / "bundle.json").exists() and (root.parent / "bundle.json").exists():
            root = root.parent  # notebook opened from notebooks/
        self.root = root
        self.meta = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
        if expected_rater is not None and str(expected_rater).strip() != self.meta["rater"]:
            raise RuntimeError(f"[FAIL] this folder belongs to rater {self.meta['rater']}, not {expected_rater}; "
                               "open the folder that was sent to you and check RATER_ID")
        items_raw = (root / "data" / "items.jsonl").read_bytes()
        if hashlib.sha256(items_raw).hexdigest() != self.meta["items_sha256"]:
            raise RuntimeError("[FAIL] data/items.jsonl does not match bundle.json; do not edit the data files")
        self.items = [json.loads(x) for x in items_raw.decode("utf-8").splitlines() if x.strip()]
        self.by_id = {it["item_id"]: it for it in self.items}
        for it in self.items:
            if hashlib.sha256(it["evidence"].encode("utf-8")).hexdigest() != it["packet_sha256"]:
                raise RuntimeError(f"[FAIL] evidence of {it['item_id']} does not match its packet hash")
        res = root / "results"
        res.mkdir(exist_ok=True)
        lab_name, exp_name = result_files(self.meta["rater"], self.meta["release"])
        self.exposures = Log(res / exp_name)
        self.labels = Log(res / lab_name)
        for log in (self.exposures, self.labels):
            if log.recovered_tail:
                print(f"[WARN] an interrupted write at the end of {log.path.name} was removed; "
                      "re-save the last answer if it is missing")
        done = len(self.latest())
        tag = "[RESUME]" if (done or self.exposures.records) else "[OK]"
        print(f"{tag} rater {self.meta['rater']}, stage {self.meta['stage']}: {done}/{len(self.items)} items "
              f"answered" + self._next_text())

    # ------------------------------------------------------------------
    def latest(self):
        out = {}
        for r in self.labels.records:
            out[r["item_id"]] = r
        return out

    def next_id(self):
        done = self.latest()
        now_t = datetime.now().astimezone()
        for it in self.items:
            nb = it.get("not_before")
            if it["item_id"] not in done and not (nb and now_t < datetime.fromisoformat(nb)):
                return it["item_id"]
        return None

    def _next_text(self):
        nxt = self.next_id()
        if nxt:
            return f"; next unfinished: {nxt}"
        if len(self.latest()) < len(self.items):
            return f"; [WAIT] the remaining items are not open yet ({self.meta.get('min_gap_hours', 12)}-hour rule)"
        return "; [OK] ALL DONE"

    def progress(self):
        done = self.latest()
        print(f"{len(done)}/{len(self.items)} answered; {len(self.items) - len(done)} remaining" + self._next_text())
        return len(done), len(self.items)

    def show(self, item_id=None):
        """Display one item (default: next unfinished) in full and return its DisplayToken."""
        if item_id is None:
            item_id = self.next_id()
            if item_id is None:
                print("[OK] nothing to show" + self._next_text() + ". Use show('<item_id>') to revisit one.")
                return None
        it = self.by_id.get(item_id)
        if it is None:
            raise KeyError(f"unknown item ID {item_id}")
        nb = it.get("not_before")
        if nb and datetime.now().astimezone() < datetime.fromisoformat(nb):
            print(f"[WAIT] item {item_id} opens at {nb} ({self.meta.get('min_gap_hours', 12)} hours after your last Stage-1 review of it)")
            return None
        n = len(self.exposures.records) + 1
        tok = DisplayToken(item_id=item_id, packet_sha256=it["packet_sha256"], rater=self.meta["rater"],
                           stage=self.meta["stage"], bundle_id=self.meta["bundle_id"],
                           display_id=display_id(self.meta, n), displayed_at=_now())
        self.exposures.append({"schema": SCHEMA, "type": "display", **tok})
        pos = self.items.index(it) + 1
        status = "[ANSWERED before - you may revise]" if item_id in self.latest() else "[OPEN]"
        header = f"Item {item_id}  ({pos}/{len(self.items)})  {status}"
        try:
            from IPython.display import HTML, display
            display(HTML(
                f"<h3>{html.escape(header)}</h3><h4>CLAIM</h4>"
                f"<div style='white-space:pre-wrap;border:1px solid #888;padding:6px'>{html.escape(it['claim'])}</div>"
                f"<h4>EVIDENCE (complete; scroll if long)</h4>"
                f"<pre style='white-space:pre-wrap;border:1px solid #888;padding:6px'>{html.escape(it['evidence'])}"
                f"</pre>"))
        except ImportError:
            print(header, "\n\nCLAIM\n", it["claim"], "\n\nEVIDENCE (complete)\n", it["evidence"], sep="")
        return tok

    def save(self, token, label, rationale, evidence_notes):
        """Save the answer for the item shown by `token`. Every save is kept; the latest one counts."""
        if not isinstance(token, dict) or "display_id" not in token:
            raise ValueError("pass the token returned by show(), e.g. item = r.show(); r.save(item, ...)")
        for k in ("rater", "stage", "bundle_id"):
            if token.get(k) != self.meta[k]:
                raise ValueError(f"this token belongs to another bundle ({k} differs); answer not saved")
        it = self.by_id.get(token["item_id"])
        if it is None or it["packet_sha256"] != token["packet_sha256"]:
            raise ValueError("the displayed evidence does not match this bundle's item; answer not saved")
        shown = [e for e in self.exposures.records if e.get("display_id") == token["display_id"]]
        if not shown:
            raise ValueError("unknown display; run show() again; answer not saved")
        if any(shown[0].get(k) != token.get(k) for k in ("item_id", "packet_sha256", "displayed_at")):
            raise ValueError("this token does not match its recorded display; run show() again; answer not saved")
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        if not str(rationale).strip() or not str(evidence_notes).strip():
            raise ValueError("rationale and supporting/missing evidence are required")
        prev = [r for r in self.labels.records if r["item_id"] == token["item_id"]]
        rec = self.labels.append({"schema": SCHEMA, "type": "label", "item_id": token["item_id"],
                                  "packet_sha256": token["packet_sha256"], "rater": self.meta["rater"],
                                  "stage": self.meta["stage"], "bundle_id": self.meta["bundle_id"],
                                  "display_id": token["display_id"], "displayed_at": token["displayed_at"],
                                  "saved_at": _now(), "label": label, "rationale": str(rationale).strip(),
                                  "evidence_notes": str(evidence_notes).strip(), "revision": len(prev) + 1})
        print(f"[OK] saved {rec['item_id']} = {label} (revision {rec['revision']})")
        self.progress()
        return rec

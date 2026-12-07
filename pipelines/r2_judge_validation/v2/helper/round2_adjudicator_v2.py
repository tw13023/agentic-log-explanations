"""
Version-2 adjudication helper shipped inside a version-2 adjudication notebook bundle (standard library only;
reuses the append-only checksummed log of round2_rater.py). Forked from the version-1 helper so that version-1
bundles stay byte-reproducible; changes: release-specific result file name, study/release stamped on every record.

The bundle holds one release of ONE frozen disagreement set of one stage. For each item (opaque ID):
  1. BLIND: show() displays only the claim and the exact stage-specific evidence; save_blind() records the
     adjudicator's own label, rationale and evidence notes. The raters' answers are not shown.
  2. FINAL: reveal() is possible only after a blind answer exists; it shows the two raters' locked answers of THIS
     study next to the blind answer. decide() records the final decision with a rationale. After reveal, the blind
     answer of that item can no longer be changed.
No judge decision, condition name, claim ID or earlier-study answer is in the bundle.

Storage: results/adjudication_<ADJ>_<set_id>_<release>.jsonl (one file per release), one record per display, blind
save, reveal and final decision; changed answers are new revisions (the latest counts). Every record carries
rec_sha256; timestamps are timezone-aware.
"""

import base64
import hashlib
import html
import json
from pathlib import Path

from round2_rater import LABELS, Log, _now  # noqa: F401  (_now is looked up at call time via this module)
import round2_rater as _rr

SCHEMA = "round2-adjudication-v2c"
BOX = "white-space:pre-wrap;border:1px solid #888;padding:6px"


def result_file(adjudicator, set_id, release):
    return f"adjudication_{adjudicator}_{set_id}_{release}.jsonl"


def _t():
    return _rr._now()


def _html(fragment, text_fallback):
    try:
        from IPython.display import HTML, display
        display(HTML(fragment))
    except ImportError:
        print(text_fallback)


class Adjudicator:
    def __init__(self, bundle_dir=None, expected_adjudicator=None):
        root = Path(bundle_dir) if bundle_dir else Path.cwd()
        if not (root / "bundle.json").exists() and (root.parent / "bundle.json").exists():
            root = root.parent  # notebook opened from notebooks/
        self.root = root
        self.meta = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
        if expected_adjudicator is not None and str(expected_adjudicator).strip() != self.meta["adjudicator"]:
            raise RuntimeError(f"[FAIL] this folder belongs to adjudicator {self.meta['adjudicator']}, not "
                               f"{expected_adjudicator}; check ADJUDICATOR_ID")
        raw = (root / "data" / "items.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.meta["items_sha256"]:
            raise RuntimeError("[FAIL] data/items.jsonl does not match bundle.json; do not edit the data files")
        enc = (root / "data" / "rater_answers.b64").read_bytes()
        if hashlib.sha256(enc).hexdigest() != self.meta["rater_answers_sha256"]:
            raise RuntimeError("[FAIL] data/rater_answers.b64 does not match bundle.json; do not edit the data files")
        self._answers = json.loads(base64.b64decode(enc).decode("utf-8"))  # shown only through reveal()
        self.items = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
        self.by_id = {it["item_id"]: it for it in self.items}
        if set(self._answers) != set(self.by_id):
            raise RuntimeError("[FAIL] rater answers and items of this folder do not correspond")
        for it in self.items:
            if hashlib.sha256(it["evidence"].encode("utf-8")).hexdigest() != it["packet_sha256"]:
                raise RuntimeError(f"[FAIL] evidence of {it['item_id']} does not match its packet hash")
        (root / "results").mkdir(exist_ok=True)
        self.log = Log(root / "results" / result_file(self.meta["adjudicator"], self.meta["set_id"],
                                                      self.meta["release"]))
        if self.log.recovered_tail:
            print(f"[WARN] an interrupted write at the end of {self.log.path.name} was removed; "
                  "re-save the last answer if it is missing")
        done = len(self._latest("final"))
        tag = "[RESUME]" if self.log.records else "[OK]"
        print(f"{tag} adjudicator {self.meta['adjudicator']}, set {self.meta['set_id']} (stage {self.meta['stage']},"
              f" {self.meta['release']}): {done}/{len(self.items)} final decisions" + self._next_text())

    # ------------------------------------------------------------------
    def _stamp(self):
        return {"schema": SCHEMA, "study_version": self.meta["study_version"], "set_id": self.meta["set_id"],
                "release": self.meta["release"]}

    def _latest(self, kind):
        out = {}
        for r in self.log.records:
            if r["type"] == kind:
                out[r["item_id"]] = r
        return out

    def _revealed(self, item_id):
        return any(r["type"] == "reveal" and r["item_id"] == item_id for r in self.log.records)

    def next_id(self):
        done = self._latest("final")
        return next((it["item_id"] for it in self.items if it["item_id"] not in done), None)

    def _next_text(self):
        nxt = self.next_id()
        return f"; next unfinished: {nxt}" if nxt else "; [OK] ALL DONE"

    def progress(self):
        b, f = self._latest("blind"), self._latest("final")
        print(f"blind answers {len(b)}/{len(self.items)}; final decisions {len(f)}/{len(self.items)}" +
              self._next_text())
        return len(f), len(self.items)

    def overview(self):
        """Your own progress per item. Rater answers appear only for items you have already revealed."""
        b, f = self._latest("blind"), self._latest("final")
        rows = [("item", "your blind answer", "raters (after reveal)", "your final decision")]
        ra, rb = self.meta["raters"]
        for it in self.items:
            iid = it["item_id"]
            rv = (f"{self._answers[iid][ra]['label']} / {self._answers[iid][rb]['label']}"
                  if self._revealed(iid) else "-")
            rows.append((iid, b[iid]["label"] if iid in b else "-", rv, f[iid]["label"] if iid in f else "-"))
        w = [max(len(r[i]) for r in rows) for i in range(4)]
        for r in rows:
            print("  ".join(c.ljust(w[i]) for i, c in enumerate(r)))

    # ------------------------------------------------------------------
    def _token(self, it):
        return {"item_id": it["item_id"], "set_id": self.meta["set_id"], "release": self.meta["release"],
                "packet_sha256": it["packet_sha256"]}

    def _check_token(self, token):
        if not isinstance(token, dict) or token.get("set_id") != self.meta["set_id"] or \
                token.get("release") != self.meta["release"]:
            raise ValueError("pass the token returned by show() for this folder, e.g. item = a.show()")
        it = self.by_id.get(token.get("item_id"))
        if it is None or it["packet_sha256"] != token.get("packet_sha256"):
            raise ValueError("the token does not match an item of this folder; nothing saved")
        return it

    def show(self, item_id=None):
        """Step 1: display the claim and the evidence only (default: next unfinished item)."""
        if item_id is None:
            item_id = self.next_id()
            if item_id is None:
                print("[OK] all items have a final decision. Use show('<item ID>') to revisit one.")
                return None
        it = self.by_id.get(item_id)
        if it is None:
            raise KeyError(f"unknown item ID {item_id}")
        self.log.append({**self._stamp(), "type": "display", "item_id": item_id,
                         "packet_sha256": it["packet_sha256"], "at": _t()})
        pos = self.items.index(it) + 1
        b = self._latest("blind").get(item_id)
        if self._revealed(item_id):
            status = "[REVEALED - run a.reveal(item) to see the raters again, then a.decide(...)]"
        elif b:
            status = f"[BLIND ANSWER SAVED: {b['label']} - next: a.reveal(item)]"
        else:
            status = "[STEP 1: judge on your own, then a.save_blind(...)]"
        header = f"Item {item_id}  ({pos}/{len(self.items)})  {status}"
        _html(f"<h3>{html.escape(header)}</h3><h4>CLAIM</h4><div style='{BOX}'>{html.escape(it['claim'])}</div>"
              f"<h4>EVIDENCE (complete; exactly what both raters saw)</h4>"
              f"<pre style='{BOX}'>{html.escape(it['evidence'])}</pre>",
              f"{header}\n\nCLAIM\n{it['claim']}\n\nEVIDENCE\n{it['evidence']}")
        return self._token(it)

    def save_blind(self, token, label, rationale, evidence_notes):
        """Step 1: save your own answer before seeing the raters' answers."""
        it = self._check_token(token)
        if self._revealed(it["item_id"]):
            raise ValueError("the raters' answers of this item were already shown; the blind answer can no longer "
                             "be changed. Use a.decide(...) for the final decision")
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        if not str(rationale).strip() or not str(evidence_notes).strip():
            raise ValueError("rationale and supporting/missing evidence are required; nothing saved")
        prev = [r for r in self.log.records if r["type"] == "blind" and r["item_id"] == it["item_id"]]
        rec = self.log.append({**self._stamp(), "type": "blind", "stage": self.meta["stage"],
                               "adjudicator": self.meta["adjudicator"], "item_id": it["item_id"],
                               "packet_sha256": it["packet_sha256"], "label": label,
                               "rationale": str(rationale).strip(), "evidence_notes": str(evidence_notes).strip(),
                               "saved_at": _t(), "revision": len(prev) + 1})
        print(f"[OK] blind answer saved: {rec['item_id']} = {label} (revision {rec['revision']}). "
              "Next: a.reveal(item)")
        return rec

    def reveal(self, token):
        """Step 2: show both raters' answers (only after your blind answer is saved)."""
        it = self._check_token(token)
        iid = it["item_id"]
        b = self._latest("blind").get(iid)
        if b is None:
            raise ValueError("save your own blind answer first: a.save_blind(item, label, rationale, evidence_notes)")
        if not self._revealed(iid):
            self.log.append({**self._stamp(), "type": "reveal", "item_id": iid,
                             "packet_sha256": it["packet_sha256"], "at": _t()})
        ra, rb = self.meta["raters"]
        ans = self._answers[iid]

        def block(title, a):
            return (f"<h4>{html.escape(title)}: {html.escape(a['label'])}</h4><div style='{BOX}'>"
                    f"<b>Rationale:</b> {html.escape(a['rationale'])}\n"
                    f"<b>Supporting / missing evidence:</b> {html.escape(a['evidence_notes'])}</div>")
        f = self._latest("final").get(iid)
        _html(f"<h3>{html.escape('Item ' + iid + ' - step 2')}</h3>"
              f"<h4>CLAIM</h4><div style='{BOX}'>{html.escape(it['claim'])}</div>"
              f"<h4>EVIDENCE</h4><pre style='{BOX}'>{html.escape(it['evidence'])}</pre>"
              + block("YOUR BLIND ANSWER", b) + block(f"RATER {ra}", ans[ra]) + block(f"RATER {rb}", ans[rb])
              + (f"<h4>YOUR EARLIER FINAL DECISION: {html.escape(f['label'])}</h4>"
                 f"<div style='{BOX}'>{html.escape(f['note'])}</div>" if f else ""),
              f"Item {iid}\nYOUR BLIND ANSWER: {b['label']}\nRATER {ra}: {ans[ra]['label']}  {ans[ra]['rationale']}"
              f"\nRATER {rb}: {ans[rb]['label']}  {ans[rb]['rationale']}")
        return token

    def decide(self, token, label, note):
        """Step 2: save the final decision for the revealed item (rationale required; latest revision counts)."""
        it = self._check_token(token)
        if not self._revealed(it["item_id"]):
            raise ValueError("run a.reveal(item) first (after saving your blind answer)")
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        if not str(note).strip():
            raise ValueError("a rationale is required; nothing saved")
        prev = [r for r in self.log.records if r["type"] == "final" and r["item_id"] == it["item_id"]]
        rec = self.log.append({**self._stamp(), "type": "final", "stage": self.meta["stage"],
                               "adjudicator": self.meta["adjudicator"], "item_id": it["item_id"],
                               "packet_sha256": it["packet_sha256"], "label": label,
                               "note": str(note).strip(), "decided_at": _t(), "revision": len(prev) + 1})
        print(f"[OK] final decision saved: {rec['item_id']} = {label} (revision {rec['revision']})")
        self.progress()
        return rec

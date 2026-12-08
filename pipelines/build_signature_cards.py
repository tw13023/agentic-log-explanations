"""Signature cards for a split protocol (R3.1/R3.2; inventory Section 3 procedure). No LLM.

1. Execute notebooks/05_signature_audit.ipynb with nbclient (kernel "llm", working directory notebooks/), after
   three patches: split_protocol='<protocol>' in the HDFSDataLoader(...) and BGLDataLoader(...) calls, and
   patterns_dir set to the output directory.
2. Rename each HDFS card name with get_normalizer("HDFS").normalize_signature(name) (the documented 2026-02-12
   rename). BGL names are left unchanged.
The executed notebook is saved next to the cards for provenance.

The pipeline uses these card fields (pipelines/explain_all.py, signature cards): key, name, description, keywords,
frequency, merge_key or fingerprint. --check compares exactly these fields with an existing card file.

Usage:
  python pipelines/build_signature_cards.py --protocol legacy   --out <tmp dir> --check patterns
  python pipelines/build_signature_cards.py --protocol screener --out <tmp dir> --check patterns/screener_split
  python pipelines/build_signature_cards.py --protocol chrono                      # writes patterns/chrono_split/
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NB = ROOT / "notebooks" / "05_signature_audit.ipynb"
USED = ("name", "description", "keywords", "frequency", "merge_key", "fingerprint")


def patched_notebook(protocol, out_dir):
    import nbformat
    nb = nbformat.read(NB, as_version=4)
    n_h = n_b = n_p = 0
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        s = c.source
        if "HDFSDataLoader(" in s:
            s = s.replace("label_file='../logs/anomaly_label_HDFS.csv'\n)",
                          f"label_file='../logs/anomaly_label_HDFS.csv',\n    split_protocol='{protocol}'\n)")
            n_h += s != c.source
        if "BGLDataLoader(log_file='../logs/BGL.log')" in s:
            s = s.replace("BGLDataLoader(log_file='../logs/BGL.log')",
                          f"BGLDataLoader(log_file='../logs/BGL.log', split_protocol='{protocol}')")
            n_b += 1
        if 'patterns_dir = Path("..") / "patterns"' in s:
            s = s.replace('patterns_dir = Path("..") / "patterns"', f'patterns_dir = Path({str(out_dir)!r})')
            n_p += 1
        c.source = s
    if (n_h, n_b, n_p) != (1, 1, 1):
        raise SystemExit(f"[FAIL] notebook patch points changed (HDFS {n_h}, BGL {n_b}, patterns_dir {n_p})")
    return nb


def build(protocol, out_dir):
    import nbformat
    from nbclient import NotebookClient
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = patched_notebook(protocol, out_dir.resolve())
    NotebookClient(nb, kernel_name="llm", timeout=None, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbformat.write(nb, out_dir / f"05_signature_audit_{protocol}_split_executed.ipynb")
    from src.normalizer import get_normalizer
    norm = get_normalizer("HDFS")
    p = out_dir / "hdfs_patterns.json"
    cards = json.load(open(p, encoding="utf-8"))
    for c in cards.values():
        c["name"] = norm.normalize_signature(c["name"])
    json.dump(cards, open(p, "w", encoding="utf-8"), indent=2)
    for ds in ("bgl", "hdfs"):
        print(f"[OK] {ds}: {len(json.load(open(out_dir / f'{ds}_patterns.json', encoding='utf-8')))} cards -> "
              f"{(out_dir / f'{ds}_patterns.json').relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}")


def compare(out_dir, ref_dir):
    ok = True
    for ds in ("bgl", "hdfs"):
        new = json.load(open(out_dir / f"{ds}_patterns.json", encoding="utf-8"))
        ref = json.load(open(ref_dir / f"{ds}_patterns.json", encoding="utf-8"))
        diff = [k for k in set(new) | set(ref)
                if k not in new or k not in ref or any(new[k].get(f) != ref[k].get(f) for f in USED)]
        ok &= not diff
        print(f"[{'OK' if not diff else 'FAIL'}] {ds}: {len(new)} cards vs {len(ref)} in {ref_dir.relative_to(ROOT)}; "
              f"{len(diff)} differ on the used fields" + (f" {sorted(diff)[:5]}" if diff else ""))
    return ok


def main():
    ap = argparse.ArgumentParser(description="Signature cards for a split protocol")
    ap.add_argument("--protocol", choices=["legacy", "screener", "chrono"], required=True)
    ap.add_argument("--out", type=Path, help="output directory (default patterns/<protocol>_split)")
    ap.add_argument("--check", type=Path, help="compare the used fields with the card files in this directory")
    a = ap.parse_args()
    out = a.out or ROOT / "patterns" / f"{a.protocol}_split"
    out = out if out.is_absolute() else ROOT / out
    if a.protocol == "legacy" and not a.out:
        raise SystemExit("[FAIL] legacy cards are frozen in patterns/; use --out <tmp dir> --check patterns")
    if not a.out and (out / "bgl_patterns.json").exists():
        raise SystemExit(f"[FAIL] {out} already has cards; refusing to overwrite (use --out for a check build)")
    build(a.protocol, out)
    if a.check:
        sys.exit(0 if compare(out, a.check if a.check.is_absolute() else ROOT / a.check) else 1)


if __name__ == "__main__":
    main()

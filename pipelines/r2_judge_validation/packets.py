"""
Round-2 judge validation: evidence-packet policies (pure functions, no I/O, no model calls).

Policies (action plan Sections 7.4 and 8.1):
  J0      legacy judge evidence: raw cited lines joined without labels (rq2_fair_baselines.evidence_text).
  JS      exactly the J0 raw cited lines, grouped by source slot, with original line addresses and coverage
          boundaries. No summaries, no extra raw lines, no class labels.
  JC      legacy J0 format plus ONLY generation-era summary lines that a valid citation actually addresses
          (a retrieved slot's numbered last line). Never an E0 summary (E0's summary had no address).
  JA-gen  JS plus a separate derived-context section with the summaries that the generator saw for the sources
          referenced by the claim. E0's summary is marked as unnumbered derived context.

The JS / JA-gen renderings are draft formats (RENDER_VERSION); their final wording is an Architect decision.
"""

import hashlib
import json
import re

RENDER_VERSION = "js-draft-1"
SPAN_RE = re.compile(r"(E\w+)-L(\d+)(?:\s+to\s+(E\w+)-L(\d+))?")  # judge regex, plus the end slot
SUMMARY_PREFIX = "STRUCTURAL:"


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def request_hash(model, temperature, max_completion_tokens, system, user, policy):
    payload = {"model": model, "temperature": temperature, "max_completion_tokens": max_completion_tokens,
               "system": system, "user": user, "policy": policy, "render_version": RENDER_VERSION}
    return sha(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def parse_spans(claim):
    """Parse spans exactly as the legacy judge does (re.match on the stripped span), keeping the dropped ones."""
    parsed, unparsed = [], []
    for sp in claim.get("evidence_spans", []) or []:
        m = SPAN_RE.match(str(sp).strip())
        if not m:
            unparsed.append(str(sp))
            continue
        a = int(m.group(2))
        b = int(m.group(4)) if m.group(4) else a
        parsed.append({"span": str(sp), "slot": m.group(1), "a": a, "b": b, "end_slot": m.group(3) or m.group(1),
                       "trailing_text": str(sp).strip()[m.end():]})
    return parsed, unparsed


def legacy_evidence(claim, mapping, raw_lines, extra_last_line=None):
    """J0 (and JC when extra_last_line is given).

    Same logic as rq2_fair_baselines.evidence_text: None if any evidence_id or span slot is not in the mapping or if
    no line is collected. extra_last_line = {slot: summary line} appends a genuinely displayed, numbered summary line
    as line N+1 of that retrieved slot (JC only).
    """
    for eid in claim.get("evidence_ids", []):
        if eid not in mapping:
            return None
    if not claim.get("evidence_spans"):
        return None
    parsed, _ = parse_spans(claim)
    out = []
    for p in parsed:
        if p["slot"] not in mapping:
            return None
        lines = list(raw_lines.get(p["slot"], []))
        if extra_last_line and p["slot"] in extra_last_line:
            lines.append(extra_last_line[p["slot"]])
        out.extend(lines[i - 1] for i in range(p["a"], p["b"] + 1) if 1 <= i <= len(lines))
    return "\n".join(out) if out else None


def source_aware_evidence(claim, mapping, raw_lines):
    """JS: the J0 raw lines, grouped per parsed span, with slot, line addresses and coverage. None when J0 is None."""
    if legacy_evidence(claim, mapping, raw_lines) is None:
        return None
    parsed, _ = parse_spans(claim)
    blocks, covered = [], {}
    for p in parsed:
        slot, lines = p["slot"], raw_lines.get(p["slot"], [])
        n = len(lines)
        shown = [i for i in range(p["a"], p["b"] + 1) if 1 <= i <= n]
        missing = [i for i in range(p["a"], p["b"] + 1) if not 1 <= i <= n]
        covered.setdefault(slot, set()).update(shown)
        head = f"[{slot}] cited {p['span'].strip()} | source has {n} log lines"
        if missing:
            head += f" | cited addresses not in the source: {slot}-L{missing[0]}" + (
                f" to {slot}-L{missing[-1]}" if len(missing) > 1 else "")
        body = [f"{slot}-L{i}: {lines[i - 1]}" for i in shown]
        blocks.append("\n".join([head] + body))
    cov = []
    for slot, s in covered.items():
        n = len(raw_lines.get(slot, []))
        cov.append(f"{slot}: {len(s)} of {n} lines shown" + (" (complete source)" if len(s) == n else ""))
    return "\n\n".join(blocks) + "\n\nCOVERAGE: " + "; ".join(cov)


def derived_context(available):
    """available = [(slot, summary, address or None)] in slot order -> text block (JA-gen addition)."""
    if not available:
        return ""
    out = ["DERIVED CONTEXT (computed summaries that were shown to the explanation generator; not log lines):"]
    for slot, summary, address in available:
        where = f"displayed as {address}" if address else "unnumbered; appended after the E0 log lines"
        out.append(f"{slot} summary ({where}): {summary}")
    return "\n".join(out)


def raw_from_js(js_text):
    """Recover the raw cited lines from a JS rendering (integrity check: JS content == J0 content)."""
    out = []
    for line in js_text.split("\n"):
        m = re.match(r"^E\w+-L\d+: (.*)$", line)
        if m:
            out.append(m.group(1))
    return out


# ---------------------------------------------------------------------------
# v4 (action plan 7.4, 8.1, 18.4): complete cited evidence with typed records
# ---------------------------------------------------------------------------
JS_V4 = "JS-cited-v4"
JA_V4 = "JA-gen-v4"
CITED_LABEL = "DERIVED SUMMARY — CITED; computed from this source session; not a raw log line"
CONTEXT_LABEL = "DERIVED SUMMARY — UNCITED GENERATION CONTEXT"
ROLE_LEGEND = (
    "SOURCE ROLES: E0 is the query session that the explanation describes. E1-E4 are training sessions retrieved as "
    "anomaly-labeled references. E5, when present, is a training session retrieved as a non-alert-labeled "
    "reference. These are retrieval roles only: they do not show that an incident occurred in a session or that E5 "
    "is error-free.\n"
    "RECORD TYPES: lines written as \"Ek-Ln: ...\" are raw log lines. A line marked \"" + CITED_LABEL + "\" is a "
    "computed summary that the explanation cited at that address. A block marked \"" + CONTEXT_LABEL + "\" lists "
    "computed summaries that were available when the explanation was written but were not cited. Derived summaries "
    "are rule outputs (counts and tags), not raw log lines.")


def role(slot):
    if slot == "E0":
        return "query session"
    if slot in ("E1", "E2", "E3", "E4"):
        return "anomaly-labeled training reference"
    if slot == "E5":
        return "non-alert-labeled training reference"
    return "unknown slot"


def cited_records_v4(claim, mapping, raw_lines, display):
    """Typed records of the complete cited evidence (JS-cited-v4), or None where the legacy J0 is None.

    display[slot] = {"summary": str|None, "summary_address": "Ek-L(N+1)"|None, "summary_visible": bool} for the
    generation-era display; only a visible, numbered retrieved summary can be cited. E0's summary has no address.
    Record types: header, raw, derived_cited, flag, coverage.
    """
    if legacy_evidence(claim, mapping, raw_lines) is None:
        return None
    parsed, unparsed = parse_spans(claim)
    recs, covered, cited_summary = [], {}, set()
    for p in parsed:
        slot, lines = p["slot"], raw_lines.get(p["slot"], [])
        n = len(lines)
        d = display.get(slot) or {}
        addr = d.get("summary_address")
        summary_line = n + 1 if (d.get("summary") is not None and addr and d.get("summary_visible")) else None
        recs.append({"type": "header", "slot": slot,
                     "text": f"[{slot} | {role(slot)} | {n} raw log lines] cited {p['span'].strip()}"})
        if p["end_slot"] != slot:
            recs.append({"type": "flag", "slot": slot, "flag": "cross_slot_range",
                         "text": (f"CITATION DEFECT: malformed cross-source span '{p['span'].strip()}'. The historical "
                                  f"judge parser read it as {slot}-L{p['a']} to {slot}-L{p['b']}; the lines shown are "
                                  f"those selected lines. Lines intended in {p['end_slot']} are not recovered.")})
        if p["trailing_text"].strip():
            recs.append({"type": "flag", "slot": slot, "flag": "trailing_text",
                         "text": f"CITATION NOTE: text after the parsed span was ignored: '{p['trailing_text'].strip()}'"})
        bad = []
        for i in range(p["a"], p["b"] + 1):
            if 1 <= i <= n:
                recs.append({"type": "raw", "slot": slot, "line": i, "text": lines[i - 1]})
                covered.setdefault(slot, set()).add(i)
            elif i == summary_line:
                if slot not in cited_summary:  # a cited summary is shown once even if two spans cover it
                    recs.append({"type": "derived_cited", "slot": slot, "line": i, "text": d["summary"]})
                    cited_summary.add(slot)
            else:
                bad.append(i)
        if bad:
            why = ("E0's summary had no line address" if slot == "E0" and bad[0] == n + 1
                   else "no such line in the displayed source")
            rng = f"{slot}-L{bad[0]}" + (f" to {slot}-L{bad[-1]}" if len(bad) > 1 else "")
            recs.append({"type": "flag", "slot": slot, "flag": "invalid_address",
                         "text": f"CITATION DEFECT: cited address {rng} not resolved ({why})."})
    for sp in unparsed:
        recs.append({"type": "flag", "slot": None, "flag": "unparsable_span",
                     "text": f"CITATION DEFECT: unparsable span '{sp}' (not resolved)."})
    cov = []
    for slot, s in covered.items():
        n = len(raw_lines.get(slot, []))
        cov.append(f"{slot}: {len(s)} of {n} raw lines shown" + (" (complete source)" if len(s) == n else "")
                   + ("; cited derived summary shown" if slot in cited_summary else ""))
    for slot in sorted(cited_summary - set(covered)):
        cov.append(f"{slot}: 0 raw lines shown; cited derived summary shown")
    recs.append({"type": "coverage", "slot": None, "text": "COVERAGE: " + "; ".join(cov)})
    return recs


def context_records_v4(cited, referenced, display):
    """Uncited generation-available summaries of referenced sources, excluding summaries already cited."""
    already = {r["slot"] for r in cited if r["type"] == "derived_cited"}
    out = []
    for slot in referenced:
        d = display.get(slot) or {}
        if d.get("summary") is None or not d.get("summary_visible") or slot in already:
            continue
        where = (f"displayed as {d['summary_address']}" if d.get("summary_address")
                 else "unnumbered; appended after the E0 log lines")
        out.append({"type": "derived_context", "slot": slot, "line": None, "where": where, "text": d["summary"]})
    return out


def render_v4(cited, context=()):
    """Text of a v4 packet: legend, cited records, then an optional uncited-context block."""
    out = [ROLE_LEGEND, ""]
    for r in cited:
        if r["type"] == "header":
            if out[-1] != "":
                out.append("")
            out.append(r["text"])
        elif r["type"] == "raw":
            out.append(f"{r['slot']}-L{r['line']}: {r['text']}")
        elif r["type"] == "derived_cited":
            out.append(f"{r['slot']}-L{r['line']} [{CITED_LABEL}]: {r['text']}")
        elif r["type"] == "flag":
            out.append(r["text"])
        elif r["type"] == "coverage":
            out += ["", r["text"]]
    if context:
        out += ["", f"{CONTEXT_LABEL} (available when the explanation was written; not cited; not raw log lines):"]
        out += [f"{r['slot']} summary ({r['where']}): {r['text']}" for r in context]
    return "\n".join(out)


def raw_lines_from_records(recs):
    """Raw-only extraction from typed records (derived records excluded): must equal the J0 line list."""
    return [r["text"] for r in recs if r["type"] == "raw"]

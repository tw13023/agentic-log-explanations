"""
Version-2 rater-facing guide rendering (PROPOSED; plan 26.16, 30.1). Input: the author/Architect review draft
round2_annotation_guide_clarified_draft_20261120.md (hash-checked). Output: a rater-facing text without
administrative review-status notes, references to the earlier study, judge-policy names or package-decision notes.

Every change is an explicit, anchored operation that must match exactly once, and is returned in a change log for
Architect review. The approved criteria are protected: Section 1 (task and labels) and Section 3 (operational rules)
must be byte-identical to the draft, and every training excerpt block and teaching claim of Section 4 must appear
unchanged. Any mismatch stops the rendering instead of changing the semantics silently.
"""

import hashlib
import re

RENDER_VERSION = "r2-clarified-v2-rater-guide-render-2"
HEADER = ("# Claim-evidence annotation guide\n\n"
          "Read this guide before your first item and keep it open while you work. It explains the three labels, how "
          "to read the evidence, the operational rules and four worked examples.\n\n")
# Exact replacement text from action plan 32.3 (R3 and R5), copied programmatically; do not paraphrase.
SECTION4_INTRO = 'The evidence excerpts below contain authentic raw log lines and clearly marked derived summaries.\nTheir source addresses and evidence content are preserved. The positive and negative teaching claims were\nwritten for this guide; they are not evaluation items. Each pair uses the SAME excerpt. Teaching excerpts\nare shortened and separate from the evaluation items.\n'
SECTION5 = "## 5. Working procedure\n\nWork independently using the supplied claim and its exact evidence view. Do not consult the other rater,\nother people's answers, model outputs or suggested case outcomes. Do not ask an AI system to explain the\nclaim, assess its support or suggest a label. Translation tools may be used only to translate the supplied\ntext. Tell the study coordinator which tool you use, keep the original evidence and line addresses available,\nand make the judgment yourself. Do not add facts from external sources. Raise a genuine rule ambiguity with\nthe study coordinator without discussing labels with the other rater.\n\nRecord one of the three labels, a rationale and the supporting or missing evidence in the notebook. Every\nsaved revision is kept; use the notebook's save and resume functions. Do not edit evidence or results files.\n\nFor the two independent raters, Stage 2 items arrive in a separate folder only after all their Stage 1\nanswers have been returned, checked and locked. Each repeated item is released only after at least 24 elapsed\nhours since the later of your last recorded Stage 1 display or answer save for that claim. Do not reopen a\nreturned Stage 1 folder. If you\naccidentally revisit it, tell the study coordinator before continuing so the timing record can be checked.\n\nIf you are the adjudicator, follow the separate notebook's blind-first procedure. Save your own answer\nbefore viewing the two raters' answers. You may then use only the answers shown by that notebook when\nmaking your final decision. For a claim that you adjudicate in both stages, Stage 2 is released only after\nyour Stage 1 final decision and at least 24 hours since your latest recorded Stage 1 activity on that claim.\nDo not reopen completed Stage 1 adjudication material; report an accidental revisit to the coordinator.\nAn item that you did not adjudicate in Stage 1 does not require this repeat-item interval.\n"
FORBIDDEN = ("JS-cited", "JA-gen", "HS /", "HA-gen", "judge decision", "judge result", "LLM judge", "GPT", "Architect", "author", "draft", "pending",
             "approved", "previously exposed", "original answers", "formal-study", "Reasoner", "post-hoc",
             "older training", "12-hour", "action plan", "action-plan")


def _between(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def _once(text, old, new, log, cid, reason):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"[FAIL] guide rendering step {cid}: expected 1 match, found {n}; review the draft")
    log.append({"id": cid, "old": old, "new": new, "reason": reason})
    return text.replace(old, new)


def render(draft_text, expected_sha256=None):
    """Return (rendered_text, change_log). Stops on any unexpected structure."""
    if expected_sha256 and hashlib.sha256(draft_text.encode("utf-8")).hexdigest() != expected_sha256:
        raise SystemExit("[FAIL] the guide draft differs from the hash recorded in config_v2")
    log = []
    s1 = _between(draft_text, "## 1. Task and labels", "## 2. Evidence views and source roles")
    s3 = _between(draft_text, "## 3. Operational rules", "## 4. Matched training examples")
    s4 = _between(draft_text, "## 4. Matched training examples", "## 5. Review procedure")
    protected_blocks = re.findall(r"```text\n.*?```", s4, flags=re.S) + \
        [ln for ln in s4.splitlines() if ln.startswith("> ")]

    t = draft_text
    head = t[: t.index("## 1. Task and labels")]
    t = _once(t, head, HEADER, log, "R1", "remove draft title, version/status notes and the post-hoc/provenance "
              "paragraph (administrative; refer to the earlier study and review status)")
    t = _once(t, "Stage1 uses complete cited evidence (HS / JS-cited-v4). Stage2, where assigned, adds separately "
              "marked summaries\nthat were available during generation but not cited (HA-gen / JA-gen-v4).",
              "Stage 1 uses complete cited evidence. Stage 2, where assigned, adds separately marked summaries\n"
              "that were available during generation but not cited.", log, "R2",
              "remove internal reference/judge-policy names (HS, JS-cited-v4, HA-gen, JA-gen-v4); 'Stage1/Stage2' "
              "spacing; meaning unchanged")
    intro = _between(t, "The evidence excerpts below are authentic previously exposed", "### Example 1")
    t = _once(t, intro, SECTION4_INTRO + "\n", log, "R3",
              "Architect 32.3 R3 (exact text): excerpts contain raw lines AND marked derived summaries; replaces "
              "earlier-study provenance wording; one blank line kept before Example 1")
    for k, suffix in (("R4a", " — replacement pending confirmation"), ("R4b", " — approved")):
        while suffix in t:
            i = t.index(suffix)
            line = t[t.rindex("\n", 0, i) + 1: t.index("\n", i)]
            t = _once(t, line, line.replace(suffix, ""), log, f"{k}:{line[4:30]}", "remove review-status suffix")
    s5 = t[t.index("## 5. Review procedure"):]
    t = _once(t, s5, SECTION5, log, "R5",
              "Architect 32.3 R5 (exact text): rater and adjudicator working procedure, translation-only rule, "
              "completion-and-lock rule for the two raters, F blind-first and cross-stage rule")
    # protected content checks
    if _between(t, "## 1. Task and labels", "## 2. Evidence views and source roles") != s1:
        raise SystemExit("[FAIL] Section 1 changed")
    if _between(t, "## 3. Operational rules", "## 4. Matched training examples") != s3:
        raise SystemExit("[FAIL] Section 3 changed")
    for b in protected_blocks:
        if b not in t:
            raise SystemExit("[FAIL] a training excerpt or teaching claim changed")
    bad = [w for w in FORBIDDEN if w.lower() in t.lower()]
    if bad:
        raise SystemExit(f"[FAIL] rendered guide still contains {bad}")
    return t, log


def change_report(draft_sha, rendered, log):
    lines = [f"Rendering {RENDER_VERSION}; draft SHA-256 {draft_sha}; rendered SHA-256 "
             f"{hashlib.sha256(rendered.encode('utf-8')).hexdigest()}.", ""]
    for c in log:
        lines += [f"### {c['id']}", f"Reason: {c['reason']}", "", "Old:", "```text", c["old"].rstrip("\n"), "```",
                  "New:", "```text", c["new"].rstrip("\n") or "(removed)", "```", ""]
    return "\n".join(lines)

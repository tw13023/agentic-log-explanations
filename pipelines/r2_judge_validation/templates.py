"""
Round-2 judge validation: frozen judge prompt templates and request payloads (action plan 18.4).

Template L (J0, JC): the published system and user prompt, byte for byte (pipelines/rq2_fair_baselines.py).
Template S (JS-cited-v4, JA-gen-v4): the shared source-aware user template of 18.4, same system text.
Settings for every new comparison and replicate: model gpt-4.1, temperature 0, max_completion_tokens 16.

Payload identity = SHA-256 of the canonical JSON of the exact API payload. Policy/render provenance and replicate
identity are recorded separately by the runner; they are not part of the payload.
"""

import hashlib
import json

SYSTEM = "You are an expert log anomaly analyst evaluating explanation accuracy."
MODEL = "gpt-4.1"
EXPECTED_RESOLVED_MODEL = "gpt-4.1-2025-04-14"
TEMPERATURE = 0.0
MAX_COMPLETION_TOKENS = 16
PUBLISHED_MAX_COMPLETION_TOKENS = 1024  # history only (src/llm_client.py default used by the published runs)

TEMPLATE_L = ("EVIDENCE (cited log lines):\n{evidence_text}\n\n"
              "CLAIM:\n{claim_text}\n\n"
              "Is this claim factually supported by the cited evidence log lines?\n"
              "- Accept if error type, pattern, and key details are correct.\n"
              "- Reject if the claim states facts that contradict or are absent from the evidence.\n"
              "Answer with exactly YES or NO.")
TEMPLATE_S = ("EVIDENCE (cited evidence and any separately marked derived context):\n{evidence_text}\n\n"
              "CLAIM:\n{claim_text}\n\n"
              "Is this claim factually supported by the provided evidence?\n"
              "- Accept if error type, pattern, and key details are correct.\n"
              "- Reject if the claim states facts that contradict or are absent from the evidence.\n"
              "Answer with exactly YES or NO.")
TEMPLATES = {"L": TEMPLATE_L, "S": TEMPLATE_S}
POLICY_TEMPLATE = {"J0": "L", "JC": "L", "JS-cited-v4": "S", "JA-gen-v4": "S"}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def template_versions():
    return {"system_sha256": sha(SYSTEM), "L_sha256": sha(TEMPLATE_L), "S_sha256": sha(TEMPLATE_S)}


def payload(policy, claim_text, evidence_text):
    user = TEMPLATES[POLICY_TEMPLATE[policy]].format(evidence_text=evidence_text, claim_text=claim_text)
    return {"model": MODEL, "temperature": TEMPERATURE, "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}


def payload_sha(p):
    return sha(json.dumps(p, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def parse_reply(content, finish_reason):
    """Exact YES/NO after stripping surrounding whitespace; anything else (or finish_reason != stop) is INVALID."""
    if finish_reason != "stop" or content is None:
        return "INVALID"
    c = content.strip()
    return c if c in ("YES", "NO") else "INVALID"

"""
extract.py — LLM claim extraction for the composio-100-research pipeline.

Entry points
------------
  extract()                  Primary extraction (all EXTRACTION_SCHEMA_FIELDS).
  extract_mcp()              Lightweight MCP-existence check (2 fields only).
  re_extract()               Field-targeted re-extraction using the escalation model.
  reconcile_claim()          Deterministic merge of primary and escalation Claims.
  run_extraction_pipeline()  Full orchestration: primary -> escalation -> reconcile.

Invariants
----------
  • NO business-verdict logic anywhere here — only Claims.
  • source_conflict is detected by COMPARING VALUES IN PYTHON CODE across
    per-source observations returned by the model.  No substring matching on
    the word "conflict".
  • escalation_disagreement=None means "never sent for escalation".
    escalation_disagreement=False means "escalated, agreed (or one was null)".
    escalation_disagreement=True means "genuine clash".
  • reconcile_claim() is a pure synchronous function — no LLM call, no I/O.
"""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from typing import Callable, Coroutine, Any

import config
from discover import Source
from llm import InvalidJSONError, call_llm_json
from rate_limiter import OpenRouterBudget, TokenBucket
from schema import (
    ACCESS_MODEL_VALUES,
    API_SURFACE_BREADTH_VALUES,
    API_SURFACE_TYPE_VALUES,
    AUTH_METHOD_VALUES,
    GATE_REASON_VALUES,
    REQUIRED_FIELDS,
    Claim,
    EvidenceSnippet,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Extraction schema definition
# ---------------------------------------------------------------------------

#: Fields requested in the primary extraction prompt.
#: "category" is intentionally absent — it comes from apps.json (ground truth)
#: and must never be inferred by an LLM.
EXTRACTION_SCHEMA_FIELDS: tuple[str, ...] = (
    "one_line_description",
    "auth_methods",
    "access_model",
    "gate_reason",
    "api_surface_type",
    "api_surface_breadth",
)

#: Per-field allowed values referenced in the prompt.
#: None means "free text" (e.g. one_line_description).
_FIELD_ALLOWED_VALUES: dict[str, tuple[str, ...] | None] = {
    "one_line_description": None,
    "auth_methods":         AUTH_METHOD_VALUES,
    "access_model":         ACCESS_MODEL_VALUES,
    "gate_reason":          GATE_REASON_VALUES,
    "api_surface_type":     API_SURFACE_TYPE_VALUES,
    "api_surface_breadth":  API_SURFACE_BREADTH_VALUES,
}

# Maximum total characters of source content included in one LLM prompt.
# Keeps prompts inside free-tier context windows (~32 k tokens).
_SOURCE_CHAR_BUDGET: int = 6_000

# Maximum characters per individual source (prevents one page dominating).
_PER_SOURCE_MAX_CHARS: int = 3_500


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _format_sources_block(sources: list[Source]) -> tuple[str, bool]:
    """
    Format sources into a numbered evidence block for inclusion in a prompt.

    Returns
    -------
    (block: str, was_truncated: bool)
        block          — formatted text ready for inclusion in a prompt.
        was_truncated  — True if any source was truncated to fit the budget.
    """
    parts: list[str] = []
    remaining = _SOURCE_CHAR_BUDGET
    was_truncated = False

    for i, src in enumerate(sources, start=1):
        content = src.content.strip()
        if not content:
            continue
        if len(content) > _PER_SOURCE_MAX_CHARS:
            content = content[:_PER_SOURCE_MAX_CHARS]
            was_truncated = True
        if remaining <= 0:
            was_truncated = True
            break
        # Trim to whatever budget remains
        content = content[:remaining]
        remaining -= len(content)
        parts.append(f"[SOURCE {i}]\nURL: {src.url}\n---\n{content}\n---")

    block = "\n\n".join(parts) if parts else "(no source content available)"
    return block, was_truncated


def _enum_list(values: tuple[str, ...] | None) -> str:
    if values is None:
        return "free text (≤120 chars)"
    return " | ".join(values)


def _build_primary_prompt(app: dict, sources: list[Source]) -> str:
    """
    Build the full primary-extraction prompt for one app.

    The response format asks the model to return ONE JSON object where each
    key is a field name.  For every field the model returns:
      - "value"      : the extracted value (or null)
      - "confidence" : "high" | "medium" | "low"
      - "evidence"   : list of per-source observations, each with:
            "source_url"   : the URL the snippet came from
            "snippet"      : verbatim text, ≤300 chars
            "source_value" : what THIS source says (may differ across sources)

    source_value is what lets the Python code detect cross-source conflicts
    WITHOUT relying on the model writing the word "conflict".
    """
    sources_block, truncated = _format_sources_block(sources)
    trunc_note = (
        "\nNOTE: Some source content was truncated to fit context limits.\n"
        if truncated else ""
    )

    field_specs: list[str] = []
    for fname in EXTRACTION_SCHEMA_FIELDS:
        allowed = _FIELD_ALLOWED_VALUES[fname]
        if fname == "auth_methods":
            spec = (
                f'  "{fname}": list from [ {_enum_list(allowed)} ] '
                f'(include every method observed; return [] NOT null if the '
                f'page clearly has no auth; return null if the page mentions '
                f'no authentication at all)'
            )
        elif allowed:
            spec = f'  "{fname}": one of [ {_enum_list(allowed)} ] or null'
        else:
            spec = f'  "{fname}": free text string or null'
        field_specs.append(spec)

    return f"""You are a precise API-research analyst extracting structured facts about a SaaS product.
App: {app['name']}
Category: {app.get('category', 'unknown')}
{trunc_note}
=== SOURCE DOCUMENTS ===
{sources_block}
=== END SOURCES ===

Extract the following fields ONLY from the source text above.

FIELD DEFINITIONS AND ALLOWED VALUES:
{chr(10).join(field_specs)}

CRITICAL ENUM FIELD RULES (STRICT):
1. For enum fields ("access_model", "gate_reason", "api_surface_type", "api_surface_breadth"), "value" MUST be EXACTLY one of the allowed literal values listed above, or null.
2. NEVER place evidence text, documentation prose, URLs, explanations, license names (e.g. "Apache License 2.0", "MIT"), or command names (e.g. "REST APIs", "mermaid run --plan") inside an enum "value" field. Put all supporting text ONLY inside "evidence" snippets.
3. Before returning 'not_found' or 'confirmed_absent' for api_surface_type, re-read every source's evidence text provided above. If any source contains language describing a REST, GraphQL, or other API (endpoint URLs, HTTP methods, request/response examples, words like 'REST API' or 'GraphQL'), you must classify it as documented_rest/documented_graphql/documented_other instead, even if another source seems inconclusive.
4. If a field cannot be determined with certainty from the text, return null for its value and "low" for confidence. Never infer or guess.

API SURFACE TYPE SPECIFICATION:
- "confirmed_absent": Emitted ONLY when the source text EXPLICITLY states that no public API exists (e.g. "We do not provide a public API", "No API is available", "API access is not supported"). A CLI repository or lack of API documentation alone is NOT "confirmed_absent" — if no API endpoints were found, return "not_found".
- "documented_rest": Explicit REST API endpoints/methods are documented in the source.
- "documented_graphql": Explicit GraphQL endpoints/schema are documented in the source.
- "documented_other": Explicit alternative network protocol (gRPC, SOAP, WebSocket).
- "not_found": No API documentation was located in the provided sources.

ADDITIONAL RULES:
4. Every NON-NULL value MUST be paired with at least one evidence entry containing a verbatim snippet (<300 chars) that directly supports it.
5. Provide per-source evidence: for each source mentioning a field, record what that source says in "source_value" to allow conflict detection.
6. "one_line_description" must be ≤120 chars, factual, and based only on the sources above.
7. "auth_methods" is a list — include ALL methods observed across all sources (e.g. ["api_key", "oauth2"]).
8. Confidence levels: "high" = explicit statement in text; "medium" = strongly implied; "low" = only vaguely suggested.

RESPONSE FORMAT — return ONLY this JSON object, no prose, no markdown fences:
{{
  "one_line_description": {{
    "value": <string or null>,
    "confidence": <"high"|"medium"|"low">,
    "evidence": [
      {{"source_url": <url>, "snippet": <verbatim ≤300 chars>, "source_value": <string or null>}}
    ]
  }},
  "auth_methods": {{
    "value": <list or null>,
    "confidence": <"high"|"medium"|"low">,
    "evidence": [
      {{"source_url": <url>, "snippet": <verbatim ≤300 chars>, "source_value": <list or null>}}
    ]
  }},
  "access_model": {{
    "value": <string or null>,
    "confidence": <"high"|"medium"|"low">,
    "evidence": [
      {{"source_url": <url>, "snippet": <verbatim ≤300 chars>, "source_value": <string or null>}}
    ]
  }},
  "gate_reason": {{
    "value": <string or null>,
    "confidence": <"high"|"medium"|"low">,
    "evidence": [
      {{"source_url": <url>, "snippet": <verbatim ≤300 chars>, "source_value": <string or null>}}
    ]
  }},
  "api_surface_type": {{
    "value": <string or null>,
    "confidence": <"high"|"medium"|"low">,
    "evidence": [
      {{"source_url": <url>, "snippet": <verbatim ≤300 chars>, "source_value": <string or null>}}
    ]
  }},
  "api_surface_breadth": {{
    "value": <string or null>,
    "confidence": <"high"|"medium"|"low">,
    "evidence": [
      {{"source_url": <url>, "snippet": <verbatim ≤300 chars>, "source_value": <string or null>}}
    ]
  }}
}}"""


def _build_targeted_prompt(app: dict, sources: list[Source], fields: list[str]) -> str:
    """Build a field-targeted prompt for re_extract() / escalation."""
    sources_block, truncated = _format_sources_block(sources)
    trunc_note = (
        "\nNOTE: Some source content was truncated.\n" if truncated else ""
    )

    field_specs: list[str] = []
    for fname in fields:
        allowed = _FIELD_ALLOWED_VALUES.get(fname)
        if fname == "auth_methods":
            spec = (
                f'  "{fname}": list from [ {_enum_list(allowed)} ] or null'
            )
        elif allowed:
            spec = f'  "{fname}": one of [ {_enum_list(allowed)} ] or null'
        else:
            spec = f'  "{fname}": free text or null'
        field_specs.append(spec)

    field_keys = "\n".join(
        f'  "{f}": {{"value": ..., "confidence": ..., "evidence": [...]}}'
        for f in fields
    )

    return f"""You are a precise API-research analyst. Extract ONLY the following specific fields for this SaaS app.
App: {app['name']}
{trunc_note}
=== SOURCE DOCUMENTS ===
{sources_block}
=== END SOURCES ===

FIELDS TO EXTRACT:
{chr(10).join(field_specs)}

STRICT RULES:
1. For enum fields, "value" MUST be EXACTLY one of the allowed literal values, or null. NEVER put evidence text, descriptions, license names, or commands in "value". Put all supporting text in "evidence".
2. "confirmed_absent" can ONLY be emitted if the text EXPLICITLY states that no API exists. If no API documentation was found, return "not_found".
3. Return null for any field not supported by the text. Never guess.
4. Every non-null value needs a verbatim snippet (<300 chars) and its source URL.
5. Include "source_value" per evidence item showing what that specific source says.
6. Confidence: "high" = explicit in text; "medium" = strongly implied; "low" = vaguely suggested.

RESPONSE FORMAT — ONLY this JSON, no markdown:
{{
{field_keys}
}}"""


def _build_mcp_prompt(app: dict, mcp_sources: list[Source]) -> str:
    """Lightweight 2-field MCP extraction prompt."""
    sources_block, _ = _format_sources_block(mcp_sources)
    return f"""You are checking whether this SaaS app has a published MCP (Model Context Protocol) server.
App: {app['name']}

=== SOURCE DOCUMENTS ===
{sources_block}
=== END SOURCES ===

Answer ONLY two fields:
  "mcp_exists": true if the text mentions an MCP server or MCP integration for {app['name']}, false if it explicitly says none exists, null if the text is silent/irrelevant.
  "mcp_source_url": the URL from the source that mentions MCP, or null.

RULES:
1. Return null (not false) if the source is silent — silence is not evidence of absence.
2. Only mark true if the text explicitly names an MCP server for {app['name']}.

RESPONSE FORMAT — ONLY this JSON, no markdown:
{{
  "mcp_exists": {{"value": <true|false|null>, "confidence": <"high"|"medium"|"low">, "evidence": [{{"source_url": <url>, "snippet": <≤300 chars>}}]}},
  "mcp_source_url": {{"value": <string or null>, "confidence": <"high"|"medium"|"low">, "evidence": []}}
}}"""


# ---------------------------------------------------------------------------
# JSON response -> Claims parser
# ---------------------------------------------------------------------------

def _normalise_value(fname: str, raw_value) -> str | list[str] | None:
    """
    Coerce the LLM's raw value to the canonical type for a field.

    - auth_methods  -> always list[str] (or None)
    - all others    -> str (or None)
    Strips unknown enum values silently (logs a warning) rather than raising,
    so one bad field doesn't discard all good ones.
    """
    if raw_value is None:
        return None

    allowed = _FIELD_ALLOWED_VALUES.get(fname)

    if fname == "auth_methods":
        if isinstance(raw_value, str):
            raw_value = [raw_value]
        if not isinstance(raw_value, list):
            return None
        cleaned = [
            v.strip().lower() for v in raw_value
            if isinstance(v, str) and v.strip().lower() in AUTH_METHOD_VALUES
        ]
        return cleaned if cleaned else None

    # Scalar fields
    if isinstance(raw_value, bool):
        # mcp_exists is bool — handled separately in extract_mcp
        return raw_value
    if isinstance(raw_value, (int, float)):
        raw_value = str(raw_value)
    if not isinstance(raw_value, str):
        return None

    val = raw_value.strip()
    if not val:
        return None

    if allowed is not None:
        # Match case-insensitively against canonical allowed enum set
        allowed_map = {a.lower(): a for a in allowed}
        val_lower = val.lower()
        if val_lower not in allowed_map:
            logger.warning(
                "Field '%s': value %r not in allowed set %s — returning null",
                fname, raw_value, allowed
            )
            return None
        return allowed_map[val_lower]

    return val


def _normalise_confidence(raw) -> str:
    """Return a valid confidence literal, defaulting to 'low' on bad input."""
    if raw in ("high", "medium", "low"):
        return raw
    return "low"


def _values_equal(a, b) -> bool:
    """
    Compare two claim values for equality, handling list fields correctly.

    For auth_methods (lists), order-insensitive comparison via frozenset.
    For all others, plain equality.
    """
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, list) and isinstance(b, list):
        return frozenset(a) == frozenset(b)
    return a == b


def _parse_response_to_claims(
    app_name: str,
    raw_json: dict,
    fields: tuple[str, ...] | list[str],
) -> list[Claim]:
    """
    Convert a validated LLM JSON response dict into a list of Claim objects.

    Source-conflict detection
    -------------------------
    For each field, the model returns an "evidence" array where each item
    has a "source_value" key indicating what that specific source says.
    We compare all non-null source_values in Python code:
      - If any two disagree -> source_conflict=True on that Claim.
      - We do NOT look for the string "conflict" anywhere in the response.
    """
    claims: list[Claim] = []

    for fname in fields:
        field_data = raw_json.get(fname)
        if not isinstance(field_data, dict):
            # Model omitted the field entirely — treat as null/low
            claims.append(Claim(field=fname, value=None, confidence="low"))
            continue

        raw_value = field_data.get("value")
        raw_conf = field_data.get("confidence")
        evidence_raw = field_data.get("evidence") or []

        value = _normalise_value(fname, raw_value)
        confidence = _normalise_confidence(raw_conf)

        # Build EvidenceSnippet objects, capping snippet length at 300 chars
        snippets: list[EvidenceSnippet] = []
        source_values: list = []

        for ev in evidence_raw:
            if not isinstance(ev, dict):
                continue
            url = str(ev.get("source_url") or "").strip()
            snippet = str(ev.get("snippet") or "").strip()[:300]
            sv = _normalise_value(fname, ev.get("source_value"))

            if url and snippet:
                snippets.append(EvidenceSnippet(source_url=url, snippet=snippet))
            if sv is not None:
                source_values.append(sv)

        # --- Source-conflict detection (pure Python, no substring matching) ---
        source_conflict = False
        if len(source_values) >= 2:
            first = source_values[0]
            for other in source_values[1:]:
                if not _values_equal(first, other):
                    source_conflict = True
                    break

        # schema.py validate() requires non-null value -> ≥1 snippet
        # If we have a non-null value but no snippets, demote to null
        if value is not None and not snippets:
            logger.warning(
                "[%s] Field '%s': value=%r has no evidence snippets — demoting to null "
                "(model failed to provide grounding).",
                app_name, fname, value,
            )
            value = None
            confidence = "low"

        claims.append(Claim(
            field=fname,
            value=value,
            confidence=confidence,
            source_conflict=source_conflict,
            evidence_snippets=snippets,
        ))

    return claims


# ---------------------------------------------------------------------------
# Primary extraction
# ---------------------------------------------------------------------------

async def extract(
    app: dict,
    sources: list[Source],
    limiter: TokenBucket,
    budget: OpenRouterBudget,
) -> list[Claim]:
    """
    Primary extraction pass: extract all EXTRACTION_SCHEMA_FIELDS from sources.

    Calls llm.py's call_llm_json with role="extraction".
    Returns a Claim per field.  On empty sources or total LLM failure,
    returns all-null Claims so decide.py gets NEEDS_REVIEW, not a crash.

    Parameters
    ----------
    app : dict
        One entry from apps.json.
    sources : list[Source]
        Web pages fetched by discover.py.  May be empty.
    limiter : TokenBucket
        OpenRouter rate limiter.
    budget : OpenRouterBudget
        OpenRouter daily call counter.
    """
    app_name = app["name"]

    if not sources:
        logger.warning("[%s] extract: no sources — returning all-null claims.", app_name)
        return [
            Claim(field=f, value=None, confidence="low")
            for f in EXTRACTION_SCHEMA_FIELDS
        ]

    prompt = _build_primary_prompt(app, sources)

    try:
        raw = await call_llm_json(
            role="extraction",
            prompt=prompt,
            limiter=limiter,
            budget=budget,
        )
    except InvalidJSONError as exc:
        logger.error("[%s] extract: InvalidJSONError — %s", app_name, exc)
        return [Claim(field=f, value=None, confidence="low") for f in EXTRACTION_SCHEMA_FIELDS]
    except Exception as exc:
        logger.error("[%s] extract: unexpected error — %s", app_name, exc)
        return [Claim(field=f, value=None, confidence="low") for f in EXTRACTION_SCHEMA_FIELDS]

    claims = _parse_response_to_claims(app_name, raw, EXTRACTION_SCHEMA_FIELDS)
    logger.info(
        "[%s] extract: %d claims parsed, %d with value, %d with source_conflict",
        app_name,
        len(claims),
        sum(1 for c in claims if c.value is not None),
        sum(1 for c in claims if c.source_conflict),
    )
    return claims


# ---------------------------------------------------------------------------
# MCP extraction (lightweight, separate prompt)
# ---------------------------------------------------------------------------

async def extract_mcp(
    app: dict,
    mcp_sources: list[Source],
    limiter: TokenBucket,
    budget: OpenRouterBudget,
) -> Claim:
    """
    Lightweight MCP existence check — 2-field prompt, role="extraction".

    Always returns a Claim for field="mcp_exists".  Never silently omits it.
    If mcp_sources is empty, immediately returns null/low without an LLM call.

    Returns
    -------
    Claim
        field="mcp_exists", value=True|False|None, confidence=...
    """
    app_name = app["name"]

    if not mcp_sources:
        return Claim(field="mcp_exists", value=None, confidence="low")

    prompt = _build_mcp_prompt(app, mcp_sources)

    try:
        raw = await call_llm_json(
            role="extraction",
            prompt=prompt,
            limiter=limiter,
            budget=budget,
        )
    except (InvalidJSONError, Exception) as exc:
        logger.warning("[%s] extract_mcp: LLM call failed — %s", app_name, exc)
        return Claim(field="mcp_exists", value=None, confidence="low")

    # mcp_exists field
    mcp_data = raw.get("mcp_exists") or {}
    raw_value = mcp_data.get("value")
    raw_conf = mcp_data.get("confidence")
    evidence_raw = mcp_data.get("evidence") or []

    # value must be bool or None
    if isinstance(raw_value, bool):
        value = raw_value
    elif raw_value is None:
        value = None
    else:
        # Some models return "true"/"false" as strings
        s = str(raw_value).strip().lower()
        if s == "true":
            value = True
        elif s == "false":
            value = False
        else:
            value = None

    confidence = _normalise_confidence(raw_conf)

    snippets: list[EvidenceSnippet] = []
    for ev in evidence_raw:
        if not isinstance(ev, dict):
            continue
        url = str(ev.get("source_url") or "").strip()
        snippet = str(ev.get("snippet") or "").strip()[:300]
        if url and snippet:
            snippets.append(EvidenceSnippet(source_url=url, snippet=snippet))

    # schema validate() rule: non-null value needs ≥1 snippet
    if value is not None and not snippets:
        value = None
        confidence = "low"

    if value is None:
        confidence = "low"

    return Claim(
        field="mcp_exists",
        value=value,
        confidence=confidence,
        evidence_snippets=snippets,
    )


# ---------------------------------------------------------------------------
# Targeted re-extraction for escalation (DIFFERENT model from primary)
# ---------------------------------------------------------------------------

async def re_extract(
    app: dict,
    sources: list[Source],
    fields: list[str],
    limiter: TokenBucket,
    budget: OpenRouterBudget,
) -> list[Claim]:
    """
    Field-targeted re-extraction using the escalation model.

    Deliberately uses role="escalation" — a different model lineage from
    "extraction" — to produce a genuinely independent second read.  This is
    not "ask the same model to reconsider".

    Parameters
    ----------
    fields : list[str]
        Subset of EXTRACTION_SCHEMA_FIELDS to re-extract.  Only fields with a
        low-confidence or conflict primary reading should be passed here.
    """
    app_name = app["name"]

    if not fields:
        return []

    if not sources:
        logger.warning("[%s] re_extract: no escalation sources — all-null.", app_name)
        return [Claim(field=f, value=None, confidence="low") for f in fields]

    prompt = _build_targeted_prompt(app, sources, fields)

    try:
        raw = await call_llm_json(
            role="escalation",          # <-- different model from "extraction"
            prompt=prompt,
            limiter=limiter,
            budget=budget,
        )
    except (InvalidJSONError, Exception) as exc:
        logger.error("[%s] re_extract: LLM call failed — %s", app_name, exc)
        return [Claim(field=f, value=None, confidence="low") for f in fields]

    claims = _parse_response_to_claims(app_name, raw, fields)
    logger.info(
        "[%s] re_extract: %d escalation claims, %d with value",
        app_name, len(claims), sum(1 for c in claims if c.value is not None),
    )
    return claims


# ---------------------------------------------------------------------------
# Deterministic reconciliation — pure Python, no LLM call
# ---------------------------------------------------------------------------

_CONFIDENCE_RANK: dict[str, int] = {"high": 2, "medium": 1, "low": 0}
_CONFIDENCE_FROM_RANK: dict[int, str] = {2: "high", 1: "medium", 0: "low"}


def reconcile_claim(primary: Claim, escalation: Claim | None) -> Claim:
    """
    Deterministically merge a primary Claim with its escalation counterpart.

    This is a PURE FUNCTION — no LLM call, no I/O, no side effects.
    It implements the exact truth table specified in the pipeline design.

    Truth table
    -----------
    escalation is None
        Return primary unchanged.  escalation_disagreement stays None.
        (None = "never got a second look", not "agreed".)

    same non-null value on both
        value      = shared value
        confidence = "high" ONLY if BOTH were "high"; else "medium"
                     (agreement cannot manufacture "high" from two non-highs)
        escalation_disagreement = False
        snippets   = primary's + escalation's (both kept for audit trail)

    exactly one is null (the other is non-null)
        value      = the non-null value
        confidence = "medium" if that one's original confidence was "high"
                     else "low"
                     (partial corroboration weakens confidence one step)
        escalation_disagreement = False
        snippets   = from the non-null one only

    both null
        value      = None
        confidence = lower of the two original confidences
        escalation_disagreement = False  (both simply didn't find it)
        snippets   = combined (will be empty in practice)

    different non-null values (genuine clash)
        value      = None
        confidence = "low"
        escalation_disagreement = True
        snippets   = BOTH primary's and escalation's (human adjudication trail)
    """
    # --- Case 1: escalation never ran ---
    if escalation is None:
        # Return a copy with escalation_disagreement explicitly None
        result = deepcopy(primary)
        result.escalation_disagreement = None
        return result

    p_val = primary.value
    e_val = escalation.value
    p_rank = _CONFIDENCE_RANK[primary.confidence]
    e_rank = _CONFIDENCE_RANK[escalation.confidence]

    both_snippets = list(primary.evidence_snippets) + list(escalation.evidence_snippets)

    # --- Case 2: same non-null value on both ---
    if p_val is not None and e_val is not None and _values_equal(p_val, e_val):
        merged_rank = min(p_rank, e_rank)           # cap: agreement can't promote to high
        if p_rank == 2 and e_rank == 2:             # both independently "high"
            merged_conf = "high"
        else:
            merged_conf = _CONFIDENCE_FROM_RANK[max(merged_rank, 1)]   # at least "medium"
        return Claim(
            field=primary.field,
            value=p_val,
            confidence=merged_conf,
            source_conflict=primary.source_conflict or escalation.source_conflict,
            escalation_disagreement=False,
            evidence_snippets=both_snippets,
        )

    # --- Case 3: exactly one is null ---
    if (p_val is None) != (e_val is None):
        non_null_claim = primary if p_val is not None else escalation
        nn_rank = _CONFIDENCE_RANK[non_null_claim.confidence]
        # Partial corroboration: step confidence down one level
        result_conf = "medium" if nn_rank == 2 else "low"
        return Claim(
            field=primary.field,
            value=non_null_claim.value,
            confidence=result_conf,
            source_conflict=primary.source_conflict or escalation.source_conflict,
            escalation_disagreement=False,
            evidence_snippets=list(non_null_claim.evidence_snippets),
        )

    # --- Case 4: both null ---
    if p_val is None and e_val is None:
        lower_rank = min(p_rank, e_rank)
        return Claim(
            field=primary.field,
            value=None,
            confidence=_CONFIDENCE_FROM_RANK[lower_rank],
            source_conflict=primary.source_conflict or escalation.source_conflict,
            escalation_disagreement=False,
            evidence_snippets=both_snippets,
        )

    # --- Subset/superset check for list-valued fields (auth_methods) ---
    if isinstance(primary.value, list) and isinstance(escalation.value, list):
        primary_set = set(primary.value)
        escalation_set = set(escalation.value)
        if primary_set <= escalation_set or escalation_set <= primary_set:
            # one is a subset of the other — compatible, not a conflict
            merged_value = sorted(primary_set | escalation_set)
            confidence = "high" if primary.confidence == "high" and escalation.confidence == "high" else "medium"
            return Claim(
                field=primary.field,
                value=merged_value,
                confidence=confidence,
                source_conflict=primary.source_conflict or escalation.source_conflict,
                escalation_disagreement=False,
                evidence_snippets=both_snippets,
            )

    # --- Case 5: different non-null values (genuine clash) ---
    return Claim(
        field=primary.field,
        value=None,
        confidence="low",
        source_conflict=primary.source_conflict or escalation.source_conflict,
        escalation_disagreement=True,
        evidence_snippets=both_snippets,
    )


# ---------------------------------------------------------------------------
# Full extraction pipeline orchestration
# ---------------------------------------------------------------------------

async def run_extraction_pipeline(
    app: dict,
    sources: list[Source],
    mcp_sources: list[Source],
    limiter: TokenBucket,
    budget: OpenRouterBudget,
    discover_escalation_fn: Callable[..., Coroutine[Any, Any, list[Source]]],
) -> list[Claim]:
    """
    Orchestrate the full extraction flow for one app.

    Steps
    -----
    1. Primary extraction (all EXTRACTION_SCHEMA_FIELDS).
    2. Identify claims needing escalation (REQUIRED_FIELDS only):
         confidence == "low"
         OR source_conflict == True
         OR (field == "api_surface_type" AND value == "not_found")
         — "not_found" often means discovery miss, not confirmed absence.
    3. If any required fields need escalation:
         a. Call discover_escalation_fn to fetch additional targeted sources.
         b. Call re_extract() on just those fields (escalation model).
         c. Call reconcile_claim() per field.
    4. For fields NOT escalated: set escalation_disagreement=None (via reconcile
       with escalation=None — already the correct behaviour).
    5. Append extract_mcp() result.
    6. Return final claim list.

    This function decides NOTHING — it only produces Claims.
    All verdict logic belongs in decide.py.

    Parameters
    ----------
    discover_escalation_fn
        Async callable with signature:
        (app, missing_fields, composio_client, composio_budget) -> list[Source]
        Typically discover.escalation_discover, injected to avoid circular import.
    """
    app_name = app["name"]

    # --- Step 1: Primary extraction ---
    primary_claims: list[Claim] = await extract(app, sources, limiter, budget)

    # Build a fast lookup: field_name -> primary Claim
    primary_by_field: dict[str, Claim] = {c.field: c for c in primary_claims}

    # --- Step 2: Identify required fields needing escalation ---
    # api_surface_type == "not_found" always escalates, even at high confidence:
    # "not_found" is usually a discovery miss (auth-only page), not true absence.
    # escalation_discover() then runs a REST/GraphQL-targeted search for new sources.
    needs_escalation: list[str] = [
        f for f in REQUIRED_FIELDS
        if f in primary_by_field
        and (
            primary_by_field[f].confidence == "low"
            or primary_by_field[f].source_conflict
            or (
                f == "api_surface_type"
                and primary_by_field[f].value == "not_found"
            )
        )
    ]

    escalation_by_field: dict[str, Claim] = {}

    # --- Step 3: Escalate if needed ---
    if needs_escalation:
        logger.info(
            "[%s] Escalating %d required field(s): %s",
            app_name, len(needs_escalation), needs_escalation,
        )
        try:
            esc_sources: list[Source] = await discover_escalation_fn(needs_escalation)
        except Exception as exc:
            logger.error(
                "[%s] escalation_discover failed — skipping escalation: %s", app_name, exc
            )
            esc_sources = []

        if esc_sources:
            esc_claims = await re_extract(app, esc_sources, needs_escalation, limiter, budget)
            escalation_by_field = {c.field: c for c in esc_claims}
        else:
            logger.warning(
                "[%s] Escalation sources empty — required fields %s remain unescalated.",
                app_name, needs_escalation,
            )

    # --- Step 4: Reconcile all EXTRACTION_SCHEMA_FIELDS ---
    # Stamp pre_escalation_value BEFORE reconcile_claim() may change the value.
    # This preserves the raw primary-extraction reading that verify.py needs
    # for the apples-to-apples first_pass vs post_verification comparison.
    final_claims: list[Claim] = []
    for claim in primary_claims:
        claim.pre_escalation_value = claim.value          # snapshot before reconcile
        esc = escalation_by_field.get(claim.field)        # None if not escalated
        reconciled = reconcile_claim(claim, esc)
        # Carry the snapshot forward onto the reconciled claim so it survives
        # serialisation into results.jsonl and is readable by verify.py later.
        reconciled.pre_escalation_value = claim.pre_escalation_value
        final_claims.append(reconciled)

    # --- Step 5: MCP extraction ---
    mcp_claim = await extract_mcp(app, mcp_sources, limiter, budget)
    final_claims.append(mcp_claim)

    logger.info(
        "[%s] run_extraction_pipeline complete: %d total claims, "
        "%d non-null, %d with escalation_disagreement=True",
        app_name,
        len(final_claims),
        sum(1 for c in final_claims if c.value is not None),
        sum(1 for c in final_claims if c.escalation_disagreement is True),
    )

    return final_claims


# ---------------------------------------------------------------------------
# Smoke test — offline unit tests only (no network)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio as _asyncio

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)-8s %(name)s: %(message)s",
    )

    print("=" * 65)
    print("extract.py — offline unit tests")
    print("=" * 65)

    # ------------------------------------------------------------------
    # Test 1: _values_equal
    # ------------------------------------------------------------------
    print("\n[_values_equal]")
    cases_eq = [
        (None, None, True),
        (None, "x", False),
        ("x", "x", True),
        ("x", "y", False),
        (["oauth2", "api_key"], ["api_key", "oauth2"], True),   # list order-insensitive
        (["oauth2"], ["api_key"], False),
        (["oauth2", "api_key"], ["oauth2"], False),
    ]
    for a, b, expected in cases_eq:
        got = _values_equal(a, b)
        ok = got == expected
        print(f"  [{'OK' if ok else 'FAIL'}] _values_equal({a!r}, {b!r}) = {got}")

    # ------------------------------------------------------------------
    # Test 2: reconcile_claim truth table
    # ------------------------------------------------------------------
    print("\n[reconcile_claim truth table]")

    def _c(field, value, confidence, snippets=None, source_conflict=False):
        snips = snippets or []
        if snips and isinstance(snips[0], tuple):
            snips = [EvidenceSnippet(source_url=u, snippet=s) for u, s in snips]
        return Claim(field=field, value=value, confidence=confidence,
                     source_conflict=source_conflict, evidence_snippets=snips)

    snip_a = [("https://a.com", "snippet from A")]
    snip_b = [("https://b.com", "snippet from B")]

    reconcile_cases = [
        # (description, primary, escalation, expected_value, expected_conf, expected_esc_disagree, expected_snippets_count)
        (
            "escalation=None -> unchanged, disagreement=None",
            _c("access_model", "self_serve", "high", snip_a),
            None,
            "self_serve", "high", None, 1,
        ),
        (
            "both high same -> confidence=high",
            _c("access_model", "self_serve", "high", snip_a),
            _c("access_model", "self_serve", "high", snip_b),
            "self_serve", "high", False, 2,
        ),
        (
            "both agree, one medium -> confidence=medium (not high)",
            _c("access_model", "self_serve", "high", snip_a),
            _c("access_model", "self_serve", "medium", snip_b),
            "self_serve", "medium", False, 2,
        ),
        (
            "primary=value, escalation=null -> medium (primary was high)",
            _c("access_model", "self_serve", "high", snip_a),
            _c("access_model", None, "low"),
            "self_serve", "medium", False, 1,
        ),
        (
            "primary=null, escalation=value (medium) -> low",
            _c("access_model", None, "low"),
            _c("access_model", "paid_plan", "medium", snip_b),
            "paid_plan", "low", False, 1,
        ),
        (
            "both null -> value=None, lower conf",
            _c("access_model", None, "medium"),
            _c("access_model", None, "low"),
            None, "low", False, 0,
        ),
        (
            "different non-null -> genuine clash, value=None, conf=low, disagreement=True",
            _c("access_model", "self_serve", "high", snip_a),
            _c("access_model", "paid_plan", "high", snip_b),
            None, "low", True, 2,
        ),
        (
            "auth_methods lists equal (order-insensitive) -> agree",
            _c("auth_methods", ["oauth2", "api_key"], "high", snip_a),
            _c("auth_methods", ["api_key", "oauth2"], "high", snip_b),
            ["api_key", "oauth2"], "high", False, 2,
        ),
        (
            "auth_methods list subset/superset -> compatible union, no disagreement",
            _c("auth_methods", ["oauth2"], "high", snip_a),
            _c("auth_methods", ["api_key", "oauth2"], "high", snip_b),
            ["api_key", "oauth2"], "high", False, 2,
        ),
    ]

    all_ok = True
    for desc, prim, esc, exp_val, exp_conf, exp_dis, exp_snips in reconcile_cases:
        result = reconcile_claim(prim, esc)
        val_ok = _values_equal(result.value, exp_val)
        conf_ok = result.confidence == exp_conf
        dis_ok = result.escalation_disagreement == exp_dis
        snip_ok = len(result.evidence_snippets) == exp_snips
        ok = val_ok and conf_ok and dis_ok and snip_ok
        if not ok:
            all_ok = False
        print(
            f"  [{'OK' if ok else 'FAIL'}] {desc}\n"
            f"           val={result.value!r}({val_ok}) conf={result.confidence!r}({conf_ok}) "
            f"dis={result.escalation_disagreement!r}({dis_ok}) snips={len(result.evidence_snippets)}({snip_ok})"
        )

    # ------------------------------------------------------------------
    # Test 3: _parse_response_to_claims — source_conflict detection
    # ------------------------------------------------------------------
    print("\n[_parse_response_to_claims — source_conflict detection]")

    fake_response_conflict = {
        "access_model": {
            "value": "self_serve",
            "confidence": "medium",
            "evidence": [
                {"source_url": "https://a.com", "snippet": "Free signup available.", "source_value": "self_serve"},
                {"source_url": "https://b.com", "snippet": "Requires enterprise plan.", "source_value": "paid_plan"},
            ],
        },
        "auth_methods": {
            "value": ["oauth2"],
            "confidence": "high",
            "evidence": [
                {"source_url": "https://a.com", "snippet": "Uses OAuth2.", "source_value": ["oauth2"]},
                {"source_url": "https://b.com", "snippet": "OAuth2 is supported.", "source_value": ["oauth2"]},
            ],
        },
    }
    claims_out = _parse_response_to_claims("TestApp", fake_response_conflict, ["access_model", "auth_methods"])
    for c in claims_out:
        print(f"  field={c.field!r:18s} value={c.value!r:30s} source_conflict={c.source_conflict}")
    assert any(c.field == "access_model" and c.source_conflict for c in claims_out), \
        "access_model should have source_conflict=True"
    assert any(c.field == "auth_methods" and not c.source_conflict for c in claims_out), \
        "auth_methods should have source_conflict=False (both sources agree)"
    print("  source_conflict detection: OK")

    # ------------------------------------------------------------------
    # Test 4: extract_mcp with empty sources returns null/low immediately
    # ------------------------------------------------------------------
    print("\n[extract_mcp with empty sources]")
    async def _test_mcp_empty():
        claim = await extract_mcp(
            {"name": "TestApp"},
            [],                        # empty mcp_sources
            TokenBucket(rate=10),
            OpenRouterBudget(daily_cap=100),
        )
        assert claim.field == "mcp_exists"
        assert claim.value is None
        assert claim.confidence == "low"
        print("  extract_mcp(empty) -> field=mcp_exists, value=None, confidence=low  OK")

    _asyncio.run(_test_mcp_empty())

    if all_ok:
        print("\nAll offline tests passed.")
    else:
        print("\nSome tests FAILED — review reconcile_claim truth table.")

    print("\n" + "=" * 65)
    print("Smoke test complete.")

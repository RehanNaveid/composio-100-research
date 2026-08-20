"""
Data contract for the composio-100-research pipeline.

All dataclasses here define the canonical shape of:
  - extracted Claims (atomic LLM outputs, never a final verdict)
  - Decisions (produced only by decide.py, never by an LLM)
  - AppResult (unit of work per SaaS app, written to results.jsonl)

Do NOT rename or add fields without updating the parallel serialisers
(to_json / from_json) and notifying the project owner.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal


# ---------------------------------------------------------------------------
# Enum-value constants — these are the only legal values for specific Claim
# fields.  Referenced identically by extract.py (for prompting) and
# decide.py (for assertion checks).  Never duplicate these elsewhere.
# ---------------------------------------------------------------------------

#: Legal ``value`` options for the ``access_model`` claim.
ACCESS_MODEL_VALUES: tuple[str, ...] = (
    "self_serve",
    "paid_plan",
    "admin_approval",
    "partnership",
    "unknown",
)

#: Legal ``value`` options for the ``gate_reason`` claim.
GATE_REASON_VALUES: tuple[str, ...] = (
    "paid_plan",
    "admin_approval",
    "partnership",
    "none",
    "unknown",
)

#: Legal ``value`` options for the ``api_surface_type`` claim.
#:
#: ``documented_other`` → real alternative protocols (SOAP, gRPC, WebSocket
#:     streaming APIs) that exist alongside or INSTEAD of REST/GraphQL.
#:     A CLI tool with NO network API at all is ``confirmed_absent``, NOT
#:     ``documented_other``.
API_SURFACE_TYPE_VALUES: tuple[str, ...] = (
    "documented_rest",
    "documented_graphql",
    "documented_other",
    "confirmed_absent",
    "not_found",
)

#: Legal ``value`` options for the ``api_surface_breadth`` claim.
#: Qualitative only — never a fabricated endpoint count.
API_SURFACE_BREADTH_VALUES: tuple[str, ...] = (
    "narrow",
    "moderate",
    "broad",
)

#: Legal atomic items in the ``auth_methods`` claim list.
AUTH_METHOD_VALUES: tuple[str, ...] = (
    "oauth2",
    "api_key",
    "basic",
    "token",
    "other",
)

#: Claim field names that decide.py requires to produce a final verdict.
#: If any of these is missing or has value=None the verdict becomes NEEDS_REVIEW.
REQUIRED_FIELDS: tuple[str, ...] = (
    "access_model",
    "api_surface_type",
    "auth_methods",
)


# ---------------------------------------------------------------------------
# EvidenceSnippet
# ---------------------------------------------------------------------------

@dataclass
class EvidenceSnippet:
    """
    A short, verifiable excerpt from a fetched URL.

    ``snippet`` MUST be a real substring (≤ 300 chars) of content actually
    retrieved from ``source_url``.  It must never be fabricated or paraphrased.
    """

    source_url: str
    snippet: str  # ≤ 300 chars; must be a real substring of fetched content

    def to_dict(self) -> dict:
        return {"source_url": self.source_url, "snippet": self.snippet}

    @classmethod
    def from_dict(cls, d: dict) -> "EvidenceSnippet":
        return cls(source_url=d["source_url"], snippet=d["snippet"])


# ---------------------------------------------------------------------------
# Claim
# ---------------------------------------------------------------------------

@dataclass
class Claim:
    """
    One atomic, LLM-extracted assertion about a single attribute of a SaaS app.

    LLMs ONLY produce Claims.  They never produce a Decision or verdict.
    ``value = None`` is valid, expected, and frequent — it means the LLM
    found no reliable evidence.  Prompts must never pressure the model to guess.
    """

    field: str
    value: str | list[str] | None
    confidence: Literal["high", "medium", "low"]

    #: True when at least two sources within the primary extraction pass
    #: returned conflicting values for the same field.
    source_conflict: bool = False

    #: None  → this claim was never sent for escalation.
    #: True  → escalation model disagreed with the primary extraction.
    #: False → escalation model agreed with the primary extraction.
    escalation_disagreement: bool | None = None

    evidence_snippets: list[EvidenceSnippet] = field(default_factory=list)

    #: The raw primary-extraction value BEFORE reconcile_claim() ran.
    #: Set by run_extraction_pipeline() immediately after the primary extract()
    #: call, before any escalation or reconciliation.  Used by verify.py to
    #: compute the "first_pass" agreement rate against independent verifier output.
    #: None for claims that were never put through the primary extraction
    #: (e.g. mcp_exists, or claims built from null-only returns).
    pre_escalation_value: str | list[str] | None = field(default=None)

    def to_dict(self) -> dict:
        return {
            "field": self.field,
            "value": self.value,
            "confidence": self.confidence,
            "source_conflict": self.source_conflict,
            "escalation_disagreement": self.escalation_disagreement,
            "evidence_snippets": [e.to_dict() for e in self.evidence_snippets],
            "pre_escalation_value": self.pre_escalation_value,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Claim":
        return cls(
            field=d["field"],
            value=d["value"],
            confidence=d["confidence"],
            source_conflict=d.get("source_conflict", False),
            escalation_disagreement=d.get("escalation_disagreement", None),
            evidence_snippets=[
                EvidenceSnippet.from_dict(e) for e in d.get("evidence_snippets", [])
            ],
            pre_escalation_value=d.get("pre_escalation_value", None),
        )


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

@dataclass
class Decision:
    """
    Final verdict produced ONLY by decide.py (pure Python, deterministic).

    No LLM call must ever appear inside decide.py or produce this object.
    """

    verdict: Literal[
        "BUILD_NOW",
        "BUILD_WITH_GATE",
        "OUTREACH",
        "BLOCKED_NO_API",
        "NEEDS_REVIEW",
    ]

    #: Populated when verdict == "NEEDS_REVIEW" to explain why.
    review_reason: Literal[
        "low_confidence_required_field",
        "insufficient_evidence",
    ] | None = None

    #: Qualitative flags raised by decide.py (e.g. "shippable_gap").
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "review_reason": self.review_reason,
            "flags": list(self.flags),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Decision":
        return cls(
            verdict=d["verdict"],
            review_reason=d.get("review_reason", None),
            flags=d.get("flags", []),
        )


# ---------------------------------------------------------------------------
# ExistingComposioToolkit
# ---------------------------------------------------------------------------

@dataclass
class ExistingComposioToolkit:
    """
    Direct lookup result from toolkit_catalog.py.

    NOT a Claim.  Never produced or scored by an LLM.  Never carries a
    confidence score.  Values come from programmatic catalog inspection only.
    """

    exists: bool
    slug: str | None = None
    tool_count: int | None = None

    def to_dict(self) -> dict:
        return {
            "exists": self.exists,
            "slug": self.slug,
            "tool_count": self.tool_count,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExistingComposioToolkit":
        return cls(
            exists=d["exists"],
            slug=d.get("slug", None),
            tool_count=d.get("tool_count", None),
        )


# ---------------------------------------------------------------------------
# AppResult — the top-level unit written to results.jsonl
# ---------------------------------------------------------------------------

@dataclass
class AppResult:
    """
    Complete research record for one SaaS app.

    Serialised to JSONL immediately after each app finishes so that an
    interrupted run is fully resumable without data loss.
    """

    app: str
    status: Literal["success", "failed", "skipped_budget"]
    checked_at: str  # ISO 8601 timestamp

    claims: list[Claim] = field(default_factory=list)
    existing_composio_toolkit: ExistingComposioToolkit | None = None

    #: Must be None unless status == "success".
    #: Enforced by validate().
    decision: Decision | None = None

    #: Populated only when status == "failed".
    error: str | None = None

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """
        Raise ValueError for any data-integrity violation.

        Checks:
          1. decision must be None when status != "success".
          2. Every Claim with a non-None value must have at least one
             evidence_snippet backing it.  (A value with zero evidence
             snippets is a guess, which is never acceptable.)
        """
        # Rule 1: decision only allowed on successful results.
        if self.decision is not None and self.status != "success":
            raise ValueError(
                f"AppResult.validate() failed for '{self.app}': "
                f"decision is set but status='{self.status}'. "
                "decision must be None unless status == 'success'."
            )

        # Rule 2: non-None values must be backed by at least one snippet.
        for c in self.claims:
            if c.value is not None and len(c.evidence_snippets) == 0:
                raise ValueError(
                    f"AppResult.validate() failed for '{self.app}': "
                    f"Claim field='{c.field}' has value={c.value!r} but zero "
                    "evidence_snippets — this is a guess. Either add a supporting "
                    "snippet or set value=None."
                )

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "app": self.app,
            "status": self.status,
            "checked_at": self.checked_at,
            "claims": [c.to_dict() for c in self.claims],
            "existing_composio_toolkit": (
                self.existing_composio_toolkit.to_dict()
                if self.existing_composio_toolkit is not None
                else None
            ),
            "decision": self.decision.to_dict() if self.decision is not None else None,
            "error": self.error,
        }

    def to_json(self) -> str:
        """Serialise to a single-line JSON string suitable for JSONL append."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "AppResult":
        """Deserialise from a single JSONL line (inverse of to_json)."""
        d = json.loads(raw)

        toolkit_data = d.get("existing_composio_toolkit")
        decision_data = d.get("decision")

        return cls(
            app=d["app"],
            status=d["status"],
            checked_at=d["checked_at"],
            claims=[Claim.from_dict(c) for c in d.get("claims", [])],
            existing_composio_toolkit=(
                ExistingComposioToolkit.from_dict(toolkit_data)
                if toolkit_data is not None
                else None
            ),
            decision=(
                Decision.from_dict(decision_data)
                if decision_data is not None
                else None
            ),
            error=d.get("error", None),
        )


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import datetime
    from datetime import timezone

    # Build a minimal valid AppResult and round-trip it.
    snippet = EvidenceSnippet(
        source_url="https://stripe.com/docs/api",
        snippet="Stripe's API is organised around REST.",
    )
    claim = Claim(
        field="api_surface_type",
        value="documented_rest",
        confidence="high",
        evidence_snippets=[snippet],
    )
    toolkit = ExistingComposioToolkit(exists=True, slug="stripe", tool_count=52)
    decision = Decision(verdict="BUILD_NOW", flags=["shippable_gap"])
    result = AppResult(
        app="Stripe",
        status="success",
        checked_at=datetime.datetime.now(timezone.utc).isoformat(),
        claims=[claim],
        existing_composio_toolkit=toolkit,
        decision=decision,
    )

    result.validate()
    serialised = result.to_json()
    roundtripped = AppResult.from_json(serialised)
    roundtripped.validate()

    print("Round-trip OK:")
    print(f"  app        : {roundtripped.app}")
    print(f"  status     : {roundtripped.status}")
    print(f"  verdict    : {roundtripped.decision.verdict}")  # type: ignore[union-attr]
    print(f"  claim      : {roundtripped.claims[0].field} = {roundtripped.claims[0].value}")
    print(f"  toolkit    : {roundtripped.existing_composio_toolkit.slug}")  # type: ignore[union-attr]
    print()

    # Verify validate() rejects a guess (non-None value with no snippets).
    bad_claim = Claim(field="access_model", value="self_serve", confidence="low")
    bad_result = AppResult(
        app="FakeApp",
        status="success",
        checked_at=datetime.datetime.now(timezone.utc).isoformat(),
        claims=[bad_claim],
        decision=Decision(verdict="BUILD_NOW"),
    )
    try:
        bad_result.validate()
        print("ERROR: validate() should have raised for a guess with no snippets.")
    except ValueError as exc:
        print(f"Correctly rejected guess: {exc}")
    print()

    # Verify validate() rejects decision on a failed result.
    bad_status = AppResult(
        app="FakeApp2",
        status="failed",
        checked_at=datetime.datetime.now(timezone.utc).isoformat(),
        decision=Decision(verdict="BUILD_NOW"),
        error="timeout",
    )
    try:
        bad_status.validate()
        print("ERROR: validate() should have raised for decision on failed status.")
    except ValueError as exc:
        print(f"Correctly rejected decision on failed result: {exc}")

    print()
    print("Schema constants:")
    print(f"  REQUIRED_FIELDS       : {REQUIRED_FIELDS}")
    print(f"  ACCESS_MODEL_VALUES   : {ACCESS_MODEL_VALUES}")
    print(f"  API_SURFACE_TYPE_VALUES: {API_SURFACE_TYPE_VALUES}")
    print(f"  AUTH_METHOD_VALUES    : {AUTH_METHOD_VALUES}")

"""
decide.py — Deterministic verdict engine for the composio-100-research pipeline.

INVARIANTS (enforced by design, not by assertion):
  • Zero LLM calls.
  • Zero network calls.
  • Zero I/O of any kind.
  • Pure Python: fully unit-testable with hardcoded Claim lists, no mocking.
  • Only this file may produce a Decision.  extract.py and llm.py never do.

The decision logic is a plain precedence-ordered function, not a rules-engine
abstraction.  Keep it readable — an interviewer should be able to follow it
in 60 seconds.
"""

from __future__ import annotations

from schema import (
    REQUIRED_FIELDS,
    Claim,
    Decision,
    ExistingComposioToolkit,
)


# ---------------------------------------------------------------------------
# Core decision function
# ---------------------------------------------------------------------------

def evaluate_app(
    claims: list[Claim],
    toolkit_catalog_lookup: ExistingComposioToolkit,
) -> Decision:
    """
    Convert a list of Claims into a deterministic Decision.

    Precedence (strict — do not reorder):
    ──────────────────────────────────────
    1. Index claims by field name for REQUIRED_FIELDS.
    2. Confidence gate (checked BEFORE any value branch):
       If ANY required field is absent OR has confidence == "low"
       -> NEEDS_REVIEW / low_confidence_required_field.
       This gate catches "confirmed_absent at low confidence" BEFORE
       step 3 can short-circuit to BLOCKED_NO_API.
    3. api_surface_type value branch:
       "confirmed_absent"                              -> BLOCKED_NO_API
       "not_found"                                     -> NEEDS_REVIEW / insufficient_evidence
       "documented_rest|graphql|other"                 -> continue
    4. access_model value branch:
       "self_serve"                                    -> BUILD_NOW
       "paid_plan"                                     -> BUILD_WITH_GATE
       "admin_approval" | "partnership"                -> OUTREACH
       "unknown"                                       -> NEEDS_REVIEW / insufficient_evidence
    5. Shippable-gap flag:
       BUILD_NOW + toolkit_catalog_lookup.exists==False -> flag "shippable_gap"

    Parameters
    ----------
    claims : list[Claim]
        All claims produced by extract.py for one app.
    toolkit_catalog_lookup : ExistingComposioToolkit
        Direct catalog result from toolkit_catalog.lookup() — never an LLM output.

    Returns
    -------
    Decision
        One of the five verdict literals with optional flags and review_reason.
    """
    # Step 1 — index required claims
    by_field: dict[str, Claim] = {c.field: c for c in claims}

    # Step 2 — confidence gate (value is NEVER inspected here)
    for field_name in REQUIRED_FIELDS:
        claim = by_field.get(field_name)
        if claim is None or claim.confidence == "low":
            return Decision(
                verdict="NEEDS_REVIEW",
                review_reason="low_confidence_required_field",
            )

    # Past the gate: every required claim exists and confidence >= "medium"
    api_type  = by_field["api_surface_type"].value
    api_access = by_field["access_model"].value

    # Step 3 — api_surface_type value branch
    match api_type:
        case "confirmed_absent":
            return Decision(verdict="BLOCKED_NO_API")

        case "not_found":
            return Decision(
                verdict="NEEDS_REVIEW",
                review_reason="insufficient_evidence",
            )

        case "documented_rest" | "documented_graphql" | "documented_other":
            pass  # fall through to step 4

        case _:
            # Unexpected value that slipped past schema validation — treat as
            # insufficient evidence rather than silently assigning a wrong verdict.
            return Decision(
                verdict="NEEDS_REVIEW",
                review_reason="insufficient_evidence",
            )

    # Step 4 — access_model value branch
    match api_access:
        case "self_serve":
            verdict = "BUILD_NOW"
        case "paid_plan":
            verdict = "BUILD_WITH_GATE"
        case "admin_approval" | "partnership":
            verdict = "OUTREACH"
        case "unknown" | None | _:
            return Decision(
                verdict="NEEDS_REVIEW",
                review_reason="insufficient_evidence",
            )

    # Step 5 — shippable-gap flag
    flags: list[str] = []
    if verdict == "BUILD_NOW" and not toolkit_catalog_lookup.exists:
        flags.append("shippable_gap")

    return Decision(verdict=verdict, flags=flags)


# ---------------------------------------------------------------------------
# Human-readable explanation (for debug logs and HTML report)
# ---------------------------------------------------------------------------

def explain_decision(decision: Decision, claims: list[Claim]) -> str:
    """
    Return a one-sentence trace of why the verdict was reached.

    The sentence is structured so a developer can diagnose the decision
    without re-running the pipeline:
      "<VERDICT>: <primary reason>[ (<supporting detail>)]"

    Parameters
    ----------
    decision : Decision
        The Decision produced by evaluate_app().
    claims : list[Claim]
        The same claim list passed to evaluate_app().
    """
    by_field: dict[str, Claim] = {c.field: c for c in claims}
    verdict = decision.verdict

    # Find the specific claim that triggered a NEEDS_REVIEW verdict
    if verdict == "NEEDS_REVIEW":
        if decision.review_reason == "low_confidence_required_field":
            # Identify which required field(s) failed the gate
            culprits: list[str] = []
            for fname in REQUIRED_FIELDS:
                c = by_field.get(fname)
                if c is None:
                    culprits.append(f"{fname} missing")
                elif c.confidence == "low":
                    culprits.append(f"{fname} confidence=low")
            detail = "; ".join(culprits) if culprits else "unknown required field"
            return f"NEEDS_REVIEW: low confidence on required field(s) ({detail})."

        if decision.review_reason == "insufficient_evidence":
            api_type_claim = by_field.get("api_surface_type")
            access_claim   = by_field.get("access_model")
            if api_type_claim and api_type_claim.value == "not_found":
                return (
                    f"NEEDS_REVIEW: api_surface_type='not_found' — "
                    "no API documentation located in discovery sources."
                )
            if access_claim and access_claim.value == "unknown":
                return (
                    f"NEEDS_REVIEW: access_model='unknown' — "
                    "could not determine how developers access the API."
                )
            return "NEEDS_REVIEW: insufficient evidence for a confident verdict."

        return f"NEEDS_REVIEW: {decision.review_reason}."

    if verdict == "BLOCKED_NO_API":
        return (
            "BLOCKED_NO_API: api_surface_type='confirmed_absent' — "
            "no public API exists for this app."
        )

    if verdict == "BUILD_NOW":
        flag_note = " [shippable_gap: no existing Composio toolkit]" if "shippable_gap" in decision.flags else ""
        access_claim = by_field.get("access_model")
        api_claim    = by_field.get("api_surface_type")
        api_val  = api_claim.value  if api_claim  else "?"
        acc_val  = access_claim.value if access_claim else "?"
        return (
            f"BUILD_NOW: {api_val} API with self_serve access "
            f"(access_model={acc_val!r}){flag_note}."
        )

    if verdict == "BUILD_WITH_GATE":
        return (
            "BUILD_WITH_GATE: API available but access requires a paid plan "
            "(access_model='paid_plan')."
        )

    if verdict == "OUTREACH":
        access_claim = by_field.get("access_model")
        acc_val = access_claim.value if access_claim else "?"
        return (
            f"OUTREACH: API access is gated by {acc_val!r} — "
            "direct developer outreach required before build."
        )

    return f"{verdict}: no further detail available."


# ---------------------------------------------------------------------------
# Inline unit tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from schema import EvidenceSnippet

    def _main() -> None:

        # -----------------------------------------------------------------------
        # Helpers
        # -----------------------------------------------------------------------

        def _claim(
            field: str,
            value,
            confidence: str = "high",
            source_conflict: bool = False,
        ) -> Claim:
            """Build a minimal Claim; add a stub snippet for non-null values."""
            snippets = (
                [EvidenceSnippet(source_url="https://example.com", snippet="stub evidence")]
                if value is not None else []
            )
            return Claim(
                field=field,
                value=value,
                confidence=confidence,
                source_conflict=source_conflict,
                evidence_snippets=snippets,
            )

        def _base_claims(
            api_type: str = "documented_rest",
            api_type_conf: str = "high",
            access: str = "self_serve",
            access_conf: str = "high",
            auth: list | None = None,
            auth_conf: str = "high",
        ) -> list[Claim]:
            """Return the three required claims with sensible defaults."""
            return [
                _claim("api_surface_type", api_type, api_type_conf),
                _claim("access_model", access, access_conf),
                _claim("auth_methods", auth or ["api_key"], auth_conf),
            ]

        _NO_TOOLKIT  = ExistingComposioToolkit(exists=False)
        _HAS_TOOLKIT = ExistingComposioToolkit(exists=True, slug="stripe", tool_count=52)

        passed = 0
        failed = 0

        def check(label: str, got: Decision, want_verdict: str,
                  want_reason=None, want_flags=None):
            nonlocal passed, failed
            ok = (
                got.verdict == want_verdict
                and got.review_reason == want_reason
                and (want_flags is None or set(got.flags) == set(want_flags))
            )
            status = "OK  " if ok else "FAIL"
            print(
                f"  [{status}] {label}\n"
                f"         verdict={got.verdict!r} review_reason={got.review_reason!r} "
                f"flags={got.flags}"
            )
            if ok:
                passed += 1
            else:
                failed += 1
                print(f"         EXPECTED verdict={want_verdict!r} "
                      f"review_reason={want_reason!r} flags={want_flags}")

        print("=" * 65)
        print("decide.py — inline unit tests")
        print("=" * 65)

        # -----------------------------------------------------------------------
        # Confidence gate (step 2) — must fire BEFORE any value branch
        # -----------------------------------------------------------------------
        print("\n[Confidence gate — step 2]")

        check(
            "Missing api_surface_type -> NEEDS_REVIEW/low_confidence_required_field",
            evaluate_app(
                [_claim("access_model", "self_serve"), _claim("auth_methods", ["api_key"])],
                _NO_TOOLKIT,
            ),
            "NEEDS_REVIEW", "low_confidence_required_field",
        )

        check(
            "api_surface_type confidence=low -> NEEDS_REVIEW (value ignored, even if 'documented_rest')",
            evaluate_app(_base_claims(api_type="documented_rest", api_type_conf="low"), _NO_TOOLKIT),
            "NEEDS_REVIEW", "low_confidence_required_field",
        )

        check(
            "access_model confidence=low -> NEEDS_REVIEW",
            evaluate_app(_base_claims(access="self_serve", access_conf="low"), _NO_TOOLKIT),
            "NEEDS_REVIEW", "low_confidence_required_field",
        )

        check(
            "auth_methods confidence=low -> NEEDS_REVIEW",
            evaluate_app(_base_claims(auth_conf="low"), _NO_TOOLKIT),
            "NEEDS_REVIEW", "low_confidence_required_field",
        )

        # KEY EDGE CASE: confirmed_absent at LOW confidence must NOT reach BLOCKED_NO_API
        check(
            "confirmed_absent + confidence=LOW -> NEEDS_REVIEW (NOT BLOCKED_NO_API)",
            evaluate_app(
                _base_claims(api_type="confirmed_absent", api_type_conf="low"),
                _NO_TOOLKIT,
            ),
            "NEEDS_REVIEW", "low_confidence_required_field",
        )

        check(
            "not_found + confidence=LOW -> NEEDS_REVIEW/low_confidence (not insufficient_evidence)",
            evaluate_app(
                _base_claims(api_type="not_found", api_type_conf="low"),
                _NO_TOOLKIT,
            ),
            "NEEDS_REVIEW", "low_confidence_required_field",
        )

        # -----------------------------------------------------------------------
        # api_surface_type value branch (step 3) — only reached at medium+ confidence
        # -----------------------------------------------------------------------
        print("\n[api_surface_type value branch — step 3]")

        check(
            "confirmed_absent + confidence=high -> BLOCKED_NO_API",
            evaluate_app(
                _base_claims(api_type="confirmed_absent", api_type_conf="high"),
                _NO_TOOLKIT,
            ),
            "BLOCKED_NO_API",
        )

        check(
            "confirmed_absent + confidence=medium -> BLOCKED_NO_API",
            evaluate_app(
                _base_claims(api_type="confirmed_absent", api_type_conf="medium"),
                _NO_TOOLKIT,
            ),
            "BLOCKED_NO_API",
        )

        check(
            "not_found + confidence=medium -> NEEDS_REVIEW/insufficient_evidence",
            evaluate_app(
                _base_claims(api_type="not_found", api_type_conf="medium"),
                _NO_TOOLKIT,
            ),
            "NEEDS_REVIEW", "insufficient_evidence",
        )

        check(
            "documented_graphql -> passes to access_model branch",
            evaluate_app(_base_claims(api_type="documented_graphql"), _NO_TOOLKIT),
            "BUILD_NOW", None, ["shippable_gap"],
        )

        check(
            "documented_other -> passes to access_model branch",
            evaluate_app(_base_claims(api_type="documented_other"), _NO_TOOLKIT),
            "BUILD_NOW", None, ["shippable_gap"],
        )

        # -----------------------------------------------------------------------
        # access_model value branch (step 4)
        # -----------------------------------------------------------------------
        print("\n[access_model value branch — step 4]")

        check(
            "access_model=self_serve -> BUILD_NOW",
            evaluate_app(_base_claims(access="self_serve"), _NO_TOOLKIT),
            "BUILD_NOW",
        )

        check(
            "access_model=paid_plan -> BUILD_WITH_GATE",
            evaluate_app(_base_claims(access="paid_plan"), _NO_TOOLKIT),
            "BUILD_WITH_GATE",
        )

        check(
            "access_model=admin_approval -> OUTREACH",
            evaluate_app(_base_claims(access="admin_approval"), _NO_TOOLKIT),
            "OUTREACH",
        )

        check(
            "access_model=partnership -> OUTREACH",
            evaluate_app(_base_claims(access="partnership"), _NO_TOOLKIT),
            "OUTREACH",
        )

        check(
            "access_model=unknown -> NEEDS_REVIEW/insufficient_evidence",
            evaluate_app(_base_claims(access="unknown"), _NO_TOOLKIT),
            "NEEDS_REVIEW", "insufficient_evidence",
        )

        # -----------------------------------------------------------------------
        # Shippable-gap flag (step 5)
        # -----------------------------------------------------------------------
        print("\n[Shippable-gap flag — step 5]")

        check(
            "BUILD_NOW + no toolkit -> shippable_gap flag",
            evaluate_app(_base_claims(access="self_serve"), _NO_TOOLKIT),
            "BUILD_NOW", None, ["shippable_gap"],
        )

        check(
            "BUILD_NOW + toolkit exists -> NO shippable_gap flag",
            evaluate_app(_base_claims(access="self_serve"), _HAS_TOOLKIT),
            "BUILD_NOW", None, [],
        )

        check(
            "BUILD_WITH_GATE + no toolkit -> NO shippable_gap (only BUILD_NOW gets it)",
            evaluate_app(_base_claims(access="paid_plan"), _NO_TOOLKIT),
            "BUILD_WITH_GATE", None, [],
        )

        check(
            "OUTREACH + no toolkit -> NO shippable_gap",
            evaluate_app(_base_claims(access="admin_approval"), _NO_TOOLKIT),
            "OUTREACH", None, [],
        )

        # -----------------------------------------------------------------------
        # explain_decision traces
        # -----------------------------------------------------------------------
        print("\n[explain_decision traces]")

        def _explain(claims, toolkit=_NO_TOOLKIT):
            d = evaluate_app(claims, toolkit)
            return explain_decision(d, claims)

        traces = [
            ("BUILD_NOW + shippable_gap",
             _explain(_base_claims(access="self_serve"), _NO_TOOLKIT)),
            ("BUILD_NOW + toolkit exists",
             _explain(_base_claims(access="self_serve"), _HAS_TOOLKIT)),
            ("BUILD_WITH_GATE",
             _explain(_base_claims(access="paid_plan"))),
            ("OUTREACH/admin_approval",
             _explain(_base_claims(access="admin_approval"))),
            ("OUTREACH/partnership",
             _explain(_base_claims(access="partnership"))),
            ("BLOCKED_NO_API",
             _explain(_base_claims(api_type="confirmed_absent"))),
            ("NEEDS_REVIEW/not_found",
             _explain(_base_claims(api_type="not_found", api_type_conf="medium"))),
            ("NEEDS_REVIEW/low_conf",
             _explain(_base_claims(api_type_conf="low"))),
            ("NEEDS_REVIEW/access=unknown",
             _explain(_base_claims(access="unknown"))),
            ("NEEDS_REVIEW/missing field",
             _explain([_claim("api_surface_type", "documented_rest")])),
        ]
        for label, trace in traces:
            print(f"  {label}:\n    {trace}")

        # -----------------------------------------------------------------------
        # Summary
        # -----------------------------------------------------------------------
        print(f"\n{'=' * 65}")
        print(f"Results: {passed} passed, {failed} failed out of {passed + failed} tests.")
        if failed:
            print("SOME TESTS FAILED — review the output above.")
        else:
            print("All tests passed.")
        print("=" * 65)

    _main()

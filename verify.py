"""
verify.py — Blind verification stage for the composio-100-research pipeline.

Design invariants
-----------------
  * The verifier NEVER sees the original extracted value.  It sees ONLY the
    evidence snippets (raw text fragments) and the field definition.
    Showing the claim value first would prime the verifier toward agreement,
    making this a rubber-stamp rather than an independent read.
  * Verification uses role="verification" — a third model lineage distinct
    from extraction (role="extraction") and escalation (role="escalation").
  * existing_composio_toolkit is EXCLUDED from verification: it is a direct
    Composio API read, not an LLM claim.  There is nothing to verify against
    a second opinion.
  * Agreement is computed TWO ways over the SAME sample and SAME verifier
    output (apples-to-apples):
      - "first_pass"  : verifier_value vs pre_escalation_value
      - "post_reconciliation" : verifier_value vs final reconciled value
  * The CSV export is the mandatory manual-check artefact the assignment asks
    for.  Do not omit it even if agreement_rate is high.
  * notable_mismatches in the JSON report lists every actual disagreement, not
    just the count — honest reporting of misses, per the assignment spec.
"""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import random
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import config
from extract import _values_equal  # reuse the order-insensitive comparator
from llm import InvalidJSONError, call_llm_json
from rate_limiter import OpenRouterBudget, TokenBucket
from schema import (
    ACCESS_MODEL_VALUES,
    API_SURFACE_TYPE_VALUES,
    AUTH_METHOD_VALUES,
    AppResult,
    Claim,
    EvidenceSnippet,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Fields put through blind verification.
#: existing_composio_toolkit is intentionally absent — it is a direct API read.
VERIFIABLE_FIELDS: tuple[str, ...] = (
    "access_model",
    "api_surface_type",
    "auth_methods",
)

#: Allowed values used in the verifier prompt (mirrors schema.py constants).
_FIELD_ALLOWED: dict[str, tuple[str, ...] | None] = {
    "access_model":     ACCESS_MODEL_VALUES,
    "api_surface_type": API_SURFACE_TYPE_VALUES,
    "auth_methods":     AUTH_METHOD_VALUES,
}

#: Number of apps per stratification bucket.
_BUCKET_SIZE: int = 5

#: Total sample target (4 buckets × 5).
_SAMPLE_TARGET: int = _BUCKET_SIZE * 4


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class VerificationVerdict:
    """
    The result of one blind verification call for a single (app, field) pair.
    """
    app: str
    field: str
    #: Final reconciled value from results.jsonl.
    original_value: str | list[str] | None
    #: Raw primary-extraction value before reconcile_claim ran.
    pre_escalation_value: str | list[str] | None
    #: What the blind verifier independently determined from evidence alone.
    verifier_value: str | list[str] | None
    #: Agreement against the FINAL reconciled value.
    agreement: Literal["match", "verifier_also_unsure", "mismatch"]
    #: Agreement against the PRE-ESCALATION (first-pass) value.
    first_pass_agreement: Literal["match", "verifier_also_unsure", "mismatch"]
    evidence_snippets: list[EvidenceSnippet] = field(default_factory=list)


@dataclass
class PerFieldStats:
    field: str
    total: int = 0
    match: int = 0
    verifier_also_unsure: int = 0
    mismatch: int = 0
    first_pass_match: int = 0
    first_pass_mismatch: int = 0

    @property
    def agreement_rate(self) -> float:
        return self.match / self.total if self.total else 0.0

    @property
    def first_pass_agreement_rate(self) -> float:
        return self.first_pass_match / self.total if self.total else 0.0


@dataclass
class VerificationReport:
    generated_at: str
    sample_size: int
    total_verdicts: int
    overall_agreement_rate: float          # post-reconciliation
    overall_first_pass_agreement_rate: float
    per_field: list[PerFieldStats]
    notable_mismatches: list[dict]         # full detail, not just counts
    csv_path: str
    json_path: str


# ---------------------------------------------------------------------------
# Stratified sample selection
# ---------------------------------------------------------------------------

def select_stratified_sample(
    results: list[AppResult],
    n: int = _BUCKET_SIZE,
) -> list[AppResult]:
    """
    Select a stratified sample of up to 4×n apps from successful results.

    Buckets (each size n, backfilled from random remainder if short):
      1. Highest confidence — all required claims are "high".
      2. Lowest confidence — most required claims are "low" or null.
      3. Source-conflict — at least one claim has source_conflict=True.
      4. Random remainder.

    Parameters
    ----------
    results : list[AppResult]
        Full pipeline output (may include failed/skipped apps — those are ignored).
    n : int
        Target size per bucket.

    Returns
    -------
    list[AppResult]
        Deduplicated sample in no particular order.
    """
    successful = [r for r in results if r.status == "success" and r.claims]
    if not successful:
        logger.warning("select_stratified_sample: no successful results to sample from.")
        return []

    def _required_claims(app_result: AppResult) -> list[Claim]:
        return [c for c in app_result.claims if c.field in VERIFIABLE_FIELDS]

    def _all_high(app_result: AppResult) -> bool:
        rc = _required_claims(app_result)
        return bool(rc) and all(c.confidence == "high" for c in rc)

    def _mostly_low(app_result: AppResult) -> bool:
        rc = _required_claims(app_result)
        if not rc:
            return True
        low_or_null = sum(
            1 for c in rc
            if c.confidence == "low" or c.value is None
        )
        return low_or_null >= len(rc) // 2 + 1  # majority

    def _has_conflict(app_result: AppResult) -> bool:
        return any(c.source_conflict for c in app_result.claims)

    # Assign to primary buckets (an app can qualify for multiple; first match wins)
    bucket_high:     list[AppResult] = []
    bucket_low:      list[AppResult] = []
    bucket_conflict: list[AppResult] = []
    bucket_rest:     list[AppResult] = []

    seen: set[str] = set()

    # Priority order: high, conflict, low, rest
    for r in successful:
        if _all_high(r):
            bucket_high.append(r)
        elif _has_conflict(r):
            bucket_conflict.append(r)
        elif _mostly_low(r):
            bucket_low.append(r)
        else:
            bucket_rest.append(r)

    # Shuffle each bucket for fairness before slicing
    for b in (bucket_high, bucket_low, bucket_conflict, bucket_rest):
        random.shuffle(b)

    # Draw n from each bucket; if a bucket is short, note the deficit
    selected: list[AppResult] = []
    deficits: list[AppResult] = []

    for bucket in (bucket_high, bucket_low, bucket_conflict):
        chunk, leftover = bucket[:n], bucket[n:]
        selected.extend(chunk)
        deficits.extend(leftover)   # unused items go into the backfill pool
        if len(chunk) < n:
            logger.info(
                "Bucket has only %d / %d items — will backfill from remainder.",
                len(chunk), n,
            )

    # Random bucket — also contributes to backfill pool
    deficits.extend(bucket_rest)
    random.shuffle(deficits)

    # Backfill to hit 4×n if possible, avoiding duplicates
    selected_names = {r.app for r in selected}
    for r in deficits:
        if len(selected) >= 4 * n:
            break
        if r.app not in selected_names:
            selected.append(r)
            selected_names.add(r.app)

    logger.info(
        "select_stratified_sample: %d apps selected (target %d).",
        len(selected), 4 * n,
    )
    return selected


# ---------------------------------------------------------------------------
# Blind verifier prompt
# ---------------------------------------------------------------------------

def _build_verifier_prompt(field_name: str, app_name: str, snippets: list[EvidenceSnippet]) -> str:
    """
    Build a prompt that shows ONLY the evidence snippets — NEVER the original value.

    The verifier must independently determine the field value from raw text alone.
    """
    allowed = _FIELD_ALLOWED.get(field_name)
    if field_name == "auth_methods":
        allowed_str = (
            f"a JSON LIST containing zero or more of: {list(allowed)}\n"
            "Return an empty list [] if the text clearly describes no auth; "
            "return null if the text does not mention authentication at all."
        )
    elif allowed:
        allowed_str = f"exactly one of: {list(allowed)}"
    else:
        allowed_str = "a short string or null"

    if not snippets:
        snippets_block = "(no evidence snippets available)"
    else:
        parts = []
        for i, snip in enumerate(snippets, start=1):
            parts.append(f"[SNIPPET {i}]\nSource: {snip.source_url}\n---\n{snip.snippet}\n---")
        snippets_block = "\n\n".join(parts)

    return f"""You are an independent verification analyst.
App: {app_name}
Field to verify: {field_name}

Below are the ONLY evidence fragments available. Do NOT use any prior knowledge about this app.
Determine the value of "{field_name}" from these fragments alone.

=== EVIDENCE SNIPPETS ===
{snippets_block}
=== END EVIDENCE ===

Your answer for "{field_name}" must be {allowed_str}.

RULES:
1. Return null if the evidence is insufficient or ambiguous. Never guess.
2. Your answer must be DIRECTLY supported by the text above.
3. Do NOT consider what you might know about this app from training data.

RESPONSE FORMAT — ONLY this JSON, no markdown, no prose:
{{
  "field": "{field_name}",
  "value": <your determined value or null>,
  "confidence": <"high"|"medium"|"low">,
  "reasoning": <one sentence citing which snippet supports the value, or "insufficient evidence">
}}"""


# ---------------------------------------------------------------------------
# Agreement classification
# ---------------------------------------------------------------------------

def _classify_agreement(
    verifier_val,
    reference_val,
) -> Literal["match", "verifier_also_unsure", "mismatch"]:
    """
    Classify the agreement between verifier and reference values.

    "match"               — values are equal (order-insensitive for lists)
    "verifier_also_unsure"— verifier returned null, reference was non-null
                            (verifier independently found insufficient evidence)
    "mismatch"            — both non-null but different values
    """
    if _values_equal(verifier_val, reference_val):
        return "match"
    if verifier_val is None:
        return "verifier_also_unsure"
    # reference is null but verifier found something, or both non-null but differ
    return "mismatch"


# ---------------------------------------------------------------------------
# Single claim verification
# ---------------------------------------------------------------------------

async def verify_claim(
    app_result: AppResult,
    claim: Claim,
    limiter: TokenBucket,
    budget: OpenRouterBudget,
) -> VerificationVerdict:
    """
    Blind verification for one (app, field) claim.

    The verifier sees ONLY the claim's evidence_snippets — never claim.value.
    The agreement diff is computed in Python afterward.

    Parameters
    ----------
    app_result : AppResult
        The full app result (used for app name only, not for leaking the value).
    claim : Claim
        The claim to verify.  Must have field in VERIFIABLE_FIELDS.
    limiter : TokenBucket
        OpenRouter rate limiter.
    budget : OpenRouterBudget
        OpenRouter daily call counter.

    Returns
    -------
    VerificationVerdict
        Contains verifier_value, agreement (post-reconciliation), and
        first_pass_agreement (pre-escalation).
    """
    app_name = app_result.app
    field_name = claim.field

    # Build prompt from evidence snippets ONLY — no claim.value
    prompt = _build_verifier_prompt(field_name, app_name, claim.evidence_snippets)

    verifier_value = None
    try:
        raw = await call_llm_json(
            role="verification",
            prompt=prompt,
            limiter=limiter,
            budget=budget,
        )
        raw_val = raw.get("value")

        # Normalise verifier's value using same rules as extract.py
        if field_name == "auth_methods":
            if isinstance(raw_val, list):
                verifier_value = [
                    v.strip().lower() for v in raw_val
                    if isinstance(v, str) and v.strip().lower() in AUTH_METHOD_VALUES
                ] or None
            elif raw_val is None:
                verifier_value = None
            else:
                verifier_value = None
        else:
            if isinstance(raw_val, str) and raw_val.strip():
                v = raw_val.strip()
                allowed = _FIELD_ALLOWED.get(field_name)
                verifier_value = v if (allowed is None or v in allowed) else None
            else:
                verifier_value = None

    except (InvalidJSONError, Exception) as exc:
        logger.warning("[%s/%s] verify_claim LLM failed: %s", app_name, field_name, exc)
        verifier_value = None

    # Classify agreement against FINAL reconciled value
    agreement = _classify_agreement(verifier_value, claim.value)

    # Classify agreement against PRE-ESCALATION value (first-pass comparison)
    first_pass_agreement = _classify_agreement(verifier_value, claim.pre_escalation_value)

    logger.debug(
        "[%s/%s] verifier=%r | original=%r | pre_esc=%r | agree=%s | fp_agree=%s",
        app_name, field_name,
        verifier_value, claim.value, claim.pre_escalation_value,
        agreement, first_pass_agreement,
    )

    return VerificationVerdict(
        app=app_name,
        field=field_name,
        original_value=claim.value,
        pre_escalation_value=claim.pre_escalation_value,
        verifier_value=verifier_value,
        agreement=agreement,
        first_pass_agreement=first_pass_agreement,
        evidence_snippets=list(claim.evidence_snippets),
    )


# ---------------------------------------------------------------------------
# Stats computation
# ---------------------------------------------------------------------------

def _compute_stats(verdicts: list[VerificationVerdict]) -> list[PerFieldStats]:
    by_field: dict[str, PerFieldStats] = {
        f: PerFieldStats(field=f) for f in VERIFIABLE_FIELDS
    }
    for v in verdicts:
        s = by_field.get(v.field)
        if s is None:
            continue
        s.total += 1
        if v.agreement == "match":
            s.match += 1
        elif v.agreement == "verifier_also_unsure":
            s.verifier_also_unsure += 1
        else:
            s.mismatch += 1
        if v.first_pass_agreement == "match":
            s.first_pass_match += 1
        else:
            s.first_pass_mismatch += 1
    return list(by_field.values())


def _overall_rate(verdicts: list[VerificationVerdict], use_first_pass: bool) -> float:
    if not verdicts:
        return 0.0
    matches = sum(
        1 for v in verdicts
        if (v.first_pass_agreement if use_first_pass else v.agreement) == "match"
    )
    return matches / len(verdicts)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def _write_csv(
    verdicts: list[VerificationVerdict],
    csv_path: Path,
) -> None:
    """
    Write a human-readable CSV checklist for manual verification pass.

    Columns: app, field, original_value, pre_escalation_value, verifier_value,
             agreement, first_pass_agreement, snippets (pipe-joined)
    """
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "app", "field",
            "original_value", "pre_escalation_value", "verifier_value",
            "agreement", "first_pass_agreement",
            "evidence_snippets",
        ])
        writer.writeheader()
        for v in sorted(verdicts, key=lambda x: (x.app, x.field)):
            snippets_text = " | ".join(
                f"[{s.source_url}] {s.snippet[:80]}" for s in v.evidence_snippets
            )
            writer.writerow({
                "app":                  v.app,
                "field":                v.field,
                "original_value":       json.dumps(v.original_value),
                "pre_escalation_value": json.dumps(v.pre_escalation_value),
                "verifier_value":       json.dumps(v.verifier_value),
                "agreement":            v.agreement,
                "first_pass_agreement": v.first_pass_agreement,
                "evidence_snippets":    snippets_text,
            })
    logger.info("CSV checklist written: %s (%d rows)", csv_path, len(verdicts))


# ---------------------------------------------------------------------------
# Full verification run
# ---------------------------------------------------------------------------

async def run_verification(
    results: list[AppResult],
    limiter: TokenBucket,
    budget: OpenRouterBudget,
    *,
    sample_n: int = _BUCKET_SIZE,
    csv_path: Path | None = None,
    json_path: Path | None = None,
) -> VerificationReport:
    """
    Run the full blind-verification stage over a stratified sample.

    Steps
    -----
    1. select_stratified_sample() — 4 buckets × sample_n apps.
    2. For every (app, field) pair in VERIFIABLE_FIELDS across the sample:
         verify_claim() — one LLM call, role="verification".
    3. Compute agreement rates:
         - post_reconciliation (verifier vs final value)
         - first_pass (verifier vs pre-escalation primary value)
       Both computed over the identical sample and verifier output.
    4. Export CSV for manual human-check pass.
    5. Write verification_report.json.

    Parameters
    ----------
    results : list[AppResult]
        Full pipeline output loaded from results.jsonl.
    limiter : TokenBucket
        OpenRouter rate limiter (shared with extraction pipeline calls).
    budget : OpenRouterBudget
        OpenRouter daily call counter.
    sample_n : int
        Apps per stratification bucket (default 5 -> 20 total target).
    csv_path : Path | None
        Destination for CSV checklist.  Defaults to config.VERIFICATION_CSV.
    json_path : Path | None
        Destination for JSON report.  Defaults to config.VERIFICATION_JSON.
    """
    if csv_path is None:
        csv_path = config.VERIFICATION_CSV
    if json_path is None:
        json_path = config.VERIFICATION_JSON

    # --- Step 1: stratified sample ---
    sample = select_stratified_sample(results, n=sample_n)
    logger.info("Verification sample: %d apps.", len(sample))

    if not sample:
        logger.warning("run_verification: empty sample — nothing to verify.")
        report = VerificationReport(
            generated_at=datetime.now(timezone.utc).isoformat(),
            sample_size=0,
            total_verdicts=0,
            overall_agreement_rate=0.0,
            overall_first_pass_agreement_rate=0.0,
            per_field=[PerFieldStats(field=f) for f in VERIFIABLE_FIELDS],
            notable_mismatches=[],
            csv_path=str(csv_path),
            json_path=str(json_path),
        )
        _write_report(report, csv_path, json_path, [])
        return report

    # --- Step 2: verify all claims in the sample ---
    tasks: list[tuple[AppResult, Claim]] = []
    for app_result in sample:
        by_field = {c.field: c for c in app_result.claims}
        for field_name in VERIFIABLE_FIELDS:
            claim = by_field.get(field_name)
            if claim is None:
                # Field missing entirely — treat as a null claim for verification
                claim = Claim(
                    field=field_name, value=None, confidence="low",
                    pre_escalation_value=None,
                )
            tasks.append((app_result, claim))

    logger.info(
        "Running %d blind verification calls (role='verification') …", len(tasks)
    )

    # Run all verifications concurrently, bounded by the shared rate limiter
    verdicts: list[VerificationVerdict] = await asyncio.gather(
        *(verify_claim(ar, cl, limiter, budget) for ar, cl in tasks)
    )

    # --- Step 3: compute stats ---
    per_field_stats = _compute_stats(verdicts)
    overall_post = _overall_rate(verdicts, use_first_pass=False)
    overall_first = _overall_rate(verdicts, use_first_pass=True)

    logger.info(
        "Verification complete: overall_post=%.1f%% overall_first_pass=%.1f%%",
        overall_post * 100, overall_first * 100,
    )

    # Collect notable mismatches — every actual disagreement, honestly reported
    notable_mismatches: list[dict] = [
        {
            "app":                  v.app,
            "field":                v.field,
            "original_value":       v.original_value,
            "pre_escalation_value": v.pre_escalation_value,
            "verifier_value":       v.verifier_value,
            "agreement":            v.agreement,
            "first_pass_agreement": v.first_pass_agreement,
            "evidence_snippets": [
                {"source_url": s.source_url, "snippet": s.snippet}
                for s in v.evidence_snippets
            ],
        }
        for v in verdicts
        if v.agreement == "mismatch"
    ]

    report = VerificationReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        sample_size=len(sample),
        total_verdicts=len(verdicts),
        overall_agreement_rate=round(overall_post, 4),
        overall_first_pass_agreement_rate=round(overall_first, 4),
        per_field=per_field_stats,
        notable_mismatches=notable_mismatches,
        csv_path=str(csv_path),
        json_path=str(json_path),
    )

    # --- Steps 4 & 5: write CSV and JSON ---
    _write_report(report, csv_path, json_path, verdicts)
    return report


def _write_report(
    report: VerificationReport,
    csv_path: Path,
    json_path: Path,
    verdicts: list[VerificationVerdict],
) -> None:
    """Write the CSV checklist and JSON report to disk."""
    _write_csv(verdicts, csv_path)

    report_dict = {
        "generated_at":                     report.generated_at,
        "sample_size":                      report.sample_size,
        "total_verdicts":                   report.total_verdicts,
        "overall_agreement_rate":           report.overall_agreement_rate,
        "overall_first_pass_agreement_rate": report.overall_first_pass_agreement_rate,
        "per_field": [
            {
                "field":                      s.field,
                "total":                      s.total,
                "match":                      s.match,
                "verifier_also_unsure":       s.verifier_also_unsure,
                "mismatch":                   s.mismatch,
                "agreement_rate":             round(s.agreement_rate, 4),
                "first_pass_match":           s.first_pass_match,
                "first_pass_mismatch":        s.first_pass_mismatch,
                "first_pass_agreement_rate":  round(s.first_pass_agreement_rate, 4),
            }
            for s in report.per_field
        ],
        # Full mismatch details — honest reporting of every disagreement
        "notable_mismatches": report.notable_mismatches,
    }

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report_dict, fh, ensure_ascii=False, indent=2)
    logger.info(
        "Verification report written: %s (%d mismatches of %d verdicts)",
        json_path, len(report.notable_mismatches), report.total_verdicts,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse, sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Run blind verification over a completed pipeline run."
    )
    parser.add_argument(
        "--results",
        required=True,
        help="Path to results.jsonl produced by orchestrator.py (required for live verification)",
    )
    parser.add_argument(
        "--sample-n", type=int, default=_BUCKET_SIZE,
        help=f"Apps per stratification bucket (default: {_BUCKET_SIZE})",
    )
    parser.add_argument(
        "--or-daily-cap", type=int, default=config.OPENROUTER_DAILY_CAP,
        help="OpenRouter daily call cap for this verification run",
    )
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"ERROR: {results_path} not found. Run orchestrator.py first.", file=sys.stderr)
        sys.exit(1)

    # Load results
    results: list[AppResult] = []
    with results_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    results.append(AppResult.from_json(line))
                except Exception as exc:
                    logger.warning("Skipping malformed line: %s", exc)

    logger.info("Loaded %d app results from %s", len(results), results_path)

    limiter = TokenBucket(rate=config.OPENROUTER_RATE_PER_MIN)
    budget  = OpenRouterBudget(daily_cap=args.or_daily_cap)

    report = asyncio.run(
        run_verification(results, limiter, budget, sample_n=args.sample_n)
    )

    print(f"\n{'=' * 65}")
    print("VERIFICATION COMPLETE")
    print(f"{'=' * 65}")
    print(f"  Sample            : {report.sample_size} apps, {report.total_verdicts} verdicts")
    print(f"  Overall (post-rec): {report.overall_agreement_rate:.1%}")
    print(f"  Overall (1st-pass): {report.overall_first_pass_agreement_rate:.1%}")
    print(f"  Notable mismatches: {len(report.notable_mismatches)}")
    print(f"  CSV               : {report.csv_path}")
    print(f"  JSON              : {report.json_path}")
    print(f"{'=' * 65}\n")


# ---------------------------------------------------------------------------
# Offline unit tests
# ---------------------------------------------------------------------------

def _run_offline_tests() -> None:
    """Run the 17 offline unit tests. No network, no LLM calls."""
    print("=" * 65)
    print("verify.py — offline unit tests")
    print("=" * 65)

    passed = failed = 0

    def check(label: str, got, expected) -> None:
        nonlocal passed, failed
        ok = got == expected
        print(f"  [{'OK  ' if ok else 'FAIL'}] {label}")
        if not ok:
            failed += 1
            print(f"         got={got!r}  expected={expected!r}")
        else:
            passed += 1

    # --- _classify_agreement ---
    print("\n[_classify_agreement]")
    check("match / scalar",            _classify_agreement("self_serve", "self_serve"),   "match")
    check("match / list order-insens", _classify_agreement(["oauth2","api_key"], ["api_key","oauth2"]), "match")
    check("match / both null",         _classify_agreement(None, None),                   "match")
    check("verifier_also_unsure",      _classify_agreement(None, "self_serve"),            "verifier_also_unsure")
    check("mismatch / scalar",         _classify_agreement("paid_plan", "self_serve"),    "mismatch")
    check("mismatch / ref null ver !=",_classify_agreement("paid_plan", None),            "mismatch")

    # --- select_stratified_sample ---
    print("\n[select_stratified_sample]")

    def _make_result(name, status="success", confs=None, conflicts=None):
        from schema import Claim, EvidenceSnippet, Decision, ExistingComposioToolkit
        confs = confs or {"access_model": "high", "api_surface_type": "high", "auth_methods": "high"}
        conflicts = conflicts or {}
        claims = [
            Claim(
                field=f, value="documented_rest" if f == "api_surface_type" else "self_serve",
                confidence=confs.get(f, "high"),
                source_conflict=conflicts.get(f, False),
                evidence_snippets=[EvidenceSnippet("https://x.com", "stub")],
            )
            for f in VERIFIABLE_FIELDS
        ]
        return AppResult(
            app=name, status=status,
            checked_at="2025-01-01T00:00:00+00:00",
            claims=claims,
            decision=Decision(verdict="BUILD_NOW"),
        )

    # 3 high-confidence, 3 conflict, 3 low-conf, 10 random
    apps = (
        [_make_result(f"high_{i}") for i in range(3)] +
        [_make_result(f"conflict_{i}", conflicts={"api_surface_type": True}) for i in range(3)] +
        [_make_result(f"low_{i}", confs={"access_model": "low", "api_surface_type": "low", "auth_methods": "low"}) for i in range(3)] +
        [_make_result(f"rand_{i}") for i in range(10)] +
        [_make_result(f"failed_{i}", status="failed") for i in range(5)]  # must be excluded
    )
    sample = select_stratified_sample(apps, n=5)
    failed_in_sample = [r for r in sample if r.status != "success"]
    check("failed apps excluded from sample", len(failed_in_sample), 0)
    check("sample <= 4*5", len(sample) <= 20, True)
    check("sample >= 1", len(sample) >= 1, True)

    # --- pre_escalation_value round-trip through schema ---
    print("\n[pre_escalation_value round-trip]")
    from schema import Claim as SchemaClaim
    c = SchemaClaim(field="access_model", value="paid_plan", confidence="high",
                    pre_escalation_value="self_serve")
    d = c.to_dict()
    check("to_dict includes pre_escalation_value", d["pre_escalation_value"], "self_serve")
    c2 = SchemaClaim.from_dict(d)
    check("from_dict restores pre_escalation_value", c2.pre_escalation_value, "self_serve")

    # --- verifier prompt doesn't disclose the original extraction result ---
    print("\n[_build_verifier_prompt blindness check]")
    from schema import EvidenceSnippet as ES
    snips = [ES("https://docs.stripe.com", "Stripe requires an API key for all requests.")]
    # Test with access_model — the original claim value would be e.g. "self_serve"
    # The allowed-enum list legitimately contains "self_serve" / "paid_plan" — that is NOT a leak.
    # What MUST NOT appear is any phrase that pre-discloses the prior extraction answer.
    prompt = _build_verifier_prompt("access_model", "Stripe", snips)
    check("prompt contains snippet text", "API key" in prompt, True)
    check("prompt does NOT pre-disclose 'original value is'",  "original value is" not in prompt, True)
    check("prompt does NOT pre-disclose 'previously extracted'", "previously extracted" not in prompt, True)
    check("prompt does NOT pre-disclose 'the claim says'", "the claim says" not in prompt, True)
    check("prompt does NOT show 'claim.value'", "claim.value" not in prompt, True)
    # Confirm enum options ARE present (the verifier needs them to select a value)
    check("prompt lists enum options (legitimate, not a leak)", "self_serve" in prompt, True)

    print(f"\n{'=' * 65}")
    print(f"Results: {passed} passed, {failed} failed out of {passed + failed} tests.")
    if not failed:
        print("All offline tests passed.")
    else:
        print("SOME TESTS FAILED.")
        raise SystemExit(1)
    print("=" * 65)


def _wants_live_verification(argv: list[str]) -> bool:
    """True when the caller explicitly supplied --results (live path)."""
    return any(a == "--results" or a.startswith("--results=") for a in argv)


if __name__ == "__main__":
    import sys

    # Dispatch:
    #   python verify.py                         -> offline unit tests only
    #   python verify.py --results results.jsonl -> live blind verification
    #
    # Bug fixed here: main() already implemented the live workflow, but this
    # block never called it — it always ran offline tests and only checked for
    # a non-functional "--live" flag, so --results was ignored.
    if _wants_live_verification(sys.argv[1:]):
        main()
    else:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(levelname)-8s %(name)s: %(message)s",
        )
        _run_offline_tests()
        print("\nTip: python verify.py --results results.jsonl  (to run live verification)")
        print("     python verify.py  (offline tests only)")

"""
analyze.py — Pure Python aggregation over results.jsonl.

INVARIANTS:
  * Zero LLM calls.
  * Zero network calls.
  * Every number is directly traceable to a field in AppResult / Decision /
    ExistingComposioToolkit / Claim — no fields are invented here.
  * If a computation requires information not in the schema, it is flagged
    inline with a NOTE rather than silently fabricated.

NOTE on call counts
-------------------
AppResult / Decision / Claim contain NO provider call counters.
Total OpenRouter and Composio call counts live in OpenRouterBudget.calls_made
and ComposioBudget.calls_made (rate_limiter.py) and are NOT serialised into
results.jsonl because they belong to the live pipeline run, not to any single
app record.  pipeline_stats therefore reports call counts only when they are
passed in explicitly (via `or_calls` / `cp_calls` kwargs) — typically read
from the orchestrator's run summary.  If not supplied, they are None.

NOTE on category cross-tab
--------------------------
`category` is stored in apps.json (ground truth) but is NOT a field on
AppResult.  To compute access_model_by_category, pass the apps dict keyed by
app name to analyze().  If omitted, the cross-tab returns {"(unknown)": ...}.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import config
from schema import AppResult, Decision

# ---------------------------------------------------------------------------
# AnalysisReport dataclass
# ---------------------------------------------------------------------------

@dataclass
class AnalysisReport:
    """
    Aggregated statistics over a completed pipeline run.

    All fields are plain Python types (str, int, float, list, dict) so the
    report builder can insert them directly into the HTML template without
    any further transformation.
    """

    # --- Coverage ---
    total_apps: int
    succeeded: int
    failed: int
    skipped_budget: int
    success_rate: float                         # succeeded / total_apps

    # --- Verdict distribution ---
    verdict_distribution: dict[str, int]        # verdict -> count
    review_reason_breakdown: dict[str, int]     # review_reason -> count (NEEDS_REVIEW only)

    # --- Headline metric ---
    shippable_gaps: list[str]                   # app names: BUILD_NOW + no toolkit
    shippable_gap_count: int

    # --- Auth methods (across all successful apps) ---
    auth_distribution: dict[str, int]           # method -> count (multi-count per app)

    # --- Access model by category (cross-tab) ---
    # { category -> { access_model_value -> count } }
    access_model_by_category: dict[str, dict[str, int]]

    # --- Most common blocker (non-BUILD_NOW) ---
    most_common_blocker: str | None             # "NEEDS_REVIEW/low_confidence_required_field" etc.

    # --- MCP coverage ---
    mcp_exists_count: int                       # apps where mcp_exists claim is True
    mcp_unknown_count: int                      # apps where mcp_exists claim is None

    # --- Confidence quality ---
    high_confidence_apps: int                   # all three required claims "high"
    low_confidence_apps: int                    # any required claim "low"
    source_conflict_count: int                  # apps with ≥1 source_conflict claim

    # --- Pipeline runtime metadata (optional — not in AppResult schema) ---
    # See module-level NOTE: these require explicit injection, None if not supplied.
    or_calls: int | None
    cp_calls: int | None


# ---------------------------------------------------------------------------
# Required field names (mirrors schema.REQUIRED_FIELDS without importing the
# tuple directly to keep this file's dependency footprint minimal)
# ---------------------------------------------------------------------------
_REQUIRED_FIELDS: tuple[str, ...] = ("access_model", "api_surface_type", "auth_methods")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _claim_value(app_result: AppResult, field_name: str):
    """Return the value of a named Claim from an AppResult, or None if absent."""
    for c in app_result.claims:
        if c.field == field_name:
            return c.value
    return None


def _claim_confidence(app_result: AppResult, field_name: str) -> str | None:
    for c in app_result.claims:
        if c.field == field_name:
            return c.confidence
    return None


def _has_source_conflict(app_result: AppResult) -> bool:
    return any(c.source_conflict for c in app_result.claims)


def _all_required_high(app_result: AppResult) -> bool:
    for fname in _REQUIRED_FIELDS:
        if _claim_confidence(app_result, fname) != "high":
            return False
    return True


def _any_required_low(app_result: AppResult) -> bool:
    for fname in _REQUIRED_FIELDS:
        conf = _claim_confidence(app_result, fname)
        if conf == "low" or conf is None:
            return True
    return False


# ---------------------------------------------------------------------------
# Core aggregation
# ---------------------------------------------------------------------------

def analyze(
    results: list[AppResult],
    *,
    apps_by_name: dict[str, dict] | None = None,
    or_calls: int | None = None,
    cp_calls: int | None = None,
) -> AnalysisReport:
    """
    Aggregate pipeline results into a ready-to-render AnalysisReport.

    Parameters
    ----------
    results : list[AppResult]
        All records from results.jsonl (all statuses).
    apps_by_name : dict[str, dict] | None
        Optional mapping of app_name -> app dict from apps.json, used to
        attach the ``category`` field for the cross-tab.  If None, all apps
        are bucketed under the ``"(unknown)"`` category.
    or_calls : int | None
        Total OpenRouter calls made during the run (from OpenRouterBudget).
        Not in AppResult — must be injected if known.
    cp_calls : int | None
        Total Composio Pro-tool calls made during the run (from ComposioBudget).
        Not in AppResult — must be injected if known.

    Returns
    -------
    AnalysisReport
        Every field directly traceable to AppResult / Decision / Claim schema.
    """
    total_apps = len(results)
    succeeded     = sum(1 for r in results if r.status == "success")
    failed        = sum(1 for r in results if r.status == "failed")
    skipped       = sum(1 for r in results if r.status == "skipped_budget")
    success_rate  = round(succeeded / total_apps, 4) if total_apps else 0.0

    successful = [r for r in results if r.status == "success"]

    # ------------------------------------------------------------------
    # Verdict distribution
    # ------------------------------------------------------------------
    verdict_counter: Counter[str] = Counter()
    review_reason_counter: Counter[str] = Counter()

    for r in successful:
        if r.decision is None:
            continue
        verdict_counter[r.decision.verdict] += 1
        if r.decision.verdict == "NEEDS_REVIEW" and r.decision.review_reason:
            review_reason_counter[r.decision.review_reason] += 1

    # Ensure all verdict keys are present in the dict (makes template logic trivial)
    _ALL_VERDICTS = ("BUILD_NOW", "BUILD_WITH_GATE", "OUTREACH", "BLOCKED_NO_API", "NEEDS_REVIEW")
    verdict_distribution = {v: verdict_counter.get(v, 0) for v in _ALL_VERDICTS}
    review_reason_breakdown = dict(review_reason_counter)

    # ------------------------------------------------------------------
    # Shippable gaps — BUILD_NOW + no existing Composio toolkit
    # ------------------------------------------------------------------
    # Traceable to: Decision.verdict + ExistingComposioToolkit.exists
    # Decision.flags already has "shippable_gap" set by decide.py; we cross-check
    # directly against the source fields for full transparency.
    shippable_gaps: list[str] = []
    for r in successful:
        if r.decision is None:
            continue
        if (
            r.decision.verdict == "BUILD_NOW"
            and r.existing_composio_toolkit is not None
            and not r.existing_composio_toolkit.exists
        ):
            shippable_gaps.append(r.app)
    shippable_gaps.sort()

    # ------------------------------------------------------------------
    # Auth method distribution
    # ------------------------------------------------------------------
    # Traceable to: Claim(field="auth_methods").value (list[str])
    auth_counter: Counter[str] = Counter()
    for r in successful:
        auth_val = _claim_value(r, "auth_methods")
        if isinstance(auth_val, list):
            for method in auth_val:
                if isinstance(method, str):
                    auth_counter[method] += 1

    auth_distribution = dict(auth_counter.most_common())

    # ------------------------------------------------------------------
    # Access model by category (cross-tab)
    # ------------------------------------------------------------------
    # category    — from apps.json (not in AppResult schema) — see module NOTE
    # access_model — from Claim(field="access_model").value
    access_by_cat: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for r in successful:
        category = "(unknown)"
        if apps_by_name and r.app in apps_by_name:
            category = apps_by_name[r.app].get("category") or "(unknown)"
        access_val = _claim_value(r, "access_model") or "(null)"
        access_by_cat[category][str(access_val)] += 1

    access_model_by_category: dict[str, dict[str, int]] = {
        cat: dict(counter.most_common())
        for cat, counter in sorted(access_by_cat.items())
    }

    # ------------------------------------------------------------------
    # Most common blocker (non-BUILD_NOW)
    # ------------------------------------------------------------------
    # Traceable to: Decision.verdict + Decision.review_reason
    blocker_counter: Counter[str] = Counter()
    for r in successful:
        if r.decision is None or r.decision.verdict == "BUILD_NOW":
            continue
        if r.decision.verdict == "NEEDS_REVIEW" and r.decision.review_reason:
            blocker_counter[f"NEEDS_REVIEW/{r.decision.review_reason}"] += 1
        else:
            blocker_counter[r.decision.verdict] += 1

    most_common_blocker = blocker_counter.most_common(1)[0][0] if blocker_counter else None

    # ------------------------------------------------------------------
    # MCP coverage
    # ------------------------------------------------------------------
    # Traceable to: Claim(field="mcp_exists").value (bool or None)
    mcp_exists_count = 0
    mcp_unknown_count = 0
    for r in successful:
        mcp_val = _claim_value(r, "mcp_exists")
        if mcp_val is True:
            mcp_exists_count += 1
        elif mcp_val is None:
            mcp_unknown_count += 1

    # ------------------------------------------------------------------
    # Confidence quality
    # ------------------------------------------------------------------
    # Traceable to: Claim.confidence for required fields
    high_conf_apps  = sum(1 for r in successful if _all_required_high(r))
    low_conf_apps   = sum(1 for r in successful if _any_required_low(r))
    conflict_apps   = sum(1 for r in successful if _has_source_conflict(r))

    return AnalysisReport(
        total_apps=total_apps,
        succeeded=succeeded,
        failed=failed,
        skipped_budget=skipped,
        success_rate=success_rate,
        verdict_distribution=verdict_distribution,
        review_reason_breakdown=review_reason_breakdown,
        shippable_gaps=shippable_gaps,
        shippable_gap_count=len(shippable_gaps),
        auth_distribution=auth_distribution,
        access_model_by_category=access_model_by_category,
        most_common_blocker=most_common_blocker,
        mcp_exists_count=mcp_exists_count,
        mcp_unknown_count=mcp_unknown_count,
        high_confidence_apps=high_conf_apps,
        low_confidence_apps=low_conf_apps,
        source_conflict_count=conflict_apps,
        or_calls=or_calls,
        cp_calls=cp_calls,
    )


# ---------------------------------------------------------------------------
# Convenience: load from JSONL and run
# ---------------------------------------------------------------------------

def analyze_from_jsonl(
    jsonl_path: Path | None = None,
    apps_json_path: Path | None = None,
    or_calls: int | None = None,
    cp_calls: int | None = None,
) -> AnalysisReport:
    """
    Load results.jsonl + apps.json (for category cross-tab) and call analyze().

    Parameters
    ----------
    jsonl_path : Path | None
        Defaults to config.RESULTS_JSONL.
    apps_json_path : Path | None
        Defaults to config.APPS_FILE.
    or_calls, cp_calls : int | None
        Provider call counts to inject (see module NOTE).
    """
    if jsonl_path is None:
        jsonl_path = config.RESULTS_JSONL
    if apps_json_path is None:
        apps_json_path = config.APPS_FILE

    results: list[AppResult] = []
    if jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    results.append(AppResult.from_json(raw))
                except Exception as exc:
                    import logging
                    logging.getLogger(__name__).warning(
                        "analyze_from_jsonl: skipping malformed line %d: %s", line_no, exc
                    )

    apps_by_name: dict[str, dict] | None = None
    if apps_json_path.exists():
        with apps_json_path.open(encoding="utf-8") as fh:
            apps_list: list[dict] = json.load(fh)
        apps_by_name = {a["name"]: a for a in apps_list if "name" in a}

    return analyze(
        results,
        apps_by_name=apps_by_name,
        or_calls=or_calls,
        cp_calls=cp_calls,
    )


def report_to_dict(report: AnalysisReport) -> dict:
    """Serialise an AnalysisReport to a plain dict (for JSON export)."""
    return {
        "total_apps":               report.total_apps,
        "succeeded":                report.succeeded,
        "failed":                   report.failed,
        "skipped_budget":           report.skipped_budget,
        "success_rate":             report.success_rate,
        "verdict_distribution":     report.verdict_distribution,
        "review_reason_breakdown":  report.review_reason_breakdown,
        "shippable_gaps":           report.shippable_gaps,
        "shippable_gap_count":      report.shippable_gap_count,
        "auth_distribution":        report.auth_distribution,
        "access_model_by_category": report.access_model_by_category,
        "most_common_blocker":      report.most_common_blocker,
        "mcp_exists_count":         report.mcp_exists_count,
        "mcp_unknown_count":        report.mcp_unknown_count,
        "high_confidence_apps":     report.high_confidence_apps,
        "low_confidence_apps":      report.low_confidence_apps,
        "source_conflict_count":    report.source_conflict_count,
        "or_calls":                 report.or_calls,
        "cp_calls":                 report.cp_calls,
    }


# ---------------------------------------------------------------------------
# Inline unit tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    def _main():
        from schema import Claim, Decision, EvidenceSnippet, ExistingComposioToolkit

        def _make_result(
            name: str,
            status: str = "success",
            verdict: str = "BUILD_NOW",
            review_reason: str | None = None,
            flags: list[str] | None = None,
            toolkit_exists: bool = True,
            auth_methods: list[str] | None = None,
            access_model: str | None = "self_serve",
            api_surface_type: str = "documented_rest",
            access_conf: str = "high",
            api_conf: str = "high",
            auth_conf: str = "high",
            source_conflict: bool = False,
            mcp_exists=None,
            error: str | None = None,
        ) -> AppResult:
            snip = EvidenceSnippet("https://docs.example.com", "stub evidence")
            claims = [
                Claim("api_surface_type", api_surface_type, api_conf, evidence_snippets=[snip]),
                Claim("access_model",     access_model,     access_conf, evidence_snippets=[snip]),
                Claim("auth_methods",     auth_methods if auth_methods is not None else ["api_key"], auth_conf,
                      source_conflict=source_conflict, evidence_snippets=[snip]),
                Claim("mcp_exists",       mcp_exists, "high" if mcp_exists is not None else "low"),
            ]
            decision = Decision(verdict=verdict, review_reason=review_reason, flags=flags or []) if status == "success" else None
            toolkit  = ExistingComposioToolkit(exists=toolkit_exists, slug="test" if toolkit_exists else None)
            return AppResult(
                app=name, status=status,
                checked_at="2025-01-01T00:00:00+00:00",
                claims=claims,
                existing_composio_toolkit=toolkit,
                decision=decision,
                error=error,
            )

        print("=" * 65)
        print("analyze.py — inline unit tests")
        print("=" * 65)

        passed = failed = 0

        def check(label, got, expected):
            nonlocal passed, failed
            ok = got == expected
            status = "OK  " if ok else "FAIL"
            print(f"  [{status}] {label}")
            if not ok:
                failed += 1
                print(f"         got={got!r}")
                print(f"         exp={expected!r}")
            else:
                passed += 1

        # ----------------------------------------------------------------
        # Build a synthetic result set
        # ----------------------------------------------------------------
        results = [
            _make_result("AppA", verdict="BUILD_NOW",       toolkit_exists=False,
                         auth_methods=["oauth2", "api_key"], mcp_exists=True),
            _make_result("AppB", verdict="BUILD_NOW",       toolkit_exists=True,
                         auth_methods=["api_key"]),
            _make_result("AppC", verdict="BUILD_WITH_GATE", access_model="paid_plan",
                         toolkit_exists=True, auth_methods=["oauth2"]),
            _make_result("AppD", verdict="OUTREACH",        access_model="admin_approval",
                         toolkit_exists=False, auth_methods=["other"]),
            _make_result("AppE", verdict="NEEDS_REVIEW",    review_reason="low_confidence_required_field",
                         access_conf="low", auth_methods=["api_key"], mcp_exists=None),
            _make_result("AppF", verdict="BLOCKED_NO_API",  api_surface_type="confirmed_absent",
                         access_model=None, auth_methods=[], mcp_exists=False, source_conflict=True),
            _make_result("AppG", status="failed", error="timeout"),
            _make_result("AppH", status="skipped_budget"),
        ]

        apps_by_name = {
            "AppA": {"name": "AppA", "category": "Finance"},
            "AppB": {"name": "AppB", "category": "Finance"},
            "AppC": {"name": "AppC", "category": "Productivity"},
            "AppD": {"name": "AppD", "category": "Finance"},
            "AppE": {"name": "AppE", "category": "Productivity"},
            "AppF": {"name": "AppF", "category": "Productivity"},
        }

        report = analyze(results, apps_by_name=apps_by_name, or_calls=42, cp_calls=110)

        print("\n[Coverage]")
        check("total_apps",      report.total_apps,   8)
        check("succeeded",       report.succeeded,    6)
        check("failed",          report.failed,       1)
        check("skipped_budget",  report.skipped_budget, 1)
        check("success_rate",    report.success_rate, round(6/8, 4))

        print("\n[Verdict distribution]")
        check("BUILD_NOW",       report.verdict_distribution["BUILD_NOW"],       2)
        check("BUILD_WITH_GATE", report.verdict_distribution["BUILD_WITH_GATE"], 1)
        check("OUTREACH",        report.verdict_distribution["OUTREACH"],        1)
        check("BLOCKED_NO_API",  report.verdict_distribution["BLOCKED_NO_API"],  1)
        check("NEEDS_REVIEW",    report.verdict_distribution["NEEDS_REVIEW"],    1)

        print("\n[Review reason breakdown]")
        check("low_confidence_required_field", 
              report.review_reason_breakdown.get("low_confidence_required_field"), 1)

        print("\n[Shippable gaps]")
        check("shippable_gaps",       report.shippable_gaps,       ["AppA"])
        check("shippable_gap_count",  report.shippable_gap_count,  1)

        print("\n[Auth distribution]")
        # AppA: oauth2+api_key, AppB: api_key, AppC: oauth2, AppD: other, AppE: api_key, AppF: (null list)
        # api_key appears in AppA, AppB, AppE = 3; oauth2 in AppA, AppC = 2; other in AppD = 1
        check("auth api_key count",  report.auth_distribution.get("api_key"),  3)
        check("auth oauth2 count",   report.auth_distribution.get("oauth2"),   2)
        check("auth other count",    report.auth_distribution.get("other"),    1)

        print("\n[Access model by category]")
        finance_tab = report.access_model_by_category.get("Finance", {})
        prod_tab    = report.access_model_by_category.get("Productivity", {})
        check("Finance self_serve=2",       finance_tab.get("self_serve"),      2)  # AppA, AppB
        check("Finance admin_approval=1",   finance_tab.get("admin_approval"),  1)  # AppD
        check("Productivity paid_plan=1",   prod_tab.get("paid_plan"),          1)  # AppC
        check("(null) counts in Productivity", "(null)" in prod_tab or prod_tab.get("(null)") is not None or
              any(k in prod_tab for k in ["(null)", None, "None"]), True)

        print("\n[Most common blocker]")
        # Non-BUILD_NOW: BUILD_WITH_GATE(1), OUTREACH(1), BLOCKED_NO_API(1), NEEDS_REVIEW/low_conf(1)
        # All equal frequency — Counter picks first insertion; any of the 4 is valid
        check("most_common_blocker is not None", report.most_common_blocker is not None, True)

        print("\n[MCP coverage]")
        check("mcp_exists_count",   report.mcp_exists_count,   1)   # AppA
        check("mcp_unknown_count",  report.mcp_unknown_count,  4)   # AppB,C,D,F (value=None)

        print("\n[Confidence quality]")
        # high: AppA,AppB,AppC,AppD,AppB,AppF — AppE is low_conf on access+auth, AppF has None access
        # All-high required claims: AppA(high/high/high), AppB, AppC, AppD — not AppE(low), not AppF(None)
        check("high_confidence_apps >= 1", report.high_confidence_apps >= 1, True)
        check("low_confidence_apps >= 1",  report.low_confidence_apps  >= 1, True)
        check("source_conflict_count == 1", report.source_conflict_count, 1)  # AppF

        print("\n[Call counts injected]")
        check("or_calls",  report.or_calls,  42)
        check("cp_calls",  report.cp_calls,  110)

        print("\n[report_to_dict serialises cleanly]")
        d = report_to_dict(report)
        check("dict has shippable_gap_count", "shippable_gap_count" in d, True)
        check("dict has verdict_distribution", isinstance(d["verdict_distribution"], dict), True)
        check("JSON serialisable", bool(json.dumps(d)), True)

        print(f"\n{'=' * 65}")
        print(f"Results: {passed} passed, {failed} failed out of {passed + failed} tests.")
        if not failed:
            print("All tests passed.")
        else:
            print("SOME TESTS FAILED.")
        print("=" * 65)

    _main()

"""
orchestrator.py — Async pipeline loop wiring every prior module together.

Entry point:
    python orchestrator.py --apps apps.json [--limit N]

Execution order per run:
    1.  Config validation (config.py — raises at import if env vars missing)
    2.  fetch_toolkit_catalog()  — once, before the per-app loop
    3.  verify_model_availability()  — fail loud if pinned models are offline
    4.  ComposioBudget.sync_from_api()  — live quota, never hardcoded
    5.  Resume filter  — skip apps already in results.jsonl
    6.  asyncio.gather() with Semaphore(APP_CONCURRENCY) over all remaining apps
    7.  Per-app: discover -> extract -> decide -> validate -> write JSONL
    8.  Final summary + results.json array dump
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import config
from decide import evaluate_app
from discover import Source, discover, discover_mcp, escalation_discover
from extract import run_extraction_pipeline
from llm import ModelCollisionError, ModelUnavailableError, verify_model_availability
from rate_limiter import BudgetExceeded, ComposioBudget, OpenRouterBudget, TokenBucket
from schema import AppResult, Decision
from toolkit_catalog import ToolkitCatalog, fetch_toolkit_catalog, lookup

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# JSONL I/O helpers
# ---------------------------------------------------------------------------

# Lock ensures concurrent coroutines cannot interleave partial writes.
_jsonl_lock = asyncio.Lock()


async def _append_jsonl(path: Path, result: AppResult) -> None:
    """Append one AppResult as a single JSON line.  Thread-safe under asyncio."""
    line = result.to_json() + "\n"
    async with _jsonl_lock:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)


def _load_processed_names(path: Path) -> set[str]:
    """Return the set of app names already written to results.jsonl."""
    if not path.exists():
        return set()
    names: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                name = obj.get("app", "")
                if name:
                    names.add(name)
            except json.JSONDecodeError:
                logger.warning("results.jsonl line %d is malformed — skipping.", line_no)
    return names


def _dump_results_json(jsonl_path: Path, json_path: Path) -> int:
    """
    Read results.jsonl and write results.json as a proper JSON array.

    Returns the number of records written.
    Both formats are required by the assignment — JSONL for streaming/resume,
    JSON array for the report builder and agent-consumable access.
    """
    records: list[dict] = []
    if jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if raw:
                    try:
                        records.append(json.loads(raw))
                    except json.JSONDecodeError:
                        pass
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)
    return len(records)


# ---------------------------------------------------------------------------
# Single-app runner
# ---------------------------------------------------------------------------

async def _run_single_app(
    app: dict,
    toolkit_catalog: ToolkitCatalog,
    limiter: TokenBucket,
    or_budget: OpenRouterBudget,
    cp_budget: ComposioBudget,
    composio_client,
) -> AppResult:
    """
    Full pipeline for one app: discover -> extract -> decide -> validate.

    BudgetExceeded propagates up to process_app() where it sets the stop_flag.
    All other exceptions are caught by process_app() and produce status="failed".
    """
    app_name = app["name"]
    logger.info("[%s] Starting.", app_name)

    # --- Discovery ---
    sources: list[Source] = await discover(app, composio_client, cp_budget)
    mcp_sources: list[Source] = await discover_mcp(app, composio_client, cp_budget)
    logger.info(
        "[%s] Discovery complete: %d primary source(s), %d MCP source(s).",
        app_name, len(sources), len(mcp_sources),
    )

    # --- Extraction (includes escalation and MCP claim) ---
    # Inject escalation_discover as a lambda that closes over app/client/budget
    # so run_extraction_pipeline stays decoupled from discover.py's internals.
    async def _esc_fn(missing_fields: list[str]) -> list[Source]:
        return await escalation_discover(app, missing_fields, composio_client, cp_budget)

    claims = await run_extraction_pipeline(
        app=app,
        sources=sources,
        mcp_sources=mcp_sources,
        limiter=limiter,
        budget=or_budget,
        discover_escalation_fn=_esc_fn,
    )

    # --- Toolkit catalog lookup (called once, reused for both decide and result) ---
    toolkit_result = lookup(app_name, toolkit_catalog)

    # --- Decision (pure Python, no I/O) ---
    decision: Decision = evaluate_app(claims, toolkit_result)

    # --- Build result and validate ---
    result = AppResult(
        app=app_name,
        status="success",
        checked_at=datetime.now(timezone.utc).isoformat(),
        claims=claims,
        existing_composio_toolkit=toolkit_result,
        decision=decision,
    )

    # validate() enforces schema invariants:
    #   - decision only set when status=="success" (always true here)
    #   - non-null claim values must have ≥1 evidence snippet
    # If validation fails, surface it as a failed app rather than silent corruption.
    result.validate()

    logger.info(
        "[%s] Done: verdict=%s flags=%s toolkit_exists=%s.",
        app_name, decision.verdict, decision.flags, toolkit_result.exists,
    )
    return result


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

async def run_pipeline(apps: list[dict], *, resume: bool = True) -> dict:
    """
    Async pipeline loop: orchestrates discovery, extraction, decision, and I/O
    for every app in `apps`.

    Parameters
    ----------
    apps : list[dict]
        Full list of app records from apps.json (after optional --limit slicing).
    resume : bool
        If True, skip apps whose names are already in results.jsonl.

    Returns
    -------
    dict
        Summary statistics for the run.
    """
    jsonl_path = config.RESULTS_JSONL
    json_path  = config.RESULTS_JSON

    # ------------------------------------------------------------------
    # Step 1: Composio client
    # ------------------------------------------------------------------
    from composio import Composio  # deferred to avoid slow import at module level
    composio_client = Composio(api_key=config.COMPOSIO_API_KEY)
    logger.info("Composio client initialised.")

    # ------------------------------------------------------------------
    # Step 2: Toolkit catalog — fetched ONCE before the per-app loop
    # ------------------------------------------------------------------
    logger.info("Fetching toolkit catalog …")
    toolkit_catalog: ToolkitCatalog = await fetch_toolkit_catalog(
        composio_client, max_age_hours=12.0
    )
    logger.info("Toolkit catalog ready: %d entries.", toolkit_catalog.total_count)

    # ------------------------------------------------------------------
    # Step 3: Model availability — fail loud at startup
    # ------------------------------------------------------------------
    logger.info("Verifying OpenRouter free-tier model availability …")
    try:
        resolved_models = await verify_model_availability(config.MODELS)
    except (ModelUnavailableError, ModelCollisionError) as exc:
        # Re-raise with a clear startup banner so it's unmissable in logs
        print(f"\n{'!' * 70}", file=sys.stderr)
        print(f"PIPELINE STARTUP FAILURE:\n{exc}", file=sys.stderr)
        print(f"{'!' * 70}\n", file=sys.stderr)
        raise

    for role, mid in resolved_models.items():
        configured_primary = config.MODELS[role]["primary"]
        tier = "PRIMARY" if mid == configured_primary else "FALLBACK"
        logger.info("  [%s] %s -> %s", role.upper(), tier, mid)

    # ------------------------------------------------------------------
    # Step 4: Composio budget — live quota, never hardcoded
    # ------------------------------------------------------------------
    cp_budget = ComposioBudget()
    await cp_budget.sync_from_api(composio_client)
    logger.info("Composio budget synced: %d Pro-tool calls remaining.", cp_budget.monthly_cap)

    # ------------------------------------------------------------------
    # Step 5: OpenRouter budget + rate limiter
    # ------------------------------------------------------------------
    or_budget = OpenRouterBudget(daily_cap=config.OPENROUTER_DAILY_CAP)
    limiter   = TokenBucket(rate=config.OPENROUTER_RATE_PER_MIN)

    # ------------------------------------------------------------------
    # Step 6: Resume — filter already-processed apps
    # ------------------------------------------------------------------
    remaining_apps = list(apps)
    if resume:
        processed = _load_processed_names(jsonl_path)
        if processed:
            before = len(remaining_apps)
            remaining_apps = [a for a in remaining_apps if a["name"] not in processed]
            logger.info(
                "Resume: skipping %d already-processed app(s), %d remaining.",
                before - len(remaining_apps), len(remaining_apps),
            )

    if not remaining_apps:
        logger.info("All apps already processed. Nothing to do.")
        n = _dump_results_json(jsonl_path, json_path)
        return {"total": n, "succeeded": n, "failed": 0, "skipped_budget": 0,
                "or_calls": or_budget.calls_made, "cp_calls": cp_budget.calls_made}

    # ------------------------------------------------------------------
    # Step 7: Concurrency controls
    # ------------------------------------------------------------------
    semaphore  = asyncio.Semaphore(config.APP_CONCURRENCY)
    stop_flag  = asyncio.Event()   # set on BudgetExceeded; stops NEW apps

    # Counters (mutated only from coroutines, but asyncio is single-threaded)
    stats: dict[str, int] = {"succeeded": 0, "failed": 0, "skipped_budget": 0}

    # ------------------------------------------------------------------
    # Step 8: Per-app coroutine
    # ------------------------------------------------------------------

    async def process_app(app: dict) -> AppResult:
        app_name = app["name"]
        now_iso  = datetime.now(timezone.utc).isoformat()

        # Check stop_flag BEFORE acquiring the semaphore so we don't queue
        # behind in-flight apps when the budget is already known to be gone.
        if stop_flag.is_set():
            result = AppResult(
                app=app_name,
                status="skipped_budget",
                checked_at=now_iso,
            )
            await _append_jsonl(jsonl_path, result)
            stats["skipped_budget"] += 1
            logger.info("[%s] Skipped (budget exhausted before start).", app_name)
            return result

        async with semaphore:
            # Re-check after acquiring the semaphore — another coroutine may
            # have set the flag while this one was waiting.
            if stop_flag.is_set():
                result = AppResult(
                    app=app_name,
                    status="skipped_budget",
                    checked_at=now_iso,
                )
                await _append_jsonl(jsonl_path, result)
                stats["skipped_budget"] += 1
                return result

            try:
                result = await asyncio.wait_for(
                    _run_single_app(
                        app, toolkit_catalog,
                        limiter, or_budget, cp_budget,
                        composio_client,
                    ),
                    timeout=config.PER_APP_TIMEOUT_SECONDS,
                )
                stats["succeeded"] += 1

            except BudgetExceeded as exc:
                # Either provider budget exhausted — stop new apps, but let
                # currently in-flight apps (held by the semaphore) finish.
                stop_flag.set()
                logger.warning(
                    "[%s] BudgetExceeded -> stop_flag set. %s", app_name, exc
                )
                result = AppResult(
                    app=app_name,
                    status="skipped_budget",
                    checked_at=datetime.now(timezone.utc).isoformat(),
                )
                stats["skipped_budget"] += 1

            except Exception as exc:
                # Per-app isolation: one bad app must not crash the whole run.
                tb = traceback.format_exc()
                logger.error("[%s] FAILED: %s\n%s", app_name, exc, tb)
                result = AppResult(
                    app=app_name,
                    status="failed",
                    checked_at=datetime.now(timezone.utc).isoformat(),
                    error=f"{type(exc).__name__}: {exc}",
                )
                stats["failed"] += 1

        # Write immediately — outside the semaphore so the lock doesn't block
        # the next app from starting while we flush.
        await _append_jsonl(jsonl_path, result)
        return result

    # ------------------------------------------------------------------
    # Step 9: Run all apps concurrently (bounded by semaphore)
    # ------------------------------------------------------------------
    logger.info(
        "Starting pipeline: %d apps, concurrency=%d, timeout=%ds/app.",
        len(remaining_apps), config.APP_CONCURRENCY, config.PER_APP_TIMEOUT_SECONDS,
    )
    await asyncio.gather(*(process_app(a) for a in remaining_apps))

    # ------------------------------------------------------------------
    # Step 10: Summary
    # ------------------------------------------------------------------
    total_processed = stats["succeeded"] + stats["failed"] + stats["skipped_budget"]
    print("\n" + "=" * 65)
    print("PIPELINE COMPLETE")
    print("=" * 65)
    print(f"  Apps processed      : {total_processed} / {len(remaining_apps)}")
    print(f"  Succeeded           : {stats['succeeded']}")
    print(f"  Failed              : {stats['failed']}")
    print(f"  Skipped (budget)    : {stats['skipped_budget']}")
    print(f"  {config.LLM_PROVIDER.upper():19s} calls : {or_budget.calls_made} / {config.LLM_DAILY_CALL_BUDGET}")
    print(f"  Composio calls      : {cp_budget.calls_made} / {cp_budget.monthly_cap}")
    print("=" * 65)

    # ------------------------------------------------------------------
    # Step 11: Dump results.json array
    # ------------------------------------------------------------------
    n_written = _dump_results_json(jsonl_path, json_path)
    logger.info("results.json written: %d total records.", n_written)
    print(f"  results.json        : {n_written} records -> {json_path}")
    print("=" * 65 + "\n")

    return {
        "total":          total_processed,
        "succeeded":      stats["succeeded"],
        "failed":         stats["failed"],
        "skipped_budget": stats["skipped_budget"],
        "or_calls":       or_budget.calls_made,
        "cp_calls":       cp_budget.calls_made,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="orchestrator",
        description="composio-100-research: run the SaaS API research pipeline.",
    )
    parser.add_argument(
        "--apps",
        default=str(config.APPS_FILE),
        help=f"Path to apps JSON array (default: {config.APPS_FILE})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Run only the first N apps (pilot mode). Does not modify apps.json.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        default=False,
        help="Ignore existing results.jsonl and re-process all apps.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser.parse_args(argv)


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    # Quiet down noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("composio").setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    _setup_logging(args.log_level)

    # Load apps
    apps_path = Path(args.apps)
    if not apps_path.exists():
        print(f"ERROR: apps file not found: {apps_path}", file=sys.stderr)
        sys.exit(1)

    with apps_path.open(encoding="utf-8") as fh:
        apps: list[dict] = json.load(fh)

    if not isinstance(apps, list) or not apps:
        print(f"ERROR: {apps_path} must be a non-empty JSON array.", file=sys.stderr)
        sys.exit(1)

    # Apply optional limit (pilot mode)
    if args.limit is not None:
        if args.limit < 1:
            print("ERROR: --limit must be >= 1.", file=sys.stderr)
            sys.exit(1)
        apps = apps[: args.limit]
        logger.info("Pilot mode: limited to first %d app(s).", args.limit)

    resume = not args.no_resume

    print(f"\n{'=' * 65}")
    print("composio-100-research — SaaS AI-Toolkit Research Pipeline")
    print(f"{'=' * 65}")
    print(f"  Apps file    : {apps_path} ({len(apps)} apps to process)")
    print(f"  Resume mode  : {resume}")
    print(f"  Concurrency  : {config.APP_CONCURRENCY} apps in parallel")
    print(f"  App timeout  : {config.PER_APP_TIMEOUT_SECONDS}s")
    print(f"  Results JSONL: {config.RESULTS_JSONL}")
    print(f"  Results JSON : {config.RESULTS_JSON}")
    print(f"{'=' * 65}\n")

    try:
        asyncio.run(run_pipeline(apps, resume=resume))
    except (ModelUnavailableError, ModelCollisionError):
        # Already printed a banner in run_pipeline — just exit cleanly.
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Partial results saved to results.jsonl.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()

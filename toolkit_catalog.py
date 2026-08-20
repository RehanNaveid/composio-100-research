"""
toolkit_catalog.py — Ground-truth lookup for existing Composio toolkits.

Key design invariants:
  • This is a DIRECT API read — never an LLM call, never LLM-influenced.
  • Fetched ONCE per pipeline run before the per-app loop starts.
  • Pagination is FULL: every page is consumed until next_cursor is None.
    A truncated fetch silently corrupts shippable-gap analysis downstream,
    so suspiciously short results are flagged loudly.
  • Results are cached to toolkit_catalog_cache.json with a timestamp;
    a fresh cache is reused within the same debugging session.
  • toolkit_catalog.list() is a standard Composio call, NOT a Pro-tool call,
    so it does NOT touch ComposioBudget.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import config
from schema import ExistingComposioToolkit

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Page size for pagination — large enough to minimise round trips but well
# within any reasonable per-request limit.
_PAGE_LIMIT: int = 100

# A catalog returned with fewer entries than this triggers a loud warning.
# Composio had 1,326 toolkits as of 2026-08-20; 500 is a very conservative floor.
_SUSPICIOUS_COUNT_THRESHOLD: int = 500

# Cache file lives next to this module.
_CACHE_FILE: Path = config.BASE_DIR / "toolkit_catalog_cache.json"

# ---------------------------------------------------------------------------
# Internal types
# ---------------------------------------------------------------------------

class _NormalisedEntry(NamedTuple):
    """A single normalised entry in the lookup index."""
    slug: str           # original slug from API
    name: str           # original name from API
    tool_count: int
    normalised_key: str # the key we match against (lowercase, stripped)


# A ToolkitCatalog is a named container so callers can pass it around
# without knowing its internal structure.
class ToolkitCatalog(NamedTuple):
    """
    Immutable catalog snapshot.

    Attributes
    ----------
    entries : list[_NormalisedEntry]
        All toolkits fetched from Composio, with normalised lookup keys.
    fetched_at : str
        ISO 8601 UTC timestamp of when the catalog was fetched.
    total_count : int
        Number of entries (== len(entries)).
    """
    entries: list[_NormalisedEntry]
    fetched_at: str
    total_count: int


# ---------------------------------------------------------------------------
# Name normalisation helpers
# ---------------------------------------------------------------------------

# Common suffixes that appear in app names but NOT in Composio slugs.
_STRIP_SUFFIXES: tuple[str, ...] = (
    " api", " sdk", " platform", " cloud", " suite", " app", " apps",
    " service", " services", " inc", " llc", " ltd",
)

# Characters to collapse when building normalised keys.
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _normalise(name: str) -> str:
    """
    Convert an app name or slug to a normalised lookup key.

    Steps:
      1. Lowercase + strip outer whitespace.
      2. Remove common marketing suffixes.
      3. Collapse all non-alphanumeric characters to a single space.
      4. Strip again.

    Examples
    --------
    "Zoho CRM"            → "zoho crm"
    "zoho_crm"            → "zoho crm"
    "monday.com"          → "monday com"   (then matched via similarity)
    "GoHighLevel"         → "gohighlevel"
    "WhatsApp Business"   → "whatsapp business"
    """
    s = name.strip().lower()
    for suffix in _STRIP_SUFFIXES:
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    s = _NON_ALNUM.sub(" ", s).strip()
    return s


def _build_index(entries: list[_NormalisedEntry]) -> dict[str, _NormalisedEntry]:
    """
    Build a fast exact-match dict keyed on normalised_key.

    For every entry we also insert the raw slug (normalised) so that
    "zoho_crm" and "zohocrm" both resolve to the same entry as "zoho crm".
    Later keys silently overwrite earlier ones — acceptable because
    we prefer the most-recently seen canonical entry.
    """
    index: dict[str, _NormalisedEntry] = {}
    for entry in entries:
        index[entry.normalised_key] = entry
        # Also index the slug normalised — catches slug="zohocrm" vs name="Zoho CRM"
        slug_key = _normalise(entry.slug)
        if slug_key != entry.normalised_key:
            index[slug_key] = entry
    return index


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------

def _write_cache(entries: list[_NormalisedEntry], fetched_at: str) -> None:
    """Persist the catalog to the local cache file."""
    payload = {
        "fetched_at": fetched_at,
        "entries": [
            {
                "slug": e.slug,
                "name": e.name,
                "tool_count": e.tool_count,
                "normalised_key": e.normalised_key,
            }
            for e in entries
        ],
    }
    _CACHE_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.debug("toolkit_catalog: cache written to %s (%d entries)", _CACHE_FILE, len(entries))


def _read_cache(max_age_hours: float) -> list[_NormalisedEntry] | None:
    """
    Return cached entries if the cache file exists and is fresh enough.

    Returns None if the cache is absent, malformed, or stale.
    """
    if not _CACHE_FILE.exists():
        return None
    try:
        payload = json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
        fetched_at_str = payload.get("fetched_at", "")
        fetched_at = datetime.fromisoformat(fetched_at_str)
        age_hours = (datetime.now(timezone.utc) - fetched_at).total_seconds() / 3600
        if age_hours > max_age_hours:
            logger.debug("toolkit_catalog: cache is %.1f h old (max %.1f h) — refreshing", age_hours, max_age_hours)
            return None
        entries = [
            _NormalisedEntry(
                slug=e["slug"],
                name=e["name"],
                tool_count=e["tool_count"],
                normalised_key=e["normalised_key"],
            )
            for e in payload.get("entries", [])
        ]
        if len(entries) < _SUSPICIOUS_COUNT_THRESHOLD:
            logger.warning(
                "toolkit_catalog: cached catalog has only %d entries — below suspicious "
                "threshold of %d. Cache may be corrupt; discarding and re-fetching.",
                len(entries), _SUSPICIOUS_COUNT_THRESHOLD,
            )
            return None
        logger.info(
            "toolkit_catalog: reusing cache from %s (%.1f h old, %d entries)",
            fetched_at_str, age_hours, len(entries),
        )
        return entries
    except Exception as exc:
        logger.warning("toolkit_catalog: cache read failed (%s) — will re-fetch.", exc)
        return None


# ---------------------------------------------------------------------------
# Core: paginated fetch
# ---------------------------------------------------------------------------

async def fetch_toolkit_catalog(
    composio_client,
    *,
    max_age_hours: float = 12.0,
) -> ToolkitCatalog:
    """
    Fetch the complete Composio toolkit catalog (all pages) and return a
    ``ToolkitCatalog`` ready for ``lookup()`` calls.

    Pagination
    ----------
    Uses cursor-based pagination via ``toolkits.list(cursor=..., limit=100)``.
    Iterates until ``next_cursor`` is None or an empty string.  Never relies on
    a fixed page count — the Composio catalog grows over time.

    Caching
    -------
    If a cache file younger than ``max_age_hours`` exists, it is reused without
    a network call.  Pass ``max_age_hours=0`` to force a fresh fetch.

    Warnings
    --------
    A loud warning is emitted (and logged at WARNING level) if the total number
    of fetched entries is below ``_SUSPICIOUS_COUNT_THRESHOLD`` (500).  This is
    treated as a data-quality signal, not a silent success.

    Parameters
    ----------
    composio_client
        A live ``Composio`` SDK client (already authenticated).
    max_age_hours : float
        Maximum cache age in hours before a re-fetch is forced.  Default 12 h.

    Returns
    -------
    ToolkitCatalog
        Immutable snapshot of all toolkit entries, normalised for lookup.
    """
    # --- Try cache first ---
    cached = _read_cache(max_age_hours)
    if cached is not None:
        payload = json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
        return ToolkitCatalog(
            entries=cached,
            fetched_at=payload.get("fetched_at", ""),
            total_count=len(cached),
        )

    # --- Full paginated fetch ---
    logger.info("toolkit_catalog: starting full paginated fetch from Composio API …")
    all_entries: list[_NormalisedEntry] = []
    cursor: str | None = None
    page_num = 0
    t_start = time.monotonic()

    while True:
        page_num += 1
        try:
            response = await asyncio.to_thread(
                composio_client.toolkits.list,
                limit=_PAGE_LIMIT,
                cursor=cursor,
            )
        except Exception as exc:
            raise RuntimeError(
                f"toolkit_catalog: toolkits.list() failed on page {page_num} "
                f"(cursor={cursor!r}): {exc!r}"
            ) from exc

        items = response.items or []
        logger.debug("toolkit_catalog: page %d → %d items", page_num, len(items))

        for item in items:
            slug = (getattr(item, "slug", "") or "").strip()
            name = (getattr(item, "name", "") or "").strip()
            # tools_count lives inside item.meta as a float; fall back to 0
            meta = getattr(item, "meta", None)
            raw_count = getattr(meta, "tools_count", None) if meta else None
            tool_count = int(raw_count) if isinstance(raw_count, (int, float)) else 0

            if not slug and not name:
                continue  # skip malformed entries

            all_entries.append(
                _NormalisedEntry(
                    slug=slug,
                    name=name,
                    tool_count=tool_count,
                    normalised_key=_normalise(name or slug),
                )
            )

        # Advance cursor
        next_cursor = getattr(response, "next_cursor", None)
        if not next_cursor:
            break
        cursor = next_cursor

    elapsed = time.monotonic() - t_start
    total = len(all_entries)
    fetched_at = datetime.now(timezone.utc).isoformat()

    logger.info(
        "toolkit_catalog: fetched %d entries across %d pages in %.1f s",
        total, page_num, elapsed,
    )

    # --- Loud warning for suspiciously short catalog ---
    if total < _SUSPICIOUS_COUNT_THRESHOLD:
        msg = (
            f"[TOOLKIT CATALOG WARNING] Fetched only {total} toolkits "
            f"(threshold: {_SUSPICIOUS_COUNT_THRESHOLD}).  This is suspiciously short — "
            "the Composio catalog normally has 1,000+ entries.  "
            "Downstream shippable-gap analysis may be WRONG.  "
            "Inspect the API response before proceeding."
        )
        logger.warning(msg)
        print(f"\n{'!' * 70}\n{msg}\n{'!' * 70}\n")

    # --- Persist cache ---
    try:
        _write_cache(all_entries, fetched_at)
    except Exception as exc:
        logger.warning("toolkit_catalog: cache write failed (%s) — continuing anyway.", exc)

    return ToolkitCatalog(entries=all_entries, fetched_at=fetched_at, total_count=total)


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------

def lookup(app_name: str, catalog: ToolkitCatalog) -> ExistingComposioToolkit:
    """
    Look up an app name in the catalog and return an ``ExistingComposioToolkit``.

    Strategy (in priority order)
    ----------------------------
    1. Exact normalised-key match in the pre-built index.
    2. Fuzzy match via ``difflib.SequenceMatcher`` with a similarity
       threshold of 0.82.  Only the single best-scoring candidate above
       the threshold is accepted — multiple weak candidates do NOT combine.

    Returns ``ExistingComposioToolkit(exists=False)`` if no match meets the
    threshold.  Never raises.  Never guesses below the threshold.

    Parameters
    ----------
    app_name : str
        The human-readable app name from ``apps.json`` (e.g. "Zoho CRM").
    catalog : ToolkitCatalog
        The catalog returned by ``fetch_toolkit_catalog()``.
    """
    if not catalog.entries:
        return ExistingComposioToolkit(exists=False)

    query_key = _normalise(app_name)

    # Build index on first call; cache it on the ToolkitCatalog via a module-
    # level dict keyed on the catalog's id() so we don't rebuild on every lookup.
    index = _get_or_build_index(catalog)

    # 1. Exact match
    hit = index.get(query_key)
    if hit is not None:
        return ExistingComposioToolkit(
            exists=True,
            slug=hit.slug,
            tool_count=hit.tool_count if hit.tool_count > 0 else None,
        )

    # 2. Fuzzy match
    all_keys = list(index.keys())
    best_ratio = 0.0
    best_key: str | None = None

    for key in all_keys:
        ratio = difflib.SequenceMatcher(None, query_key, key, autojunk=False).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_key = key

    _SIMILARITY_THRESHOLD = 0.82
    if best_ratio >= _SIMILARITY_THRESHOLD and best_key is not None:
        hit = index[best_key]
        logger.debug(
            "toolkit_catalog: fuzzy match '%s' → '%s' (slug=%s, ratio=%.3f)",
            app_name, hit.name, hit.slug, best_ratio,
        )
        return ExistingComposioToolkit(
            exists=True,
            slug=hit.slug,
            tool_count=hit.tool_count if hit.tool_count > 0 else None,
        )

    logger.debug(
        "toolkit_catalog: no match for '%s' (best fuzzy ratio=%.3f, threshold=%.2f)",
        app_name, best_ratio, _SIMILARITY_THRESHOLD,
    )
    return ExistingComposioToolkit(exists=False)


# ---------------------------------------------------------------------------
# Index cache (module-level, keyed by catalog object identity)
# ---------------------------------------------------------------------------

_INDEX_CACHE: dict[int, dict[str, _NormalisedEntry]] = {}


def _get_or_build_index(catalog: ToolkitCatalog) -> dict[str, _NormalisedEntry]:
    """Return (or lazily build and cache) the normalised lookup index."""
    cid = id(catalog)
    if cid not in _INDEX_CACHE:
        _INDEX_CACHE[cid] = _build_index(catalog.entries)
    return _INDEX_CACHE[cid]


# ---------------------------------------------------------------------------
# __main__: smoke test (no network calls by default — uses offline probe)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio as _asyncio

    async def _smoke() -> None:
        print("=" * 65)
        print("toolkit_catalog.py — smoke test")
        print("=" * 65)

        # --- Normalisation unit tests ---
        print("\n[Normalisation checks]")
        cases = [
            ("Zoho CRM",              "zoho crm"),
            ("zoho_crm",              "zoho crm"),
            ("zohocrm",               "zohocrm"),
            ("GoHighLevel",           "gohighlevel"),
            ("WhatsApp Business",     "whatsapp business"),
            ("monday.com",            "monday com"),
            ("Salesforce Commerce Cloud", "salesforce commerce"),
            ("GitHub",                "github"),
            ("Lark (Larksuite)",      "lark larksuite"),
        ]
        all_ok = True
        for name, expected in cases:
            got = _normalise(name)
            status = "OK" if got == expected else "FAIL"
            if status == "FAIL":
                all_ok = False
            print(f"  [{status}] _normalise({name!r:35s}) = {got!r}  (expected {expected!r})")
        if not all_ok:
            print("  One or more normalisation cases differ from expectations — review _STRIP_SUFFIXES.")

        # --- Build a synthetic catalog and test lookup ---
        print("\n[Lookup checks — synthetic catalog, no network]")
        fake_entries = [
            _NormalisedEntry("stripe",      "Stripe",           52, _normalise("Stripe")),
            _NormalisedEntry("github",      "GitHub",           64, _normalise("GitHub")),
            _NormalisedEntry("zoho",        "Zoho CRM",         30, _normalise("Zoho CRM")),
            _NormalisedEntry("slack",       "Slack",            65, _normalise("Slack")),
            _NormalisedEntry("monday",      "monday.com",       34, _normalise("monday.com")),
            _NormalisedEntry("highlevel",   "GoHighLevel",      32, _normalise("GoHighLevel")),
            _NormalisedEntry("whatsapp",    "WhatsApp Business",16, _normalise("WhatsApp Business")),
        ]
        catalog = ToolkitCatalog(
            entries=fake_entries,
            fetched_at=datetime.now(timezone.utc).isoformat(),
            total_count=len(fake_entries),
        )

        lookup_cases = [
            ("Stripe",           True,  "stripe"),
            ("GitHub",           True,  "github"),
            ("Zoho CRM",         True,  "zoho"),
            ("slack",            True,  "slack"),
            ("monday.com",       True,  "monday"),
            ("GoHighLevel",      True,  "highlevel"),
            ("WhatsApp Business",True,  "whatsapp"),
            ("NonExistentApp9x", False, None),
            ("DealCloud",        False, None),
        ]

        for app_name, expect_exists, expect_slug in lookup_cases:
            result = lookup(app_name, catalog)
            ok = result.exists == expect_exists and (
                expect_slug is None or result.slug == expect_slug
            )
            status = "OK" if ok else "FAIL"
            print(f"  [{status}] lookup({app_name!r:25s}) -> exists={result.exists}, slug={result.slug!r}")

        # --- Suspicious-count warning test ---
        print("\n[Suspicious count warning check]")
        tiny_catalog = ToolkitCatalog(
            entries=fake_entries[:3],
            fetched_at=datetime.now(timezone.utc).isoformat(),
            total_count=3,
        )
        print(f"  tiny catalog has {tiny_catalog.total_count} entries "
              f"(threshold={_SUSPICIOUS_COUNT_THRESHOLD}) — warning would fire in fetch path")

        # --- Live fetch (only if user passes --live) ---
        import sys
        if "--live" in sys.argv:
            print("\n[Live fetch from Composio API]")
            from composio import Composio
            from dotenv import load_dotenv
            load_dotenv()
            client = Composio(api_key=config.COMPOSIO_API_KEY)
            cat = await fetch_toolkit_catalog(client, max_age_hours=0)
            print(f"  Total fetched : {cat.total_count}")
            print(f"  Fetched at    : {cat.fetched_at}")
            test_apps = ["Stripe", "Slack", "Salesforce", "Zoho CRM", "GoHighLevel",
                         "DealCloud", "Attio", "Twenty", "Gladly", "Pylon"]
            print(f"\n  Lookup results for {len(test_apps)} apps:")
            for app in test_apps:
                r = lookup(app, cat)
                print(f"    {app:25s} exists={r.exists}  slug={r.slug!r:20s}  tools={r.tool_count}")

        print("\n" + "=" * 65)
        print("Smoke test complete.")

    _asyncio.run(_smoke())

"""
discover.py — Composio-based web discovery for the composio-100-research pipeline.

This is a completely separate concurrency pool and budget from OpenRouter.
Every Composio Pro-tool call is counted against ComposioBudget BEFORE it fires.

Tool call budget per app (target):
  Primary pass   : 2 searches + up to 4 fetches = up to 6 calls
                   (2 queries × up to 2 result attempts when top hit is broken)
  MCP pass       : 1 search   + up to 2 fetches = up to 3 calls
  Escalation     : up to 2 searches + up to 4 fetches (only if needed)
  Hard per-app ceiling enforced by ComposioBudget.COMPOSIO_TARGET_CALLS_PER_APP (9).

All tool slugs used here are Pro tools (search, fetch, browserless) and every
call is recorded via composio_budget.record_and_check(1) BEFORE execution.

No LLM call occurs anywhere in this file.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

import config
from rate_limiter import BudgetExceeded, ComposioBudget

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Source dataclass (thin, discover-internal — extract.py converts to Claims)
# ---------------------------------------------------------------------------

@dataclass
class Source:
    """
    A single fetched web page with its content and provenance metadata.

    Attributes
    ----------
    url : str
        The canonical URL the content was fetched from.
    content : str
        The page text (markdown or plain text, ≤8 000 chars fed to LLM).
    tool : str
        The Composio tool slug that retrieved this content.
    query : str
        The search query that led to this URL being selected.
    is_mcp : bool
        True when this source was fetched via the MCP-specific query.
    """
    url: str
    content: str
    tool: str
    query: str
    is_mcp: bool = False


# ---------------------------------------------------------------------------
# Content-quality heuristic (no LLM)
# ---------------------------------------------------------------------------

# Scripts and loading-placeholder strings that dominate JS-heavy pages.
_JS_BOILERPLATE: tuple[str, ...] = (
    "you need to enable javascript",
    "enable javascript to run this app",
    "loading...",
    "please wait while we redirect",
    "document.getelementbyid",
    "window.onload",
    "cdn.jsdelivr.net",
    "<noscript>",
)

# Broken / gated / auth-wall stubs that look like real text by length alone.
# Bare "404" is handled separately below — it appears constantly in valid API
# reference docs (HTTP status tables), so it only rejects short stubs.
_BROKEN_PAGE_SIGNALS: tuple[str, ...] = (
    "workspace does not exist",
    "page not found",
    "sign in to continue",
    "log in to view",
    "you don't have permission",
    "there is no workspace at this url",
)

# Minimum character count below which we consider a fetch essentially empty.
_MIN_CONTENT_CHARS: int = 200

# Short stubs mentioning "404" are almost always error pages, not API docs.
_SHORT_404_MAX_CHARS: int = 800

# If the ratio of HTML tags to total length exceeds this, the page is mostly
# markup/script with very little readable text.
_MAX_TAG_RATIO: float = 0.35

# How many search hits to try per query when the top result is broken/gated.
_MAX_FETCH_ATTEMPTS_PER_QUERY: int = 2

_TAG_RE = re.compile(r"<[^>]{1,200}>")


def is_sufficient(content: str) -> bool:
    """
    Return True when the content is real prose, not JS boilerplate or a stub.

    Heuristic (no LLM):
      1. Must have at least _MIN_CONTENT_CHARS characters.
      2. Low-cased content must not contain JS-gate strings.
      3. Must not contain broken/gated-page denylist phrases.
      4. Short stubs containing "404" are rejected (long API docs mentioning
         HTTP 404 status codes are allowed).
      5. HTML-tag-to-total-length ratio must be below _MAX_TAG_RATIO.
    """
    if not content or len(content.strip()) < _MIN_CONTENT_CHARS:
        return False
    lower = content.lower()
    if any(sig in lower for sig in _JS_BOILERPLATE):
        return False
    if any(sig in lower for sig in _BROKEN_PAGE_SIGNALS):
        return False
    # Bare "404" only rejects short stubs — long API refs document 404 codes.
    if "404" in lower and len(content) < _SHORT_404_MAX_CHARS:
        return False
    tag_count = len(_TAG_RE.findall(content))
    # avg tag length ~10 chars; ratio guards against pages that are all markup
    tag_char_estimate = tag_count * 10
    if len(content) > 0 and tag_char_estimate / len(content) > _MAX_TAG_RATIO:
        return False
    return True


# ---------------------------------------------------------------------------
# Domain / query helpers
# ---------------------------------------------------------------------------

def domain_from_hint(hint_url: str) -> str:
    """
    Extract the bare domain from a hint such as "stripe.com/docs/api".

    Splits on "/" and takes the FIRST segment — the part before any path.
    This is intentional: most hints are domain+path, and the site: filter is
    most useful when applied to exactly the domain, not the full path.

    Do NOT skip the site: prefix just because the hint contains a slash —
    that was a real bug in an earlier version of this pipeline where
    "stripe.com/docs/api" would be treated as having no usable domain.

    Examples
    --------
    "stripe.com/docs/api"       -> "stripe.com"
    "stripe.com"                -> "stripe.com"
    "https://stripe.com/docs"   -> "stripe.com"  (scheme stripped via urlparse)
    ""                          -> ""
    """
    if not hint_url:
        return ""
    hint_url = hint_url.strip()
    # Strip any scheme prefix that might appear (shouldn't, but be defensive)
    if "://" in hint_url:
        parsed = urlparse(hint_url)
        domain = parsed.netloc or parsed.path.split("/")[0]
    else:
        domain = hint_url.split("/")[0]
    return domain.strip().lstrip("www.").strip()


def build_query(app: dict, base_query: str) -> str:
    """
    Append a ``site:`` filter derived from ``app["hint_url"]`` to base_query.

    If domain_from_hint returns a non-empty string, appends `` site:{domain}``.
    The site filter is appended (not prepended) so the query intent comes first
    and any length limits truncate the filter rather than the query text.
    """
    domain = domain_from_hint(app.get("hint_url", ""))
    if domain:
        return f"{base_query} site:{domain}"
    return base_query


# ---------------------------------------------------------------------------
# Composio session factory (thin wrapper — keeps discover.py self-contained)
# ---------------------------------------------------------------------------

def _make_session(composio_client, user_id: str):
    """
    Create a Composio ToolRouter session for discovery.

    Includes composio_search (for search+fetch) and browserless (best-effort
    fallback — a missing connection is caught per-call and logged, not raised).
    """
    return composio_client.create(
        user_id=user_id,
        toolkits=["composio_search", "browserless"],
    )


# ---------------------------------------------------------------------------
# Low-level tool call wrappers
# ---------------------------------------------------------------------------

async def _search(
    session,
    query: str,
    composio_budget: ComposioBudget,
) -> list[dict]:
    """
    Execute COMPOSIO_SEARCH_WEB and return the citations list.

    Records 1 Composio Pro-tool call BEFORE the request.
    Returns [] on any error (caller skips the query gracefully).
    """
    await composio_budget.record_and_check(1)
    try:
        result = await asyncio.to_thread(
            session.execute,
            tool_slug="COMPOSIO_SEARCH_WEB",
            arguments={"query": query},
        )
        data = getattr(result, "data", {}) or {}
        citations = data.get("citations") or []
        logger.debug("COMPOSIO_SEARCH_WEB query=%r -> %d citations", query, len(citations))
        return citations
    except BudgetExceeded:
        raise  # always propagate budget exceptions
    except Exception as exc:
        logger.warning("COMPOSIO_SEARCH_WEB failed for query=%r: %s", query, exc)
        return []


async def _fetch_url_content(
    session,
    url: str,
    composio_budget: ComposioBudget,
) -> str | None:
    """
    Execute COMPOSIO_SEARCH_FETCH_URL_CONTENT and return the text.

    Records 1 Composio Pro-tool call BEFORE the request.
    Returns None on any error.
    """
    await composio_budget.record_and_check(1)
    try:
        result = await asyncio.to_thread(
            session.execute,
            tool_slug="COMPOSIO_SEARCH_FETCH_URL_CONTENT",
            arguments={"url": url},
        )
        data = getattr(result, "data", {}) or {}
        results_list = data.get("results") or []
        if not results_list:
            return None
        text = results_list[0].get("text") or ""
        logger.debug(
            "COMPOSIO_SEARCH_FETCH_URL_CONTENT url=%r -> %d chars", url, len(text)
        )
        return text or None
    except BudgetExceeded:
        raise
    except Exception as exc:
        logger.warning("COMPOSIO_SEARCH_FETCH_URL_CONTENT failed for url=%r: %s", url, exc)
        return None


async def _browserless_fetch(
    session,
    url: str,
    composio_budget: ComposioBudget,
    *,
    unblock: bool = False,
) -> str | None:
    """
    Execute BROWSERLESS_FETCH_HTML_CONTENT (or BROWSERLESS_UNBLOCK_PROTECTED_CONTENT
    when ``unblock=True``) as a JS-render fallback.

    Records 1 Composio Pro-tool call BEFORE the request.
    Returns None on any error — a missing Browserless connection is expected
    for accounts that have not set it up and is logged at DEBUG, not WARNING.
    """
    tool_slug = (
        "BROWSERLESS_UNBLOCK_PROTECTED_CONTENT" if unblock
        else "BROWSERLESS_FETCH_HTML_CONTENT"
    )
    await composio_budget.record_and_check(1)
    try:
        result = await asyncio.to_thread(
            session.execute,
            tool_slug=tool_slug,
            arguments={"url": url},
        )
        data = getattr(result, "data", {}) or {}
        # Browserless returns content under various keys depending on version
        text = (
            data.get("content")
            or data.get("html")
            or data.get("text")
            or ""
        )
        logger.debug("%s url=%r -> %d chars", tool_slug, url, len(text))
        return text or None
    except BudgetExceeded:
        raise
    except Exception as exc:
        # 4302 = no active connection — not a warning, just a best-effort tool
        err_str = str(exc)
        if "4302" in err_str or "NoActiveConnection" in err_str:
            logger.debug(
                "%s: no active Browserless connection for url=%r (expected if not configured)",
                tool_slug, url,
            )
        else:
            logger.warning("%s failed for url=%r: %s", tool_slug, url, exc)
        return None


# ---------------------------------------------------------------------------
# fetch_source: COMPOSIO_SEARCH_FETCH_URL_CONTENT + Browserless fallback
# ---------------------------------------------------------------------------

# Signal strings in HTTP error text that indicate bot-blocking (Cloudflare, etc.)
_BOT_BLOCK_SIGNALS: tuple[str, ...] = (
    "403", "cloudflare", "access denied", "captcha",
    "robot", "bot detection", "blocked",
)


async def fetch_source(
    url: str,
    composio_client,
    composio_budget: ComposioBudget,
    *,
    session=None,
) -> str | None:
    """
    Fetch a URL's content, with Browserless as a JS-render fallback.

    Execution order
    ---------------
    1. Try COMPOSIO_SEARCH_FETCH_URL_CONTENT (1 Pro-call).
       If content is_sufficient() → return it.
    2. Try BROWSERLESS_FETCH_HTML_CONTENT (1 Pro-call).
       If content is_sufficient() → return it.
    3. If the plain Browserless fetch errored with a bot-block signal,
       try BROWSERLESS_UNBLOCK_PROTECTED_CONTENT (1 Pro-call).
    4. Return None if all paths fail — caller handles missing sources
       gracefully; must not fabricate content.

    The Browserless path is best-effort: if the account has no Browserless
    connection, steps 2–3 silently return None (already logged at DEBUG level
    in the low-level wrappers).

    Parameters
    ----------
    url : str
        The URL to fetch.
    composio_client
        Live Composio client (used to create a session if not passed).
    composio_budget : ComposioBudget
        Shared Composio budget tracker.
    session : optional
        If provided, reuse this session; otherwise create a temporary one.
    """
    if session is None:
        session = _make_session(composio_client, user_id="fetch-source-tmp")

    # --- Step 1: standard fetch ---
    text = await _fetch_url_content(session, url, composio_budget)
    if text and is_sufficient(text):
        return text[:8_000]  # bound to token budget

    # --- Step 2: Browserless plain fetch ---
    bl_error_hint: str | None = None
    try:
        bl_text = await _browserless_fetch(session, url, composio_budget, unblock=False)
    except BudgetExceeded:
        raise
    except Exception as exc:
        bl_error_hint = str(exc).lower()
        bl_text = None

    if bl_text and is_sufficient(bl_text):
        return bl_text[:8_000]

    # --- Step 3: Browserless unblock (only on bot-block signals) ---
    hint_text = (bl_error_hint or "") + (bl_text or "").lower()
    if any(sig in hint_text for sig in _BOT_BLOCK_SIGNALS):
        try:
            unblock_text = await _browserless_fetch(
                session, url, composio_budget, unblock=True
            )
        except BudgetExceeded:
            raise
        except Exception:
            unblock_text = None
        if unblock_text and is_sufficient(unblock_text):
            return unblock_text[:8_000]

    logger.debug("fetch_source: all paths returned insufficient content for url=%r", url)
    return None


async def _fetch_best_citation(
    citations: list[dict],
    composio_client,
    composio_budget: ComposioBudget,
    session,
    *,
    app_name: str = "",
    max_attempts: int = _MAX_FETCH_ATTEMPTS_PER_QUERY,
) -> tuple[str, str] | None:
    """
    Try up to ``max_attempts`` search hits until one yields sufficient content.

    When the top result is a broken/gated page, ``fetch_source`` returns None
    (including after Browserless retries of that same URL). Advancing to the
    next citation is what recovers — retrying Browserless on the same broken
    URL does not.
    """
    for hit in citations[:max_attempts]:
        url = (hit.get("url") or hit.get("id") or "").strip()
        if not url:
            continue
        try:
            content = await fetch_source(
                url, composio_client, composio_budget, session=session
            )
        except BudgetExceeded:
            raise
        if content:
            return url, content
        logger.debug(
            "[%s] insufficient/broken content for url=%r — trying next search result",
            app_name, url,
        )
    return None


# ---------------------------------------------------------------------------
# Primary discovery pass
# ---------------------------------------------------------------------------

async def discover(
    app: dict,
    composio_client,
    composio_budget: ComposioBudget,
) -> list[Source]:
    """
    Primary discovery pass for one app.

    Composio budget: 2 searches + up to 4 fetches = up to 6 Pro calls
    (2 queries × up to 2 result attempts each; Browserless adds more if needed).

    Queries
    -------
    1. ``"{name} API documentation" site:{domain}``
    2. ``"{name} API authentication OAuth" site:{domain}``

    For each query:
      - Execute COMPOSIO_SEARCH_WEB (1 Pro-call).
      - Try up to 2 citations until fetch_source() returns sufficient content.
      - If the top hit is broken/gated, advance to result #2 rather than giving up.

    Parameters
    ----------
    app : dict
        One entry from apps.json: {"id": ..., "name": ..., "hint_url": ...}.
    composio_client
        Live Composio client.
    composio_budget : ComposioBudget
        Shared budget tracker — all Pro-calls are recorded here.

    Returns
    -------
    list[Source]
        0–2 sources (one per query that returned fetchable content).
        An empty list means discovery found nothing usable — extract.py
        must handle this gracefully.
    """
    name = app["name"]
    session = _make_session(composio_client, user_id=f"discover-{name[:30]}")

    queries = [
        build_query(app, f"{name} API documentation"),
        build_query(app, f"{name} API authentication OAuth"),
    ]

    sources: list[Source] = []

    for query in queries:
        try:
            citations = await _search(session, query, composio_budget)
        except BudgetExceeded:
            logger.warning("[%s] ComposioBudget exhausted during discovery search.", name)
            break

        if not citations:
            logger.debug("[%s] No citations for query=%r", name, query)
            continue

        try:
            fetched = await _fetch_best_citation(
                citations, composio_client, composio_budget, session, app_name=name,
            )
        except BudgetExceeded:
            logger.warning("[%s] ComposioBudget exhausted during discovery fetch.", name)
            break

        if fetched:
            url, content = fetched
            sources.append(Source(url=url, content=content, tool="COMPOSIO_SEARCH_WEB", query=query))
        else:
            logger.debug(
                "[%s] all fetch attempts failed for query=%r (tried up to %d hits)",
                name, query, _MAX_FETCH_ATTEMPTS_PER_QUERY,
            )

    return sources


# ---------------------------------------------------------------------------
# Escalation discovery (only when required fields are still unresolved)
# ---------------------------------------------------------------------------

# Maps each required field to the most targeted search query for it.
# api_surface_type uses a REST/GraphQL-focused query so high-confidence
# "not_found" primary readings get genuinely different source material.
_ESCALATION_QUERIES: dict[str, str] = {
    "auth_methods":     "{name} authentication API key OAuth2 token",
    "access_model":     "{name} API pricing developer access self-serve",
    "api_surface_type": "{name} REST API GraphQL reference documentation",
}


async def escalation_discover(
    app: dict,
    missing_fields: list[str],
    composio_client,
    composio_budget: ComposioBudget,
) -> list[Source]:
    """
    Targeted escalation discovery for fields still unresolved after the primary pass.

    Called when extract.py reports low confidence, source_conflict, or
    api_surface_type == "not_found". Capped at 2 queries total regardless of
    how many missing_fields were passed — firing one search per missing field
    would blow the per-app budget.

    For api_surface_type the query template is
    ``"{name} REST API GraphQL reference documentation"`` — deliberately
    different from the primary auth/docs queries so the escalation model sees
    new source material.

    Parameters
    ----------
    app : dict
        App record from apps.json.
    missing_fields : list[str]
        Field names from schema.REQUIRED_FIELDS that are still unresolved.
        Only fields with a defined escalation query template are acted on.
    composio_client
        Live Composio client.
    composio_budget : ComposioBudget
        Shared budget tracker.

    Returns
    -------
    list[Source]
        0–2 additional sources for the escalation fields.
    """
    name = app["name"]
    session = _make_session(composio_client, user_id=f"escalate-{name[:30]}")

    # Only act on fields that have a defined template; cap at 2.
    actionable = [f for f in missing_fields if f in _ESCALATION_QUERIES][:2]

    if not actionable:
        logger.debug("[%s] escalation_discover: no actionable missing fields in %s", name, missing_fields)
        return []

    sources: list[Source] = []

    for field_name in actionable:
        template = _ESCALATION_QUERIES[field_name]
        query = build_query(app, template.format(name=name))

        logger.info("[%s] escalation query for field='%s': %r", name, field_name, query)

        try:
            citations = await _search(session, query, composio_budget)
        except BudgetExceeded:
            logger.warning("[%s] ComposioBudget exhausted during escalation search.", name)
            break

        if not citations:
            continue

        try:
            fetched = await _fetch_best_citation(
                citations, composio_client, composio_budget, session, app_name=name,
            )
        except BudgetExceeded:
            logger.warning("[%s] ComposioBudget exhausted during escalation fetch.", name)
            break

        if fetched:
            url, content = fetched
            sources.append(
                Source(url=url, content=content, tool="COMPOSIO_SEARCH_WEB", query=query)
            )

    return sources


# ---------------------------------------------------------------------------
# MCP discovery (always runs, separate query)
# ---------------------------------------------------------------------------

async def discover_mcp(
    app: dict,
    composio_client,
    composio_budget: ComposioBudget,
) -> list[Source]:
    """
    Dedicated MCP discovery pass.

    Always runs regardless of what the primary pass found — MCP servers
    are often announced on a separate changelog page, GitHub repo, or
    dedicated landing page that a generic API-docs query won't hit.

    Budget: 1 search + up to 2 fetch attempts = up to ~3 Pro-calls.

    Parameters
    ----------
    app : dict
        App record from apps.json.
    composio_client
        Live Composio client.
    composio_budget : ComposioBudget
        Shared budget tracker.

    Returns
    -------
    list[Source]
        0–1 MCP source.
    """
    name = app["name"]
    session = _make_session(composio_client, user_id=f"mcp-{name[:30]}")

    query = build_query(app, f"{name} MCP server model context protocol")

    try:
        citations = await _search(session, query, composio_budget)
    except BudgetExceeded:
        logger.warning("[%s] ComposioBudget exhausted before MCP search.", name)
        return []

    if not citations:
        return []

    try:
        fetched = await _fetch_best_citation(
            citations, composio_client, composio_budget, session, app_name=name,
        )
    except BudgetExceeded:
        logger.warning("[%s] ComposioBudget exhausted during MCP fetch.", name)
        return []

    if fetched:
        url, content = fetched
        return [Source(url=url, content=content, tool="COMPOSIO_SEARCH_WEB", query=query, is_mcp=True)]
    return []


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio as _asyncio
    import sys

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(levelname)-8s %(name)s: %(message)s",
    )

    # --- Offline unit tests (no network) ---
    print("=" * 65)
    print("discover.py — offline unit tests")
    print("=" * 65)

    print("\n[domain_from_hint]")
    cases = [
        ("stripe.com/docs/api",                   "stripe.com"),
        ("stripe.com",                             "stripe.com"),
        ("https://stripe.com/docs",                "stripe.com"),
        ("developers.google.com/google-ads",       "developers.google.com"),
        ("highlevel.stoplight.io",                 "highlevel.stoplight.io"),
        ("developer.vonage.com",                   "developer.vonage.com"),
        ("api.docs.dealcloud.com",                 "api.docs.dealcloud.com"),
        ("developers.facebook.com/docs/whatsapp",  "developers.facebook.com"),
        ("",                                       ""),
    ]
    all_ok = True
    for hint, expected in cases:
        got = domain_from_hint(hint)
        ok = got == expected
        if not ok:
            all_ok = False
        print(f"  [{'OK' if ok else 'FAIL'}] domain_from_hint({hint!r:45s}) = {got!r}")
    if not all_ok:
        print("  WARNING: some domain_from_hint cases failed — review the logic.")

    print("\n[build_query]")
    app_stripe = {"name": "Stripe", "hint_url": "stripe.com/docs/api"}
    app_no_hint = {"name": "Pylon", "hint_url": ""}
    print(f"  stripe  : {build_query(app_stripe, 'Stripe API documentation')!r}")
    print(f"  no-hint : {build_query(app_no_hint, 'Pylon API documentation')!r}")

    print("\n[is_sufficient]")
    suf_cases = [
        ("",                                                False),
        ("short",                                           False),
        ("You need to enable JavaScript to run this app.",  False),
        ("A" * 200,                                         True),
        ("# Stripe API\n\nStripe's API is organised around REST. " * 5, True),
        # GoHighLevel-style broken Stoplight stub
        ("Workspace does not exist\nThere is no workspace at this URL. " * 10, False),
        ("Error — Page not found. Please check the URL. " * 8, False),
        ("Please sign in to continue to the developer portal. " * 8, False),
        # Short stub with bare 404
        ("HTTP 404\nThe requested resource could not be loaded.\n" * 5, False),
        # Long API docs that mention HTTP 404 must still pass
        ("# Stripe API\n\nReturns a 404 if the charge does not exist. " * 20, True),
    ]
    for text, expected in suf_cases:
        got = is_sufficient(text)
        ok = got == expected
        print(f"  [{'OK' if ok else 'FAIL'}] is_sufficient({text[:40]!r}...) = {got} (expected {expected})")

    print("\n[_ESCALATION_QUERIES keys match REQUIRED_FIELDS]")
    from schema import REQUIRED_FIELDS
    for rf in REQUIRED_FIELDS:
        present = rf in _ESCALATION_QUERIES
        print(f"  [{'OK' if present else 'WARN'}] REQUIRED_FIELD '{rf}' has escalation query: {present}")
    print(
        f"  api_surface_type query template: {_ESCALATION_QUERIES['api_surface_type']!r}"
    )

    # --- Live test ---
    if "--live" in sys.argv:
        print("\n[Live discover test — Stripe]")

        async def _live():
            from composio import Composio
            from dotenv import load_dotenv
            load_dotenv()
            client = Composio(api_key=config.COMPOSIO_API_KEY)
            budget = ComposioBudget(monthly_cap=50)  # safety cap for test

            app = {"name": "Stripe", "id": 130, "hint_url": "stripe.com/docs/api", "category": "Finance"}

            print("  [discover] primary pass …")
            sources = await discover(app, client, budget)
            print(f"  primary sources: {len(sources)}")
            for s in sources:
                print(f"    url={s.url!r}  content_len={len(s.content)}  sufficient={is_sufficient(s.content)}")

            print("  [discover_mcp] MCP pass …")
            mcp = await discover_mcp(app, client, budget)
            print(f"  mcp sources: {len(mcp)}")
            for s in mcp:
                print(f"    url={s.url!r}  is_mcp={s.is_mcp}")

            print(f"  ComposioBudget state: {budget.state}")

        _asyncio.run(_live())

    print("\n" + "=" * 65)
    print("Smoke test complete.")

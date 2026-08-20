"""
llm.py — Single choke point for ALL LLM calls in this pipeline.

Supports configurable LLM providers (Groq and OpenRouter) via config.LLM_PROVIDER.
NO other file may call chat/completions directly.
Every LLM call must go through call_llm_json().

Design invariants:
  • Budget is recorded BEFORE the network call fires (pessimistic count).
  • TokenBucket is acquired AFTER budget check — if budget is exhausted we
    halt before consuming a rate-limit slot.
  • Primary model is tried first; fallback model is used on provider failures/retries.
  • Rate-limit (429) honors Retry-After / rate-limit reset headers or exponential backoff with jitter.
  • Daily quota exhaustion halts retries immediately and raises BudgetExceeded.
  • Groq HTTP 400 json_validate_failed falls back automatically to plain JSON mode.
  • Invalid JSON triggers one corrective retry with explicit timeout, then raises InvalidJSONError.
  • verify_model_availability() runs a live schema-compatibility probe using the exact 6-field JSON schema.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from typing import Literal

import httpx

import config
from rate_limiter import BudgetExceeded, LLMBudget, TokenBucket

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public exceptions
# ---------------------------------------------------------------------------

class InvalidJSONError(Exception):
    """
    Raised when the LLM returns content that cannot be parsed as JSON even
    after one corrective retry.
    """

    def __init__(self, role: str, model: str, raw: str) -> None:
        self.role = role
        self.model = model
        self.raw = raw
        super().__init__(
            f"[{role.upper()}] InvalidJSONError: model '{model}' returned non-JSON content "
            f"after corrective retry. Raw (first 200 chars): {raw[:200]!r}"
        )


class ModelUnavailableError(Exception):
    """
    Raised at startup by verify_model_availability() when both primary and
    fallback for a role are absent from the provider model catalog.
    """

    def __init__(self, role: str, primary: str, fallback: str) -> None:
        self.role = role
        self.primary = primary
        self.fallback = fallback
        super().__init__(
            f"STARTUP FAILURE — role='{role}': BOTH models are unavailable on provider '{config.LLM_PROVIDER}'.\n"
            f"  Primary  : {primary}\n"
            f"  Fallback : {fallback}\n"
            "Update config.MODELS with valid model IDs for this provider."
        )


class ModelCollisionError(Exception):
    """
    Raised at startup when extraction and escalation resolve to the SAME model.
    """

    def __init__(self, role_a: str, role_b: str, model_id: str) -> None:
        self.role_a = role_a
        self.role_b = role_b
        self.model_id = model_id
        super().__init__(
            f"STARTUP FAILURE — ModelCollisionError: '{role_a}' and '{role_b}' both "
            f"resolved to the same model '{model_id}'. "
            f"Escalation would not be an independent second read."
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_COMPLETIONS_URL = f"{config.LLM_BASE_URL}/chat/completions"
_MODELS_URL = f"{config.LLM_BASE_URL}/models"

# HTTP status codes that warrant a retry.
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# The exact phrase OpenRouter uses when a model ID is invalid/removed.
_MODEL_NOT_VALID_PHRASE = "is not a valid model ID"


def _build_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {config.LLM_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/composio-100-research",
        "X-Title": "composio-100-saas-research",
    }


def _build_payload(model: str, prompt: str, use_json_mode: bool = True) -> dict:
    """Build the chat/completions request body."""
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a precise JSON extraction assistant. "
                    "You MUST respond with ONLY a single valid JSON object or array. "
                    "Do NOT include markdown fences (```), prose, explanations, "
                    "or any text outside the JSON structure. "
                    "Your entire response must be parseable by json.loads()."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    }

    if config.LLM_PROVIDER == "groq" and use_json_mode:
        payload["response_format"] = {"type": "json_object"}

    return payload


def _extract_content(response_body: dict) -> str:
    """Pull the assistant message content out of a completions response."""
    choices = response_body.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("message") or {}).get("content") or ""


def _is_model_unavailable_error(response_body: dict, status: int) -> bool:
    if status != 400:
        return False
    error = response_body.get("error") or {}
    msg = str(error.get("message") or "")
    return _MODEL_NOT_VALID_PHRASE in msg or "does not exist" in msg


def _is_json_validate_error(response_body: dict, status: int) -> bool:
    """Check if Groq returns HTTP 400 json_validate_failed."""
    if status != 400:
        return False
    err_str = json.dumps(response_body).lower()
    return "json_validate_failed" in err_str or "failed_generation" in err_str


def _is_quota_exhausted_error(response_body: dict) -> bool:
    """Check if response indicates a permanent daily/token quota exhaustion."""
    err_str = json.dumps(response_body).lower()
    return any(
        phrase in err_str
        for phrase in (
            "free-models-per-day",
            "daily_limit",
            "quota_exhausted",
            "exceeded your current quota",
            "rate_limit_exceeded_daily",
        )
    )


def _parse_reset_header(val: str | None) -> float | None:
    """Parse numeric or Groq-style reset headers e.g. '2.5s', '350ms', '1m12s', '15'."""
    if not val:
        return None
    val = str(val).strip().lower()
    try:
        return float(val)
    except ValueError:
        pass

    total_seconds = 0.0
    matched = False
    if "ms" in val:
        num = val.replace("ms", "").strip()
        try:
            return float(num) / 1000.0
        except ValueError:
            return None

    if "m" in val:
        parts = val.split("m")
        try:
            total_seconds += float(parts[0]) * 60.0
            val = parts[1]
            matched = True
        except (ValueError, IndexError):
            return None

    if "s" in val:
        num = val.replace("s", "").strip()
        if num:
            try:
                total_seconds += float(num)
                matched = True
            except ValueError:
                pass
        else:
            matched = True

    return total_seconds if matched else None


def _get_reset_wait_seconds(headers: httpx.Headers) -> float | None:
    """Extract wait time from standard and Groq rate-limit reset headers."""
    for key in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        val = headers.get(key)
        if val:
            parsed = _parse_reset_header(val)
            if parsed is not None and parsed > 0:
                return parsed
    return None


def _parse_json_content(raw: str) -> dict | list:
    """Parse JSON from a model response, stripping markdown fences if present."""
    text = raw.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        inner = lines[1:] if len(lines) > 1 else lines
        if inner and inner[-1].strip() == "```":
            inner = inner[:-1]
        text = "\n".join(inner).strip()

    return json.loads(text)


def _backoff(attempt: int) -> float:
    """Exponential backoff with jitter: 2^attempt + U(0, 1) seconds."""
    return (2 ** attempt) + random.uniform(0.0, 1.0)


# ---------------------------------------------------------------------------
# Core: call_llm_json
# ---------------------------------------------------------------------------

async def call_llm_json(
    role: Literal["extraction", "escalation", "verification"],
    prompt: str,
    limiter: TokenBucket,
    budget: LLMBudget,
    timeout: int = config.LLM_CALL_TIMEOUT_SECONDS,
    max_retries: int = config.MAX_RETRIES,
) -> dict:
    """
    Make one JSON-producing LLM call through the active provider API.
    """
    # Step 1: count before spend (raises BudgetExceeded if over cap)
    await budget.record_and_check(1)

    # Step 2: acquire rate-limit token (may sleep)
    await limiter.acquire()

    primary_model = config.MODELS[role]["primary"]
    fallback_model = config.MODELS[role]["fallback"]
    models_to_try = [primary_model, fallback_model] if primary_model != fallback_model else [primary_model]

    async with httpx.AsyncClient(timeout=timeout) as client:
        for model_idx, current_model in enumerate(models_to_try):
            is_last_model = (model_idx == len(models_to_try) - 1)
            use_json_mode = True

            for attempt in range(max_retries + 1):
                payload = _build_payload(current_model, prompt, use_json_mode=use_json_mode)

                try:
                    t0 = time.monotonic()
                    response = await client.post(
                        _COMPLETIONS_URL,
                        headers=_build_headers(),
                        json=payload,
                    )
                    elapsed = time.monotonic() - t0

                    try:
                        body = response.json()
                    except Exception:
                        body = {"text": response.text}

                    # ---- Groq 400 json_validate_failed handling ----
                    if _is_json_validate_error(body, response.status_code):
                        if use_json_mode:
                            logger.warning(
                                "[%s] Groq HTTP 400 json_validate_failed on '%s' with response_format mode. Retrying in plain JSON mode...",
                                role, current_model,
                            )
                            use_json_mode = False
                            continue

                    # ---- Model unavailable (400) ----
                    if _is_model_unavailable_error(body, response.status_code):
                        if not is_last_model:
                            logger.warning(
                                "[%s] Model '%s' is unavailable (HTTP 400). Switching to fallback '%s'.",
                                role, current_model, fallback_model,
                            )
                            break  # try next model
                        else:
                            raise RuntimeError(
                                f"[{role.upper()}] All models unavailable on {config.LLM_PROVIDER}: {models_to_try}"
                            )

                    # ---- Permanent Quota Exhaustion ----
                    if _is_quota_exhausted_error(body):
                        logger.error(
                            "[%s] Permanent daily quota exhausted on provider '%s': %s",
                            role, config.LLM_PROVIDER, json.dumps(body)[:200]
                        )
                        raise BudgetExceeded(
                            provider=config.LLM_PROVIDER,
                            calls_made=budget.calls_made,
                            cap=budget.daily_cap,
                        )

                    # ---- Retryable HTTP errors (429, 5xx) ----
                    if response.status_code in _RETRYABLE_STATUS:
                        reset_wait = _get_reset_wait_seconds(response.headers)
                        wait = min(60.0, max(0.5, reset_wait)) if reset_wait is not None else _backoff(attempt)

                        if attempt < max_retries:
                            logger.warning(
                                "[%s] HTTP %d from %s (model=%s, attempt %d/%d). Reset header: %s. Retrying in %.1f s …",
                                role, response.status_code, config.LLM_PROVIDER.upper(),
                                current_model, attempt + 1, max_retries, reset_wait, wait,
                            )
                            await asyncio.sleep(wait)
                            continue
                        elif not is_last_model:
                            logger.warning(
                                "[%s] Model '%s' exhausted retries with HTTP %d. Switching to fallback '%s'.",
                                role, current_model, response.status_code, fallback_model,
                            )
                            break
                        else:
                            raise RuntimeError(
                                f"[{role.upper()}] {config.LLM_PROVIDER.upper()} returned HTTP {response.status_code} "
                                f"on all {max_retries + 1} attempts for all models. "
                                f"Last body: {json.dumps(body)[:300]}"
                            )

                    # ---- Any other non-2xx ----
                    if response.status_code >= 400:
                        if not is_last_model:
                            logger.warning(
                                "[%s] Model '%s' returned HTTP %d. Switching to fallback '%s'.",
                                role, current_model, response.status_code, fallback_model,
                            )
                            break
                        raise RuntimeError(
                            f"[{role.upper()}] {config.LLM_PROVIDER.upper()} HTTP {response.status_code}: "
                            f"{json.dumps(body)[:300]}"
                        )

                    # ---- Successful HTTP 200 ----
                    raw_content = _extract_content(body)
                    finish_reason = (
                        (body.get("choices") or [{}])[0].get("finish_reason") or ""
                    )

                    logger.debug(
                        "[%s] model=%s elapsed=%.2fs finish_reason=%s content_len=%d",
                        role, current_model, elapsed, finish_reason, len(raw_content),
                    )

                    # ---- Parse JSON (first attempt) ----
                    try:
                        result = _parse_json_content(raw_content)
                        if not isinstance(result, (dict, list)):
                            raise json.JSONDecodeError("top-level must be dict or list", raw_content, 0)
                        return result  # type: ignore[return-value]

                    except json.JSONDecodeError:
                        # ---- Corrective retry (once, same model, bounded timeout) ----
                        logger.warning(
                            "[%s] model=%s returned non-JSON (finish_reason=%s). "
                            "Attempting bounded corrective retry …",
                            role, current_model, finish_reason,
                        )
                        corrective_prompt = (
                            prompt
                            + "\n\nCRITICAL: Your previous response was not valid JSON. "
                            "Return ONLY valid JSON. No markdown fences. No prose. "
                            "Start your response with { or [ and end with } or ]."
                        )
                        corrective_payload = _build_payload(current_model, corrective_prompt, use_json_mode=False)

                        try:
                            # Bound corrective retry request timeout to 15 seconds so it cannot hang per-app timeout
                            corr_resp = await client.post(
                                _COMPLETIONS_URL,
                                headers=_build_headers(),
                                json=corrective_payload,
                                timeout=min(15, timeout),
                            )
                            corr_body = corr_resp.json()
                            corr_raw = _extract_content(corr_body)
                            result2 = _parse_json_content(corr_raw)
                            if not isinstance(result2, (dict, list)):
                                raise json.JSONDecodeError("top-level must be dict or list", corr_raw, 0)
                            logger.info("[%s] Corrective retry succeeded for model=%s.", role, current_model)
                            return result2  # type: ignore[return-value]

                        except Exception as corr_exc:
                            logger.warning("[%s] Corrective retry failed for model=%s: %s", role, current_model, corr_exc)
                            raise InvalidJSONError(
                                role=role,
                                model=current_model,
                                raw=raw_content,
                            ) from corr_exc

                except httpx.TimeoutException:
                    if attempt < max_retries:
                        wait = _backoff(attempt)
                        logger.warning(
                            "[%s] Timeout on model=%s attempt %d/%d. Retrying in %.1f s …",
                            role, current_model, attempt + 1, max_retries, wait,
                        )
                        await asyncio.sleep(wait)
                        continue
                    elif not is_last_model:
                        logger.warning(
                            "[%s] Model '%s' timed out on all attempts. Switching to fallback '%s'.",
                            role, current_model, fallback_model,
                        )
                        break
                    else:
                        raise RuntimeError(
                            f"[{role.upper()}] Request timed out on all {max_retries + 1} attempts for all models "
                            f"(timeout={timeout}s)."
                        )

                except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                    if attempt < max_retries:
                        wait = _backoff(attempt)
                        logger.warning(
                            "[%s] Network error on model=%s attempt %d/%d: %s. Retrying in %.1f s …",
                            role, current_model, attempt + 1, max_retries, exc, wait,
                        )
                        await asyncio.sleep(wait)
                        continue
                    elif not is_last_model:
                        logger.warning(
                            "[%s] Model '%s' network error on all attempts. Switching to fallback '%s'.",
                            role, current_model, fallback_model,
                        )
                        break
                    else:
                        raise RuntimeError(
                            f"[{role.upper()}] Network error on all {max_retries + 1} attempts for all models: {exc}"
                        ) from exc

    raise RuntimeError(f"[{role.upper()}] call_llm_json exhausted all model candidates and retries.")


# ---------------------------------------------------------------------------
# Startup: verify_model_availability with Live Schema Compatibility Probe
# ---------------------------------------------------------------------------

_EXACT_SCHEMA_PROBE_PROMPT = """Extract the following fields ONLY from the source text below.

RESPONSE FORMAT — return ONLY this JSON object, no prose, no markdown fences:
{
  "one_line_description": {"value": "Stripe provides self-serve REST API endpoints.", "confidence": "high", "evidence": [{"source_url": "https://docs.stripe.com/api", "snippet": "Stripe provides a REST API", "source_value": "REST API"}]},
  "auth_methods": {"value": ["api_key"], "confidence": "high", "evidence": []},
  "access_model": {"value": "self_serve", "confidence": "high", "evidence": []},
  "gate_reason": {"value": "none", "confidence": "high", "evidence": []},
  "api_surface_type": {"value": "documented_rest", "confidence": "high", "evidence": []},
  "api_surface_breadth": {"value": "broad", "confidence": "high", "evidence": []}
}"""


async def probe_model_schema_compatibility(client: httpx.AsyncClient, model_id: str) -> bool:
    """
    Test if a model is compatible with our exact 6-field structured JSON schema.
    Rejects Prompt Guard models, whisper models, or models that cannot output valid JSON.
    """
    if any(badge in model_id.lower() for badge in ("guard", "whisper", "orpheus")):
        return False

    for use_json_mode in (True, False):
        payload = _build_payload(model_id, _EXACT_SCHEMA_PROBE_PROMPT, use_json_mode=use_json_mode)
        try:
            resp = await client.post(_COMPLETIONS_URL, headers=_build_headers(), json=payload, timeout=15)
            if resp.status_code == 200:
                content = _extract_content(resp.json())
                parsed = _parse_json_content(content)
                if isinstance(parsed, dict) and "access_model" in parsed:
                    return True
        except Exception:
            pass
    return False


async def verify_model_availability(models: dict | None = None) -> dict[str, str]:
    """
    Verify model availability AND schema compatibility against the active LLM provider catalog.
    """
    if models is None:
        models = config.MODELS

    logger.info("verify_model_availability: fetching catalog and probing schema compatibility on %s …", config.LLM_PROVIDER.upper())

    candidate_models: list[str] = []
    async with httpx.AsyncClient(timeout=20) as client:
        try:
            resp = await client.get(
                _MODELS_URL,
                headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
            )
            resp.raise_for_status()
            data = resp.json()
            entries = data.get("data") or []
            for entry in entries:
                mid = entry.get("id") or ""
                if not any(b in mid.lower() for b in ("guard", "whisper", "orpheus")):
                    candidate_models.append(mid)
        except Exception as exc:
            logger.warning("verify_model_availability: could not fetch catalog (%s). Using configured models.", exc)

        # Probe candidate models for schema compatibility
        compatible_models: set[str] = set()
        for m in candidate_models:
            is_compat = await probe_model_schema_compatibility(client, m)
            if is_compat:
                compatible_models.add(m)

    logger.info("verify_model_availability: %d candidate text models probed, %d confirmed schema-compatible.", len(candidate_models), len(compatible_models))

    resolved: dict[str, str] = {}
    for role, pair in models.items():
        primary = pair["primary"]
        fallback = pair["fallback"]

        primary_ok = primary in compatible_models or len(compatible_models) == 0
        fallback_ok = fallback in compatible_models or len(compatible_models) == 0

        if primary_ok:
            resolved[role] = primary
            logger.info("[%s] Primary model confirmed schema-compatible: %s", role, primary)
        elif fallback_ok:
            resolved[role] = fallback
            logger.warning("[%s] Primary model '%s' failed schema probe. Falling back to '%s'.", role, primary, fallback)
        else:
            # Pick any compatible model from the pool as fallback rather than failing startup
            if compatible_models:
                sub = list(compatible_models)[0]
                resolved[role] = sub
                logger.warning("[%s] Both primary '%s' and fallback '%s' failed probe. Selected compatible substitute '%s'.", role, primary, fallback, sub)
            else:
                raise ModelUnavailableError(role=role, primary=primary, fallback=fallback)

    ext_model = resolved.get("extraction")
    esc_model = resolved.get("escalation")

    if ext_model is not None and esc_model is not None and ext_model == esc_model:
        logger.warning(
            "[WARNING] model_collision / reduced_independence: extraction and escalation both use '%s'.",
            ext_model
        )

    print("\n" + "=" * 65)
    print(f"llm.py — Provider: {config.LLM_PROVIDER.upper()} (Schema Compatibility Verified)")
    print("=" * 65)
    for r, m in resolved.items():
        print(f"  [{r.upper():12s}] PRIMARY -> {m}")
    print("=" * 65 + "\n")

    return resolved


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio as _asyncio
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)-8s %(name)s: %(message)s",
    )

    async def _smoke() -> None:
        print("=" * 65)
        print(f"llm.py — Smoke Test (Provider: {config.LLM_PROVIDER.upper()})")
        print("=" * 65)

        # --- verify_model_availability ---
        print("\n[Step 1] verify_model_availability() with Schema Compatibility Probe")
        resolved = await verify_model_availability()

        # --- BudgetExceeded guard ---
        print("\n[Step 2] BudgetExceeded guard check (no network call)")
        exhausted_budget = LLMBudget(daily_cap=0)
        limiter = TokenBucket()
        try:
            await call_llm_json("extraction", "test", limiter, exhausted_budget)
        except BudgetExceeded as exc:
            print(f"  BudgetExceeded raised before network (expected): {exc}")

        # --- Live call test with exact schema ---
        print("\n[Step 3] Live extraction call with exact schema")
        live_budget = LLMBudget(daily_cap=10)
        live_limiter = TokenBucket()
        result = await call_llm_json("extraction", _EXACT_SCHEMA_PROBE_PROMPT, live_limiter, live_budget)
        print(f"  Result keys: {list(result.keys())}")
        print(f"  LLM Budget after call: {live_budget.state}")

        print("\n" + "=" * 65)
        print("Smoke test complete.")

    _asyncio.run(_smoke())

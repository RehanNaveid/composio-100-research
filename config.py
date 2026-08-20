"""
Global configuration and single frozen source of truth for composio-100-research pipeline.
All constants, rate limits, model mappings, and operational thresholds are defined here.
"""

import os
from pathlib import Path
from types import MappingProxyType
from dotenv import load_dotenv

# Load environment variables from .env if present (project dir or workspace root)
_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env")
load_dotenv(_PROJECT_ROOT.parent / ".env")

# -----------------------------------------------------------------------------
# LLM Provider Selection & Credentials
# -----------------------------------------------------------------------------
LLM_PROVIDER: str = os.environ.get("LLM_PROVIDER", "groq").lower().strip()

_MISSING_VARS = []

if "COMPOSIO_API_KEY" not in os.environ or not os.environ["COMPOSIO_API_KEY"].strip():
    _MISSING_VARS.append("COMPOSIO_API_KEY")

if LLM_PROVIDER == "groq":
    if "GROQ_API_KEY" not in os.environ or not os.environ["GROQ_API_KEY"].strip():
        _MISSING_VARS.append("GROQ_API_KEY")
elif LLM_PROVIDER == "openrouter":
    if "OPENROUTER_API_KEY" not in os.environ or not os.environ["OPENROUTER_API_KEY"].strip():
        _MISSING_VARS.append("OPENROUTER_API_KEY")
else:
    raise RuntimeError(
        f"CRITICAL CONFIGURATION ERROR: Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. "
        "Supported providers are 'groq' or 'openrouter'."
    )

if _MISSING_VARS:
    raise RuntimeError(
        f"CRITICAL CONFIGURATION ERROR: Missing required environment variable(s) for provider '{LLM_PROVIDER}': "
        f"{', '.join(_MISSING_VARS)}. Please define them in your environment or .env file."
    )

COMPOSIO_API_KEY: str = os.environ["COMPOSIO_API_KEY"].strip()

# Active provider credentials
GROQ_API_KEY: str = os.environ.get("GROQ_API_KEY", "").strip()
OPENROUTER_API_KEY: str = os.environ.get("OPENROUTER_API_KEY", "").strip()

if LLM_PROVIDER == "groq":
    LLM_API_KEY: str = GROQ_API_KEY
    LLM_BASE_URL: str = "https://api.groq.com/openai/v1"
    LLM_RATE_PER_MIN: int = 30
    LLM_DAILY_CALL_BUDGET: int = 950

    # Groq-verified active model mappings
    MODELS = MappingProxyType({
        "extraction": MappingProxyType({
            "primary": "openai/gpt-oss-120b",
            "fallback": "openai/gpt-oss-20b",
        }),
        "escalation": MappingProxyType({
            "primary": "openai/gpt-oss-120b",
            "fallback": "openai/gpt-oss-20b",
        }),
        "verification": MappingProxyType({
            "primary": "openai/gpt-oss-20b",
            "fallback": "openai/gpt-oss-120b",
        }),
    })
else:  # openrouter
    LLM_API_KEY: str = OPENROUTER_API_KEY
    LLM_BASE_URL: str = "https://openrouter.ai/api/v1"
    LLM_RATE_PER_MIN: int = 15
    LLM_DAILY_CALL_BUDGET: int = 950

    MODELS = MappingProxyType({
        "extraction": MappingProxyType({
            "primary": "nvidia/nemotron-3-super-120b-a12b:free",
            "fallback": "openrouter/free",
        }),
        "escalation": MappingProxyType({
            "primary": "liquid/lfm-2.5-2.6b:free",
            "fallback": "openrouter/free",
        }),
        "verification": MappingProxyType({
            "primary": "openai/gpt-oss-20b:free",
            "fallback": "openrouter/free",
        }),
    })

# Backward compatibility aliases
OPENROUTER_RATE_PER_MIN: int = LLM_RATE_PER_MIN
OPENROUTER_DAILY_CAP: int = LLM_DAILY_CALL_BUDGET
OPENROUTER_BASE_URL: str = LLM_BASE_URL

# Composio Pro-tool target calls (target <=9 calls/app, <=900 total for 100 apps)
COMPOSIO_TARGET_CALLS_PER_APP: int = 9

# -----------------------------------------------------------------------------
# Concurrency & Execution Thresholds
# -----------------------------------------------------------------------------
APP_CONCURRENCY: int = 1
PER_APP_TIMEOUT_SECONDS: int = 180
LLM_CALL_TIMEOUT_SECONDS: int = 30
MAX_RETRIES: int = 3
VERIFICATION_SAMPLE_SIZE: int = 20

# -----------------------------------------------------------------------------
# File & Directory Paths
# -----------------------------------------------------------------------------
BASE_DIR: Path = _PROJECT_ROOT
APPS_FILE: Path = BASE_DIR / "apps.json"
RESULTS_JSONL: Path = BASE_DIR / "results.jsonl"
RESULTS_JSON: Path = BASE_DIR / "results.json"
VERIFICATION_REPORT_JSON: Path = BASE_DIR / "verification_report.json"
VERIFICATION_JSON: Path = VERIFICATION_REPORT_JSON          # alias used by verify.py
VERIFICATION_CSV: Path = BASE_DIR / "verification_checklist.csv"  # manual human-check sheet
REPORT_DIR: Path = BASE_DIR / "report"
REPORT_TEMPLATE_HTML: Path = REPORT_DIR / "template.html"
CASE_STUDY_HTML: Path = REPORT_DIR / "case_study.html"


def _mask_key(key: str) -> str:
    if not key or len(key) < 8:
        return "(unset)"
    return f"{key[:4]}...{key[-4:]}"


if __name__ == "__main__":
    print("=" * 65)
    print("COMPOSIO 100 SAAS RESEARCH PIPELINE - CONFIGURATION CHECK")
    print("=" * 65)
    print(f"Project Directory      : {BASE_DIR}")
    print(f"Apps List Path         : {APPS_FILE} (Exists: {APPS_FILE.exists()})")
    print(f"Results JSONL Path     : {RESULTS_JSONL}")
    print(f"Active LLM Provider    : {LLM_PROVIDER.upper()}")
    print(f"LLM Base URL           : {LLM_BASE_URL}")
    print(f"LLM API Key            : {_mask_key(LLM_API_KEY)}")
    print(f"Composio API Key       : {_mask_key(COMPOSIO_API_KEY)}")
    print("\n--- Model Lineages ---")
    for role, tiers in MODELS.items():
        print(f"  [{role.upper()}]")
        print(f"    Primary  : {tiers['primary']}")
        print(f"    Fallback : {tiers['fallback']}")
    print("\n--- Rate Limits & Budgets ---")
    print(f"  LLM Rate / Min         : {LLM_RATE_PER_MIN} req/min")
    print(f"  LLM Daily Safety Budget: {LLM_DAILY_CALL_BUDGET} calls/day")
    print(f"  Composio Target / App  : {COMPOSIO_TARGET_CALLS_PER_APP} calls/app")
    print("\n--- Operational Parameters ---")
    print(f"  App Concurrency        : {APP_CONCURRENCY} (Pilot value: conservative)")
    print(f"  Per-App Timeout        : {PER_APP_TIMEOUT_SECONDS}s")
    print(f"  LLM Call Timeout       : {LLM_CALL_TIMEOUT_SECONDS}s")
    print(f"  Max Retries            : {MAX_RETRIES}")
    print(f"  Verification Sample    : {VERIFICATION_SAMPLE_SIZE} apps")
    print("=" * 65)
    print("Sanity Check Passed: All configurations and credentials successfully validated.")

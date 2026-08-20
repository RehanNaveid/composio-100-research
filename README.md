# Composio 100-App SaaS Toolkit Research

> An agentic research pipeline that evaluates 100 SaaS applications for AI-agent
> toolkit buildability — and a case study in building verification loops that
> catch its own mistakes.

**Case Study:** [View the interactive research report](https://composioresearchtool.netlify.app)

---

## Executive Summary

I built an agentic pipeline that researches SaaS apps and converts scattered,
inconsistent documentation into a structured, evidence-backed answer to one
product question:

> **Which SaaS apps are practical opportunities for Composio to support as
> agent toolkits today, and what's actually blocking the rest?**

The pipeline researched **100 apps** across 10 categories and captured, per app:
category and description, auth method(s), self-serve vs. gated access, API
surface type and breadth, existing MCP availability, whether Composio already
has a toolkit for it, a deterministic buildability verdict, and the exact
evidence URL behind every claim.

### Key Results

| Metric | Result |
|---|---:|
| Apps researched | **100** |
| Successful records | **100** |
| BUILD_NOW | **51** |
| BUILD_WITH_GATE | **7** |
| OUTREACH | **7** |
| BLOCKED_NO_API | **0** |
| NEEDS_REVIEW | **35** |
| Shippable gaps (BUILD_NOW + no existing Composio toolkit) | **22** |
| Verification sample size | **20** apps / **60** verdicts |
| First-pass agreement rate (pre-escalation) | **63.3%** |
| Post-verification agreement rate (final, reconciled) | **70.0%** |

Full breakdown, evidence links, and the searchable 100-app matrix are in the
[deployed case study](https://composioresearchtool.netlify.app).

---

## Why This Approach

A 100-row spreadsheet answers *what each app's docs say*. It doesn't answer
the product question — *is this actually buildable, and by whom (engineering
vs. business development)*. The pipeline is built around that distinction:

```
Discovery → Extraction → Escalation → Reconciliation →
Deterministic Decision → Blind Verification → Pattern Analysis
```

Every stage exists to convert unstructured docs into a decision that's
**reproducible and auditable**, not just an LLM's best guess dressed up as
a table.

---

## Agent Architecture

```
                    100 SaaS Apps (apps.json)
                              │
                              ▼
                 ┌────────────────────────┐
                 │  Composio Search/Fetch  │  (COMPOSIO_SEARCH_WEB,
                 │  + Browserless fallback │   COMPOSIO_SEARCH_FETCH_URL_CONTENT,
                 │  + next-hit fallback    │   BROWSERLESS_*)
                 │  for broken/gated pages │
                 └───────────┬────────────┘
                             │
                             ▼
                 ┌────────────────────────┐
                 │  Primary Extraction     │  Groq openai/gpt-oss-120b
                 │  → atomic claims        │  (OpenRouter Nemotron optional)
                 │                         │  — null when unsure, never guesses
                 └───────────┬────────────┘
                             │
                low-confidence / source-conflicted
                 / api_surface_type == "not_found"
                             │
                             ▼
                 ┌────────────────────────┐
                 │  Escalation             │  Different model role + new
                 │  (independent re-read)  │  discovery query (REST/GraphQL
                 │                         │  for not_found), not a re-ask
                 └───────────┬────────────┘
                             │
                 Deterministic reconciliation
                 (Python — union for compatible
                  partial reads, flag genuine
                  disagreement for human review)
                             │
                             ▼
                 ┌────────────────────────┐
                 │  Decision Engine        │  Pure Python, zero LLM calls.
                 │  BUILD_NOW / GATE /     │  Confidence gate checked BEFORE
                 │  OUTREACH / BLOCKED /   │  value is ever branched on.
                 │  NEEDS_REVIEW           │
                 └───────────┬────────────┘
                             │
                             ▼
                 ┌────────────────────────┐
                 │  Blind Verification     │  Groq openai/gpt-oss-20b —
                 │  (stratified 20-app     │  sees evidence only, not the
                 │   sample + human check) │  original claim; independently
                 │                         │  re-extracts; Python diffs it
                 └───────────┬────────────┘
                             │
                             ▼
                     Pattern Analysis (pure Python)
                             │
                             ▼
                        Case Study HTML
```

---

## What's Extracted, Per App

**Product:** category, one-line description
**Auth:** oauth2 / api_key / basic / token / other (list-valued — most real
apps support more than one)
**Access model:** self_serve / paid_plan / admin_approval / partnership /
unknown, plus a `gate_reason`
**API surface:** documented_rest / documented_graphql / documented_other /
confirmed_absent / not_found, plus a qualitative breadth (narrow/moderate/broad
— never a fabricated endpoint count)
**Ecosystem:** MCP existence, and whether Composio already has a toolkit for
this app (a direct catalog lookup, never an LLM guess)
**Decision:** verdict, blocking reason if any, and every claim's supporting
evidence URL + snippet

---

## Reliability Design

The pipeline is built around one rule: **an LLM never outputs a business
decision.** It only outputs atomic claims with evidence and a confidence
level. A pure Python function converts claims into a verdict via fixed rules
— this is what makes the output reproducible and explainable rather than a
black box.

**1. Structured, evidence-gated extraction.** Every non-null claim must be
paired with a verbatim snippet from a real fetched source. The model is
explicitly instructed to return `null` + low confidence rather than guess.
Null MCP findings are forced to `confidence="low"` in Python — the model
cannot self-report high confidence on absence.

**2. Model-diverse escalation.** Claims with low confidence, a source
conflict, or `api_surface_type == "not_found"` (even at high confidence) get
re-extracted after a *new* `escalation_discover()` search — for API surface
that is `"{app} REST API GraphQL reference documentation"`. Escalation uses
role `"escalation"`, not a re-ask of the same primary sources.

**3. Deterministic reconciliation, not majority vote.** When primary and
escalation agree, confidence is only promoted to "high" if *both* reads were
independently high — agreement between two uncertain reads can't manufacture
certainty. Compatible list subsets (e.g. `["oauth2"]` vs `["api_key","oauth2"]`)
are unioned rather than treated as conflicts. Genuine disagreements keep both
sides' evidence for human review.

**4. Decision engine confidence gate.** Any required field at low confidence
routes straight to `NEEDS_REVIEW` — the field's *value* is never even checked
in that case. This closed a real early bug where a low-confidence guess could
still trigger a real `OUTREACH`/`BUILD_NOW` verdict.

**5. Blind verification.** The verifier model sees only the raw evidence
snippet, never the original claim, and independently extracts its own answer.
Python diffs the two. This avoids the well-known bias where an LLM shown
"here's the claim, does the evidence support it?" tends to just agree.

**6. Broken-page rejection in discovery.** `is_sufficient()` denylists gated
stubs ("workspace does not exist", "page not found", sign-in walls, etc.).
When the top search hit fails — even after Browserless retries the *same*
URL — discovery advances to search result #2 instead of treating the stub as
extractable content.

---

## Where the Agent Got Things Wrong (and how I know)

This pipeline did not produce a clean 100-row table on the first pass, and I
verified that by hand, not by assumption.

**Bug 1 — auth_methods union.** Reconciliation treated two *compatible
partial reads* of a list-valued field as a genuine conflict — e.g. primary
found `["oauth2"]`, escalation found `["api_key", "oauth2"]`. Both were
correct; the app supports multiple methods and each source mentioned one.
The original logic nulled the claim and sent the app to `NEEDS_REVIEW`.
Affected at least 7 apps including GitHub, Stripe, and Cloudflare.

**Fix:** subset/superset check + union before the genuine-conflict branch.
After patch + re-run: Pipedrive, GitHub, Cloudflare, Twilio flipped to
`BUILD_NOW` with merged auth lists / corrected API surface; Magento and
Datadog still `NEEDS_REVIEW` for other reasons but no longer false auth
conflicts.

**Bug 2 — null MCP marked high confidence.** `extract_mcp()` trusted the
model's self-reported confidence when `value=None`. Null now always forces
`confidence="low"`.

**Bug 3 — extractor ignored its own REST evidence.** On Cloudflare/Twilio
the primary model returned `api_surface_type="not_found"` while its own
snippets literally described a REST API. Prompt now requires re-reading every
source before concluding absence.

**Bug 4 — high-confidence `not_found` never escalated.** Twilio/Datadog
missed REST docs because the extractor only saw an OAuth page, then marked
`not_found` at high confidence — which skipped escalation. Fixed:
`api_surface_type == "not_found"` always triggers `escalation_discover()`
with the REST/GraphQL query.

**Bug 5 — broken/gated pages treated as real content.** GoHighLevel's
`highlevel.stoplight.io` hint returned "Workspace does not exist"; Browserless
retried the *same* broken URL. Fixed: broken-page denylist in `is_sufficient()`,
plus try up to 2 search hits per query.

**Honest residual — GoHighLevel:** still `NEEDS_REVIEW` with all required
fields null/low after re-run. The Stoplight workspace URL is broken/gated;
without a working public docs source, null claims are the correct outcome,
not a bug to hide. A corrected `hint_url` in `apps.json` would be the next
manual fix if better docs exist.

**Honest residual — Stripe auth ontology:** Stripe's "API key as HTTP Basic
username" vs OAuth for Connect produced a real primary/escalation disagreement
(`escalation_disagreement=True`, auth nulled → `NEEDS_REVIEW`). That is
genuine ambiguity in the source material, not a merge bug.

**Manual flag — Plaid toolkit slug:** catalog lookup can fuzzy-match
unrelated products (e.g. "placid"). Toolkit existence for Plaid should be
hand-checked against Composio's real catalog before trusting the shippable-gap
count for that row.

---

## Verification

A stratified 20-app sample was drawn: highest-confidence, lowest-confidence,
source-conflict, and random remainder — not pure random sampling, which tends
to only test the easy cases.

Each sampled claim's verifier sees the raw evidence only, never the original
extracted value, and independently determines the field. Python then diffs
the two, computing agreement both on the **pre-escalation** (first-pass) value
and the **final reconciled** value from the same sample.

**Live run (2026-08-20):** 20 apps, 60 verdicts → **70.0%** post-reconciliation
agreement, **63.3%** first-pass agreement. Notable mismatches (5) are listed
in `verification_report.json` — mostly partial `auth_methods` set differences
and two cases where first-pass was null and the verifier found a value.

Alongside the automated blind check, the same sample is exported for manual
hand-check in `verification_checklist.csv`.

```bash
# Offline unit tests only (17 tests, no network)
python verify.py

# Live blind verification (loads results, samples, calls verifier LLM)
python verify.py --results results.jsonl
```

---

## Budget & Rate-Limit Design

Two independently tracked, independently enforced budgets:

- **LLM provider** (default **Groq**; OpenRouter also supported via
  `LLM_PROVIDER=openrouter`): soft daily call cap (~950) and per-minute rate
  limit from `config.py`.
- **Composio Pro-tool calls** (search, fetch, Browserless): targeted at ≤9
  calls per app, checked live against the account's actual remaining monthly
  quota at pipeline start rather than a hardcoded assumption.

Both are enforced at the exact point of spend — every retry inside a wrapper
function counts against the budget, not just the first attempt.

---

## Reproducibility

### Requirements
- Python 3.11+
- A Composio API key
- An LLM key: `GROQ_API_KEY` (default) or `OPENROUTER_API_KEY`

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_key
COMPOSIO_API_KEY=your_key
# Optional:
# LLM_PROVIDER=openrouter
# OPENROUTER_API_KEY=your_key
```

Never commit `.env`. Keys may also live in the parent workspace `.env`.

### Run the pipeline

```bash
# Pilot first — cheap way to catch a wiring bug before spending real quota
python orchestrator.py --apps apps_pilot.json

# Full run (resumable — safe to interrupt and re-run)
python orchestrator.py --apps apps.json

# Re-run a filtered subset after deleting those rows from results.jsonl
# (resume skips apps already present in results.jsonl)
python orchestrator.py --apps apps_rerun_9.json

# Offline verification unit tests
python verify.py

# Live blind verification on a stratified sample
python verify.py --results results.jsonl

# Pure-Python pattern analysis
python analyze.py

# Build the case study HTML
python report/build_report.py
```

---

## Outputs

```
results.jsonl                   # append-per-app, resumable
results.json                    # same data, array form (agent-consumable)
verification_report.json        # first-pass vs. post-verification accuracy
verification_checklist.csv      # human hand-check worksheet
report/case_study.html          # the deployed deliverable
```

---

## Product Patterns Found

From the current `results.jsonl`:

- **Auth:** OAuth2 dominates (59 apps), then token (28), api_key (25), basic (6),
  other (3) — many apps are multi-method, which is why list-union reconciliation
  mattered.
- **Access:** self_serve leads (57), with admin_approval (8), paid_plan (7),
  partnership (1) among resolved access models.
- **Shippable gaps:** **22** apps are `BUILD_NOW` with no existing Composio
  toolkit — concrete engineering opportunities, not just research findings.
- **Outreach signature:** 7 `OUTREACH` apps — strong technical surface + a real
  access gate (admin approval / partnership) = BD conversations, not build work.
- **Review queue:** 35 `NEEDS_REVIEW` — includes genuine ambiguity (e.g. Stripe
  auth ontology), thin/broken docs (e.g. GoHighLevel), and remaining low-confidence
  fields after escalation.

Full matrix and category breakdowns are in the case study.

---

## What I'd Do Next

Prioritize the 22 shippable gaps by API breadth and category demand, not just
by count. Hand-verify Plaid's toolkit catalog match before folding it into the
headline gap number. Fix GoHighLevel's `hint_url` if a public docs host exists.
The `OUTREACH` list is a ready-made BD target list with the exact blocker
already identified per app.

---

## Built For

**Composio — AI Product Ops Intern Take-Home**

The goal wasn't to maximize rows produced by an LLM. It was to build a
research system whose verdicts are reproducible, whose mistakes are visible
and fixable, and whose output can actually drive a toolkit-prioritization
decision.

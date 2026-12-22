# Hurdle 009: FastAPI `NaN`/`Infinity` 500 Serialization Crash & Two-Edge Numeric PSI Collapse

- **Date:** 2026-12-21
- **Scope:** `src/claims_triage/schemas.py`, `src/claims_triage/api.py`, `src/claims_triage/drift.py`
- **Severity:** Medium (Malformed non-finite JSON caused HTTP `500` instead of `422`, and two-value numeric features silently returned `PSI = 0.0`)

## Symptoms

1. **HTTP `500` on Non-Finite JSON Floats:** Sending `{"claim_amount": NaN, ...}` or `Infinity` to `POST /predict` returned `500 Internal Server Error` instead of `422 Unprocessable Content`.
2. **Silent `PSI = 0.0` on Two-Edge Numeric Features:** Passing a binary or heavily clamped numeric feature (e.g., 50%/50% `{0.0, 1.0}` shifted to 5%/95%) into `compute_numeric_psi()` returned `0.0` (`OK`).
3. **Missing Cloud Logging Severity Key:** `_emit_json_log()` emitted JSON strings without a top-level `"severity"` field, preventing Cloud Logging `severity>=ERROR` filters from matching structured `stdout` records.

## Root Cause

- **Pydantic + FastAPI Error Echoing:** Pydantic v2 permits `NaN`/`Infinity` on float fields unless `allow_inf_nan=False` is set. Even with `allow_inf_nan=False`, FastAPI's default `RequestValidationError` handler echoes raw `"input"` values (including `nan`) into `JSONResponse`, which fails strict RFC-8259 JSON serialization with a `500`.
- **Single-Bin Histogram Collapse:** `compute_numeric_psi()` guarded `edges.size < 2` (constant feature), so `edges.size == 2` fell through to replacing `edges[0] = -inf` and `edges[-1] = +inf`—collapsing all values into one bin (`100%` vs. `100%`, `PSI = 0.0`).

## Resolution

- **Fail-Safe Validation (`schemas.py` & `api.py`):** Enabled `allow_inf_nan=False` in `ConfigDict` and added a custom `RequestValidationError` handler that omits raw `"input"` fields, returning clean `422` JSON without crashing or echoing rejected PII.
- **Mass-Aware Two-Bin Split (`drift.py`):** Added `MIN_HISTOGRAM_EDGES = 3` so two-edge numeric distributions split cleanly along the dominant boundary (`<= low` vs. `> low`, or `< high` vs. `>= high`).
- **Cloud Logging `severity` & Dependency Hygiene:** Injected `"severity": logging.getLevelName(level)` in `_emit_json_log()`, declared `scipy` directly in `pyproject.toml`, and pinned `uvx detect-secrets==1.5.0` in `ci.yml`.
- **Regression Tests:** Added parametrized `NaN`/`Infinity`/`-Infinity` `422` tests, Cloud Logging severity verification, and two-edge binary + ceiling-inflated PSI shift tests.

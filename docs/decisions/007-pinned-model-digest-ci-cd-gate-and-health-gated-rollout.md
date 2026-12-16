# ADR 007: Out-of-Band Model Digest Pinning, Least-Privilege CI GCS IAM & Health-Gated Cloud Run CD

- **Date:** 2026-12-16
- **Status:** Accepted
- **Scope:** `src/claims_triage/train.py`, `src/claims_triage/api.py`, `infra/iam_wif.tf`, `.github/workflows/ci.yml`, `.github/workflows/cd.yml`

## Context

A security and reliability review of the serving and deployment path identified four gaps:

1. **Same-Bucket Manifest Risk:** `load_verified_artifact()` verified `model.joblib` against `metrics.json` stored in the same GCS bucket. An actor able to modify both files could bypass integrity checks before `joblib.load()` executes pickle deserialization.
2. **Over-Scoped CI Storage Role:** `claims-triage-ci` held `roles/storage.objectAdmin` on `claims-triage-mlops-mlops-artifacts` even though `cd.yml` only mounts GCS read-only at runtime.
3. **Unpinned Actions & Ungated CD:** Third-party GitHub Actions were tag-pinned (`@v7`, `@v3`, `@v4`, `@v0.36.0`), and `cd.yml` deployed on `push`/`workflow_dispatch` without requiring `ci.yml` to succeed on that commit.
4. **Unprobed Traffic Cutover:** `cd.yml` deployed Cloud Run revisions without an HTTP startup probe or authenticated `/health` smoke check prior to shifting traffic (`--to-latest`).

## Decision

1. **Out-of-Band Digest Pinning & Fail-Closed Guard:** Extended `load_verified_artifact()` with constant-time (`hmac.compare_digest`) validation against `expected_sha256` before `joblib.load()`. Configured `api.py` to read `EXPECTED_MODEL_SHA256` and enforce fail-closed startup when `REQUIRE_PINNED_SHA256=true`. Pinned the production `v0.1.0` digest (prefix `9176a53f4b91`) in GitHub Actions repository variable `MODEL_SHA256`.
2. **Least-Privilege CI Storage IAM:** Downgraded `claims-triage-ci` in `infra/iam_wif.tf` from `roles/storage.objectAdmin` to `roles/storage.objectViewer` (`ci_gcs_object_viewer`), removing GCS write/delete permissions from the automated deployment identity.
3. **Immutable CI/CD Supply Chain & Required Gate:** Pinned all six third-party GitHub Actions across `ci.yml` and `cd.yml` to verified 40-character release commit SHAs, added `workflow_call` to `ci.yml`, and gated `cd.yml`'s `deploy` job with `needs: ci`.
4. **Health-Gated `--no-traffic` Cloud Run Rollout:** Added `--startup-probe` targeting `/health` on port `8080`, deployed every new revision with `--no-traffic` and a temporary tag (`candidate` or `canary`), minted an OIDC ID token scoped to the base service URL via WIF, verified `HTTP 200` + `model_loaded: true` + matching `model_sha256_prefix`, and only then shifted traffic explicitly (`--to-revisions` or `--to-tags=canary=10`).

## Consequences

- Promoting a new model version (e.g., `v0.2.0`) requires updating both `MODEL_VERSION` and `MODEL_SHA256` repository variables deliberately, establishing an explicit human-approved artifact promotion boundary.
- Broken container images, incompatible `scikit-learn` upgrades, or tampered GCS binaries fail at the zero-traffic candidate stage without impacting live serving traffic.

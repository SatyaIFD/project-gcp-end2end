# Operational Runbook & FinOps Guardrails

## 1. Cost Protection Checklist

- **Region Lock:** All resources run in `us-central1` to stay inside US Always Free tiers with zero cross-region egress.
- **Budget Alerts:** GCP Billing Budget alerts configured at **$1**, **$5**, and **$15**.
- **Storage & Compute Caps:** GCS retains at most 3 archived versions; Artifact Registry keeps the latest 2 versions and deletes tags older than 24h; Cloud Run enforces `min-instances=0` and `max-instances=1`.
- **No Paid Idle Endpoints:** Permanent serving stays on scale-to-zero Cloud Run rather than hourly Vertex AI endpoints.

## 2. Model Promotion (ADR 007 & Hurdle 008)

Because `claims-triage-ci` has read-only GCS access, promote a new model version (or minor `scikit-learn` upgrade) in four steps:

1. Train locally under the target `uv.lock`, verify `passed_quality_gate: true`, and confirm zero `InconsistentVersionWarning` alerts on reload.
2. Upload `model.joblib` and `metrics.json` to a new GCS prefix (`models/vX.Y.Z/`), leaving the prior version untouched for rollback.
3. Update GitHub Actions variables `MODEL_VERSION` and `MODEL_SHA256` to match the verified digest.
4. Merge the PR or dispatch `cd.yml`—traffic shifts only after the `--no-traffic` startup probe and WIF OIDC `/health` digest check pass.

## 3. Incident Triage & Teardown

- **Failed Startup or 5xx Spike:** Unhealthy candidates remain at `0%` traffic automatically. For post-cutover issues, inspect Cloud Logging (`severity>=ERROR`), route `100%` traffic back to the prior revision (or revert `MODEL_VERSION` / `MODEL_SHA256`), and log a hurdle in `docs/hurdles/`.
- **Drift Alert (`PSI >= 0.20`):** Inspect `claims_triage.drift_reports` in BigQuery, validate upstream schema shifts, retrain, and promote via the 4-step flow (optionally starting with `canary_percent=10`).
- **Clean Teardown:** Run `terraform -chdir=infra destroy -var="project_id=claims-triage-mlops"` to remove managed GCP resources cleanly.

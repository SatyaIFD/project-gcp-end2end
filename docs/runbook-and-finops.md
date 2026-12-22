# Operational Runbook & FinOps Guardrails

## 1. Cost Protection Checklist

- **Region Lock:** All resources run in `us-central1` to stay inside US Always Free tiers with zero cross-region egress.
- **Budget Alerts:** GCP Billing Budget alerts at **$1**, **$5**, and **$15** are configured directly in GCP Console (**Billing -> Budgets & alerts**) rather than Terraform to keep billing-account IAM out of CI/CD state.
- **Storage & Compute Caps:** GCS retains at most 3 archived versions; Artifact Registry keeps the latest 2 versions and deletes tags older than 24h; Cloud Run enforces `min-instances=0` and `max-instances=1`.
- **No Paid Idle Endpoints:** Permanent serving stays on scale-to-zero Cloud Run rather than hourly Vertex AI endpoints.

## 2. Required GitHub Actions Repository Variables (Fresh Deploy)

Before running `.github/workflows/cd.yml` in a new environment, set these 13 repository variables:

| Variable | Example / Source |
| :--- | :--- |
| `GCP_PROJECT_ID`, `GCP_REGION` | `claims-triage-mlops`, `us-central1` |
| `GCP_WIF_PROVIDER` | Terraform output `wif_provider_name` |
| `GCP_CI_SERVICE_ACCOUNT`, `GCP_SERVING_SERVICE_ACCOUNT`, `GCP_DRIFT_SERVICE_ACCOUNT` | Terraform outputs `ci_*`, `serving_*`, `drift_*` |
| `ARTIFACT_REGISTRY_URL`, `GCS_BUCKET`, `BQ_DATASET` | Terraform outputs |
| `CLOUD_RUN_SERVICE`, `CLOUD_RUN_DRIFT_JOB` | `claims-triage-api`, `claims-triage-drift-job` |
| `MODEL_VERSION`, `MODEL_SHA256` | Promoted version (`v0.2.0`) and 64-char SHA-256 from `metrics.json` |

## 3. Model Promotion (ADR 007 & Hurdle 008)

Because `claims-triage-ci` has read-only GCS access, promote a new model version (or minor `scikit-learn` upgrade) in four steps:

1. Train locally under the target `uv.lock`, verify `passed_quality_gate: true`, and confirm zero `InconsistentVersionWarning` alerts on reload.
2. Upload `model.joblib` and `metrics.json` to a new GCS prefix (`models/vX.Y.Z/`), leaving the prior version untouched for rollback.
3. Update GitHub Actions variables `MODEL_VERSION` and `MODEL_SHA256` to match the verified digest.
4. Merge the PR or dispatch `cd.yml`—traffic shifts only after the `--no-traffic` startup probe and WIF OIDC `/health` digest check pass.

## 4. Incident Triage & Clean Teardown

- **Failed Startup or 5xx Spike:** Unhealthy candidates remain at `0%` traffic automatically. For post-cutover issues, inspect Cloud Logging (`severity>=ERROR`), route `100%` traffic back to the prior revision (or revert `MODEL_VERSION` / `MODEL_SHA256`), and log a hurdle in `docs/hurdles/`.
- **Drift Alert (`PSI >= 0.25`, Warning `>= 0.10`):** Inspect `claims_triage.drift_reports` in BigQuery, validate upstream schema shifts, retrain, and promote via the 4-step flow (optionally starting with `canary_percent=10`).
- **Complete Teardown:** Because `cd.yml` deploys the Cloud Run service and job outside Terraform, remove them first, then destroy IaC resources:
  1. `gcloud run services delete claims-triage-api --region=us-central1 --quiet`
  2. `gcloud run jobs delete claims-triage-drift-job --region=us-central1 --quiet`
  3. `terraform -chdir=infra destroy -var="project_id=claims-triage-mlops"`

# System Architecture & Cloud Topology

## 1. Pipeline Topology (`us-central1`)

- **Local Dev & CI (`src/`, `tests/`, `.github/workflows/ci.yml`):** Python 3.13 (`uv`) with `ruff`, `mypy --strict`, `bandit`, `pip-audit`, `detect-secrets`, `pytest` (`98.60%` coverage), Terraform validation, and Trivy scans. All third-party Actions are pinned to 40-char commit SHAs.
- **Storage & Data (`GCS` + `BigQuery`):** Versioned datasets and immutable model bundles (`models/v0.1.0/`, `models/v0.2.0/`) live in a private Cloud Storage bucket (Uniform Bucket-Level Access, 3-version archival pruning) backing BigQuery `claims_triage` and a `BQML` logistic baseline.
- **Decoupled Container (`Artifact Registry`):** Multi-stage non-root image (`uid=10001`, `122.5 MB` gz) packages serving code only—never model binaries—with 2-version / 24h cleanup policies to stay under the 0.5 GB free tier.
- **Online Serving (`Cloud Run Gen 2`):** Mounts model artifacts read-only via GCS FUSE (`/app/gcs-artifacts`), verifies `model.joblib` against out-of-band `EXPECTED_MODEL_SHA256` before `joblib.load()`, and scales `min-instances=0` to `max-instances=1`.
- **Safe Rollout (`cd.yml`):** Requires `ci.yml` via `workflow_call`, deploys new revisions with `--no-traffic` and an HTTP `/health` startup probe, runs a WIF OIDC `/health` digest smoke check, and only then shifts traffic (`100%` or `90/10` canary).
- **Drift Monitoring (`Cloud Scheduler` + `Cloud Run Jobs`):** Weekly job computes PSI/KS drift against reference data and writes results to `claims_triage.drift_reports`.

## 2. Least-Privilege IAM Map

| Service Account | Key Permissions | Boundary |
| :--- | :--- | :--- |
| `claims-triage-ci` | Artifact Registry writer, Cloud Run developer, scoped `actAs`, GCS `objectViewer` | Keyless WIF locked to `refs/heads/main`; cannot write or delete GCS models |
| `claims-triage-serving` | GCS `objectViewer`, `logging.logWriter` | Read-only model access; zero BigQuery or bucket-write permissions |
| `claims-triage-drift` | GCS `objectViewer`, dataset-scoped BigQuery `dataEditor` + `jobUser`, `logging.logWriter` | Scoped strictly to `claims_triage` dataset |
| `claims-triage-scheduler` | `run.invoker` on `claims-triage-drift-job` | Can trigger only the weekly drift job |

## 3. Infrastructure as Code (`infra/`)

All 35 GCP resources (APIs, GCS, BigQuery, Artifact Registry, IAM, WIF, and Cloud Scheduler) are managed in `infra/` with zero drift and clean teardown via `terraform -chdir=infra destroy`.

# ADR 006: Free-Tier Terraform IaC, Keyless WIF CD, BQML Baseline & Automated Drift Monitoring

- **Status:** Accepted (Live & Verified in `us-central1`)
- **Date:** 2026-12-04

## Context

Phase 4 moves the verified Phase 2 `HistGradientBoostingClassifier` (`0.8887` holdout ROC-AUC, `0.3507` test PR-AUC) and Phase 3 FastAPI container from local execution onto Google Cloud Platform while enforcing strict Always Free Tier FinOps ceilings, zero static credentials, zero public internet exposure, and automated covariate-drift visibility.

## Decisions & Live Verified Evidence

### 1. Co-Located Free-Tier Terraform IaC & Defense-in-Depth IAM (`infra/`)

- Provisioned `35` live GCP resources in `us-central1` (zero cross-region egress) with zero Terraform drift verified via `terraform plan -detailed-exitcode`.
- Enforced strict separation of duties across four dedicated service accounts (`claims-triage-ci`, `claims-triage-serving`, `claims-triage-drift`, `claims-triage-scheduler`) using additive `*_iam_member` bindings only and zero user-managed JSON keys.
- Neutralized legacy default permissions by revoking `roles/editor` from `862331503448-compute@developer.gserviceaccount.com`, disabling that service account, and disabling four unused billable APIs (`compute.googleapis.com`, `oslogin.googleapis.com`, `containerregistry.googleapis.com`, `backupdr.googleapis.com`).
- Hardened `gs://claims-triage-mlops-mlops-artifacts` with `public_access_prevention = "enforced"`, Uniform Bucket-Level Access, object versioning, and 3-version archival pruning (`980.13 KiB` total datasets and v0.1.0 model bundle).

### 2. Keyless GitHub Actions WIF CD & FinOps Registry Controls (`.github/workflows/cd.yml`)

- Locked `google_iam_workload_identity_pool_provider.github_provider` at Google STS to `assertion.repository == 'SatyaIFD/project-gcp-end2end' && assertion.ref == 'refs/heads/main'`, blocking unmerged branches and forks from minting GCP tokens.
- Exported all 12 deployment parameters dynamically into GitHub Repository Variables from `terraform output`, eliminating hardcoded GCP identifiers in workflow YAML.
- Added a pre-push Trivy `HIGH,CRITICAL` image gate, non-root `uid=10001` assertion, an Artifact Registry 2-version cleanup policy (`304.991 MB` vs. `500 MB` Always Free cap), and an `on.push.paths` filter verified to skip redundant Docker builds on docs-only and Terraform-only merges.

### 3. Parameterized BigQuery ML Baseline vs. Custom Model (`sql/bqml_baseline.sql`)

- Parameterized BigQuery DDL/DML via `envsubst` and `Makefile` targets (`gcp-upload`, `bq-load`, `bqml-baseline`) enforcing a hard server-side `--maximum_bytes_billed=104857600` (100 MiB) ceiling on every query to compensate for Free Trial's locked 200 TiB Console daily quota.
- Loaded `claims_train` (`10,000` rows, `193` exceptions, `1.93%`) and `claims_drift` (`2,000` rows, `158` exceptions, `7.90%` — a `4.09x` surge) into `us-central1`.
- BigQuery ML `LOGISTIC_REG` (`auto_class_weights = TRUE`, `l2_reg = 1.0`, 20% random holdout) scored `0.8803` ROC-AUC, `0.7647` recall, `0.0793` precision, and `0.3953` log loss on `holdout_20pct`.
- Under `covariate_drift`, BQML ROC-AUC dropped to `0.8314` (`-0.0489`) while log loss nearly tripled to `1.1398` (`2.88x` calibration collapse), empirically justifying both custom non-linear modeling (`0.8887` ROC-AUC, `0.8462` QA recall, `1.0000` Priority precision via validation-calibrated thresholds) and automated drift monitoring.

### 4. IAM-Private Cloud Run Gen 2 Serving & 90/10 Canary Rollout (`claims-triage-api`)

- Deployed `claims-triage-api` with `--no-allow-unauthenticated`, `--min-instances=0`, `--max-instances=1`, `1 vCPU`, `512 MiB`, and a read-only Cloud Storage FUSE mount so `model.joblib` is loaded and SHA-256 verified (`9176a53f4b91`) without baking model weights into Docker images.
- Verified unauthenticated `/health` returns `HTTP 403`, IAM-authenticated `/health` returns `HTTP 200`, low-risk `/predict` returns `0.0082` (`AUTO_PROCESS`), high-risk `/predict` returns `0.9979` (`PRIORITY_ESCALATION`), and invalid `submission_channel` values are rejected by Pydantic `literal_error`.
- Executed a live `90/10` canary split via `workflow_dispatch` (`canary_percent=10`, `90%` on `claims-triage-api-00001-8mf` and `10%` on tagged `canary---` revision `claims-triage-api-00002-qor`) and verified `--to-latest` promotion back to `100%`.

### 5. Zero-Dependency Serverless PSI/KS Drift Job (`src/claims_triage/drift.py`)

- Implemented numeric PSI, two-sample KS tests, and categorical PSI using only Python stdlib, `numpy`, `scipy`, and `pydantic` (`42/42` unit tests, `90.92%` coverage, `mypy --strict`, zero Bandit issues, zero `#nosec`, zero new container dependencies).
- Persisted drift reports into DAY-partitioned `claims_triage.drift_reports` via stdlib `http.client` calling BigQuery's `jobs.query` REST endpoint with `parameterMode = "NAMED"`, strict regex identifier validation with backtick quoting, and `maximumBytesBilled = "104857600"`.
- Verified live execution `claims-triage-drift-job-mlmcs` persisted a `DRIFT_ALERT` row (`2026-12-02 04:37:10 UTC`, `max_psi = 0.9159`) flagging all three shifted features (`processing_age_hours` `0.9159`, `claim_amount` `0.4933`, `auth_doc_verified` `0.4063`) with zero false positives on the five stable features.

### 6. Weekly Automated Cloud Scheduler Trigger & Job-Scoped IAM (`infra/drift_monitoring.tf`)

- Bound `roles/run.invoker` exclusively on `claims-triage-drift-job` (via `google_cloud_run_v2_job_iam_member`) to `claims-triage-scheduler`, isolating trigger privileges from `claims-triage-api`, GCS, and BigQuery.
- Provisioned `claims-triage-weekly-drift` (`0 6 * * 1` UTC — 1 of 3 Always Free Tier jobs/month) targeting `run.googleapis.com/v2/.../jobs/claims-triage-drift-job:run` with an OAuth2 token and Cloud Scheduler's native zero-retry default (see Hurdle 007).
- Live smoke test via `gcloud scheduler jobs run` triggered `claims-triage-drift-job-xvs9c` under `claims-triage-scheduler` at `2026-12-04 04:33:29 UTC` and persisted verified `DRIFT_ALERT` row #2 into BigQuery `claims_triage.drift_reports` at `04:33:52 UTC` (`23s` end-to-end).

## Consequences

- **Positive:** Complete end-to-end production MLOps loop running autonomously on GCP Always Free Tier with zero static secrets, zero public exposure, deterministic SHA-256 model loading, zero Terraform drift across `35` resources, and weekly SQL-queryable drift telemetry.
- **Trade-Off:** Using BigQuery REST via `http.client` requires explicit parameter serialization and identifier validation instead of a high-level SDK, intentionally trading minor boilerplate for a lean `0`-CVE container footprint.

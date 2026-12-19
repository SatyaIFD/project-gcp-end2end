
# Operational Runbook & FinOps Guardrails

## 1. Day-0 Billing & Cost Protection Checklist

* **Region Lock:** Provision all storage, BigQuery datasets, Artifact Registry repos, Cloud Run services/jobs, and Cloud Scheduler triggers exclusively in `us-central1` to remain inside US Always Free tiers and eliminate cross-region egress charges.
* **Budget Alerts:** Maintain GCP Billing Budget alerts at $1, $5, and $15 routed to email.
* **Storage & Compute Caps:** Enforce Cloud Storage object versioning with automatic archival deletion after 3 newer versions (`num_newer_versions = 3`), Artifact Registry cleanup policies keeping only the latest 2 versions and deleting images older than 24h, and Cloud Run `min-instances=0` / `max-instances=1`.
* **No Idle Paid Endpoints:** Never leave a 24/7 Vertex AI Online Prediction Endpoint deployed. Serve permanently on scale-to-zero Cloud Run and keep BigQuery ML / custom training ephemeral.

## 2. Model Promotion & Incident Triage Playbook

* **Human-Approved Model Promotion (ADR 007 & Hurdle 008):** Because `claims-triage-ci` holds read-only `roles/storage.objectViewer` on GCS, promote a new model version (or minor `scikit-learn` bump) atomically:
1. Train locally under the target `uv.lock` runtime, verify the PR-AUC quality gate passes, and confirm zero `InconsistentVersionWarning` alerts on reload.
2. Upload `model.joblib` and `metrics.json` to a new immutable GCS prefix (`models/vX.Y.Z/`), leaving the previous version intact for rollback.
3. Update GitHub Actions variables `MODEL_VERSION` and `MODEL_SHA256` to match the new verified digest.
4. Merge the PR or dispatch `cd.yml`; traffic shifts only after the `--no-traffic` startup probe and WIF OIDC `/health` digest check return `200 OK`.


* **5xx Spike, Failed Startup Probe, or Rollback:** Candidate revisions that fail `/health` or pinned SHA-256 verification stay at 0% traffic automatically. For post-cutover incidents, inspect Cloud Logging JSON records (`severity>=ERROR`), route 100% traffic immediately back to the previous healthy revision (or revert `MODEL_VERSION` and `MODEL_SHA256`), and log the root cause in `docs/hurdles/`.
* **Feature Drift Alert (PSI >= 0.20):** Query BigQuery `claims_triage.drift_reports` to identify shifted features, verify upstream schema changes, retrain on validated recent data, and follow the ADR 007 promotion sequence above with an optional 90/10 canary (`canary_percent=10`).

## 3. Clean Teardown Procedure

* Execute `terraform -chdir=infra destroy -var="project_id=claims-triage-mlops"` (after removing any Cloud Run services/jobs managed outside Terraform if desired) to cleanly tear down storage, BigQuery, Artifact Registry, IAM, WIF, and Cloud Scheduler with zero orphaned billable resources.

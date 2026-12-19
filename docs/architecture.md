System Architecture & Cloud Topology
1. End-to-End Pipeline Topology
Local Development & CI (src/claims_triage/, tests/, .github/workflows/): Python 3.13 managed via Astral uv. All data validation, unit tests (98.60% coverage), static security scans, Terraform validation, and non-root Docker builds execute via 40-char commit-SHA-pinned GitHub Actions (ci.yml) and gate deployment (cd.yml via workflow_call).
Data Lake & Warehouse (us-central1): Versioned datasets and immutable model bundles (models/v0.1.0/, models/v0.2.0/) live in a public-access-prevented Cloud Storage bucket (Uniform Bucket-Level Access, 3-version archival pruning) feeding BigQuery claims_triage.
Low-Code Baseline (BigQuery ML): Trains an initial LOGISTIC_REG model directly in SQL for reproducible benchmarking against the custom Python pipeline.
Decoupled Serving Container (Docker + Artifact Registry): Multi-stage slim Python container (uid=10001, 122.5 MB gzip-compressed) packaging only the FastAPI serving code—not model binaries—kept under Artifact Registry's 0.5 GB free tier via 2-version / 24h cleanup policies.
Scale-to-Zero Serving (Cloud Run Gen 2): Mounts versioned model artifacts read-only via GCS FUSE (/app/gcs-artifacts), verifies model.joblib against out-of-band pinned EXPECTED_MODEL_SHA256 (REQUIRE_PINNED_SHA256=true) before joblib.load(), enforces min-instances=0 / max-instances=1, and deploys every candidate revision with --no-traffic, HTTP /health startup probes, and WIF OIDC /health digest smoke tests before shifting traffic (100% or 90/10 canary).
Observability & Skew Detection (Cloud Logging, Cloud Scheduler, Cloud Run Jobs): Structured zero-PII JSON telemetry feeds Cloud Logging, while a weekly Cloud Scheduler job invokes a Cloud Run Drift Job that computes PSI/KS metrics and persists reports into BigQuery claims_triage.drift_reports.
2. Least-Privilege IAM Identity Map
GitHub Actions CI/CD Identity (claims-triage-ci, Keyless WIF): Authenticates via OIDC Workload Identity Federation strictly locked to refs/heads/main; holds Artifact Registry writer, Cloud Run developer, scoped actAs on runtime SAs, and read-only roles/storage.objectViewer on the artifacts bucket (preventing automated pipelines from mutating production model binaries).
Cloud Run Serving Service Account (claims-triage-serving): Read-only GCS access (roles/storage.objectViewer) and Cloud Logging write (roles/logging.logWriter); zero bucket-write or BigQuery permissions.
Drift Monitor Job Service Account (claims-triage-drift): Read-only GCS access (roles/storage.objectViewer), dataset-scoped roles/bigquery.dataEditor, roles/bigquery.jobUser, and roles/logging.logWriter.
Drift Scheduler Service Account (claims-triage-scheduler): Scoped exclusively to roles/run.invoker on the claims-triage-drift-job Cloud Run Job.
3. Infrastructure as Code (infra/)
All 35 GCP resources (APIs, Cloud Storage bucket + versioning/lifecycle rules, BigQuery dataset and drift table, Artifact Registry cleanup policies, IAM service accounts, WIF pool/provider, and Cloud Scheduler job) are declared in infra/ with zero drift and clean teardown via terraform -chdir=infra destroy. EOF

### Block 1B — Write `docs/security-and-threat-model.md` and `docs/runbook-and-finops.md`

```bash
cd ~/Work/project-gcp-end2end

cat << 'EOF' > docs/security-and-threat-model.md

# Security Architecture & Threat Model

## 1. Security Posture & Zero-Trust Boundaries

* **Credential Hygiene:** Zero service-account JSON keys, zero `.env` files in Git, and mandatory `detect-secrets` pre-commit + CI scanning. Cloud deployments authenticate exclusively via keyless GitHub OIDC Workload Identity Federation (WIF) restricted to `refs/heads/main`.
* **Branch Protection & CI-Gated CD:** `main` enforces pull requests, up-to-date branches, and passing `DevSecOps Pipeline` checks while blocking force pushes or branch deletion. `cd.yml` invokes `ci.yml` via `workflow_call` (`needs: ci`) before any cloud authentication or deployment runs.
* **Minimal GitHub Token Scope & Immutable Actions:** Workflows declare `permissions: contents: read` at the top level (elevating `id-token: write` only on the `deploy` job), and all third-party GitHub Actions are pinned to verified 40-character commit SHAs.

## 2. Threat Model & Mitigations

* **Threat 1 — Cloud Credential Leakage:** Mitigated by banning static GCP JSON keys, using branch-restricted WIF for CI/CD, using short-lived ADC locally, and blocking high-entropy secrets via `detect-secrets` and `.gitignore`.
* **Threat 2 — Malformed Payloads & Schema Abuse on `/predict`:** Mitigated by strict Pydantic v2 input validation (`extra="forbid"`, bounded numeric ranges, allowed categorical enums) rejecting invalid inputs or leaked target fields with `HTTP 422` before model inference.
* **Threat 3 — Billing Denial-of-Wallet (DoS) Attack:** Mitigated by IAM-private Cloud Run (`--no-allow-unauthenticated`), `min-instances=0` / `max-instances=1`, per-request timeouts, BigQuery `maximum_bytes_billed` caps, and automated GCP Billing Budget alerts starting at $1.
* **Threat 4 — Vulnerable Python, Container, or CI Supply-Chain Dependencies:** Mitigated by locked `uv.lock`, commit-SHA-pinned GitHub Actions, Dependabot alerts/PRs, `pip-audit`, Bandit static analysis, non-root slim Docker containers (`uid=10001`), and Trivy filesystem + image scans (`HIGH,CRITICAL`).
* **Threat 5 — Accidental PII Ingestion:** Mitigated by generating 100% synthetic tabular features with no names, emails, SSNs, policy IDs, or real medical/pension records, reinforced by strict Pydantic schema enforcement and zero-PII JSON telemetry.
* **Threat 6 — Model Artifact Tampering & Cross-Version Pickle Deserialization:** Mitigated by downgrading `claims-triage-ci` GCS IAM to `roles/storage.objectViewer` (human-approved out-of-band model upload boundary), enforcing constant-time (`hmac.compare_digest`) verification of `model.joblib` against out-of-band pinned `EXPECTED_MODEL_SHA256` (`REQUIRE_PINNED_SHA256=true`) before `joblib.load()`, verifying `--no-traffic` revisions via startup probes and WIF OIDC `/health` digest checks, and coupling minor `scikit-learn` upgrades with verified model retraining (`v0.2.0` on `1.10.0`).

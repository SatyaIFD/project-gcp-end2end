# Google Cloud End-to-End MLOps: Claims & Transaction QA Triage

End-to-end, cost-controlled Cloud ML and MLOps pipeline for **imbalanced claims/transaction exception detection and QA triage**, running live on a **$0/month steady-state Google Cloud Always Free Tier** architecture (`us-central1`).

- **Live Portfolio & Engineering Logbook:** [https://vraidaten.com/logbook/](https://vraidaten.com/logbook/)
- **Author:** Satyajit Chakraborty (transitioning from 9.5 years in TCS financial services, UK pension, and US healthcare operations into Cloud Engineering, Cloud ML, and MLOps)

## End-to-End Architecture & Data Flow

```mermaid
flowchart LR
    subgraph P1["Phase 1: Zero-PII Data Layer"]
        G["claims_triage.generate<br/>Seeded Generator + --drift"] --> V["Pydantic v2 ClaimRecord<br/>extra=forbid · Zero PII"]
        V --> CSV["Validated CSV Datasets<br/>claims_train.csv / claims_drift.csv"]
    end

    subgraph P2["Phase 2: Leakage-Free ML & Quality Gate"]
        CSV --> F["features.py<br/>inputs_to_feature_matrix + ColumnTransformer"]
        F --> CV["5-Fold Stratified CV<br/>LogisticRegression vs HistGradientBoosting"]
        CV --> QG{"Automated PR-AUC<br/>Promotion Gate"}
        QG -->|"Pass + Val Calibration"| ART["GCS models/v0.2.0/<br/>model.joblib + metrics.json (SHA-256)"]
    end

    subgraph P3["Phase 3: Hardened Serving Container (122.5 MB gz)"]
        ART -->|"GCS FUSE Read-Only + Pinned SHA-256"| API["FastAPI Non-Root Container (UID 10001)<br/>GET /health · POST /predict"]
        API --> LOG["Structured Zero-PII JSON Logs<br/>Cloud Logging jsonPayload"]
    end

    subgraph P4["Phase 4 (Live): Hardened GCP Free-Tier Deployment"]
        API --> CR["Artifact Registry → Cloud Run Gen 2<br/>Health-Gated Canary · min=0 · max=1"]
        CSV --> BQ["Cloud Storage → BigQuery & BQML<br/>+ Weekly Cloud Scheduler PSI/KS Drift Job"]
    end

Architecture Highlights
Data & Zero-PII Contract: Deterministic, seeded synthetic QA generator (src/claims_triage/generate.py) governed by strict Pydantic v2 ClaimInput / ClaimRecord schemas (extra="forbid") with realistic ~2% base imbalance and --drift covariate shift.
Leakage-Free ML & Out-of-Band Artifact Integrity: Python 3.13 (uv) + scikit-learn 1.10.0 (LogisticRegression linear baseline vs. HistGradientBoostingClassifier candidate) wrapped inside a ColumnTransformer Pipeline, 60/20/20 stratified splitting, validation-only threshold calibration, PR-AUC promotion gate (+0.157 CV PR-AUC lift, 0.889 holdout ROC-AUC), and constant-time (hmac.compare_digest) verification against out-of-band pinned EXPECTED_MODEL_SHA256 (v0.2.0, prefix 0a6ffb2d47f1, ~319 KiB) before joblib.load().
Hardened Containerized Serving: Multi-stage non-root python:3.13-slim Docker image (uid=10001, 122.5 MB gzip-compressed) serving IAM-private FastAPI /health and /predict on Cloud Run Gen 2 with read-only GCS FUSE mounts, fail-closed REQUIRE_PINNED_SHA256=true (503 on missing/tampered/mismatched artifacts), and ~4.5 ms warm inference latency.
DevSecOps & Supply-Chain Security: Automated local (make all) and 40-char commit-SHA-pinned GitHub Actions (DevSecOps Pipeline) gates running ruff, mypy --strict, bandit, pip-audit, detect-secrets, pytest (>=80% floor, currently 98.60% across 67 tests), Terraform offline validation, non-root container UID verification, and Trivy filesystem + container image scanning (HIGH,CRITICAL).
Live Cloud Deployment & Health-Gated CD (Phase 4): 35 zero-drift Terraform IaC resources (infra/), keyless GitHub OIDC Workload Identity Federation (WIF) locked to refs/heads/main, least-privilege claims-triage-ci GCS read-only IAM (roles/storage.objectViewer), workflow_call CI-gated CD (needs: ci), --no-traffic startup probes + WIF OIDC /health digest smoke checks before traffic shift (min-instances=0, max-instances=1), BigQuery ML baseline, and scheduled weekly PSI/KS drift detection.
Serving API Reference
Endpoint
Method
Purpose
Guardrails & Status Codes
/health
GET
Cloud Run startup and readiness probe verifying model load status, version, and 12-char SHA-256 prefix.
200 OK when verified artifact matches metrics.json and pinned EXPECTED_MODEL_SHA256; fails closed with 503 Service Unavailable (status: "not_ready") if artifacts are missing, tampered, or mismatched.
/predict
POST
Scores an 8-feature ClaimInput payload using the shared zero-skew feature pipeline and returns exception_probability plus triage_bucket (AUTO_PROCESS, STANDARD_QA, PRIORITY_ESCALATION).
200 OK JSON response + zero-PII JSON telemetry log; 422 Unprocessable Content on out-of-range values, leaked is_exception, or unexpected PII fields (extra="forbid"); 503 if model is not loaded.
Local Quickstart
Run the full local DevSecOps quality and security suite:

make all — Runs ruff, mypy --strict, bandit, pip-audit, detect-secrets, and pytest (>=80% coverage gate).
Generate reproducible training and covariate-shifted evaluation datasets locally (output in data/, excluded from Git):

uv run --isolated python -m claims_triage.generate --n-samples 10000 --seed 42 --output data/claims_train.csv
uv run --isolated python -m claims_triage.generate --n-samples 2000 --seed 99 --drift --output data/claims_drift.csv
Run gated model training, threshold calibration, and SHA-256 artifact export locally (output in artifacts/, excluded from Git):

uv run --isolated python -m claims_triage.train --input data/claims_train.csv --output-dir artifacts --seed 42 --model-version 0.2.0
Build and run the hardened non-root Docker container locally with read-only mounted verified artifacts:

docker build -t claims-triage:local .
docker run --rm -p 8080:8080 -v "$(pwd)/artifacts:/app/artifacts:ro" claims-triage:local
Engineering Documentation Index (docs/)
Core Specifications (6):
docs/requirements.md — Functional, statistical, FinOps, and security specifications.
docs/architecture.md — End-to-end topology, service boundaries, and IAM least-privilege map.
docs/security-and-threat-model.md — Threat model, keyless auth, PII ban, and supply-chain controls.
docs/data-governance.md — Synthetic data design, zero-PII guarantees, class imbalance, and drift injection.
docs/runbook-and-finops.md — Budget alerts, ADR 007 model promotion/rollback, and infra/ teardown runbook.
docs/known-limitations.md — Explicit engineering tradeoffs and scope boundaries.
Architectural Decision Records (docs/decisions/ — 7 ADRs):
001-use-case-synthetic-data-and-finops-architecture.md
002-multi-repo-documentation-mirror-and-devsecops-gates.md
003-deterministic-synthetic-generator-and-schema-contract.md
004-leakage-free-pipeline-pr-auc-gate-and-artifact-integrity.md
005-fastapi-verified-serving-and-nonroot-multistage-docker.md
006-terraform-wif-cloud-run-canary-and-bqml-baseline.md
007-pinned-model-digest-ci-cd-gate-and-health-gated-rollout.md
Operational Hurdles & Root-Cause Logs (docs/hurdles/ — 8 Hurdles):
001-revoked-trivy-action-tag-and-dependabot-pr-ordering.md
002-column-transformer-object-dtype-and-ruff-skew.md
003-symmetric-label-noise-and-pr-auc-collapse.md
004-base-image-pip-vendored-sbom-cves-in-trivy-scan.md
005-overnight-debian-libzstd-cve-in-trivy-container-gate.md
006-default-compute-editor-sa-and-wif-branch-hardening.md
007-cloud-scheduler-proto3-retry-config-drift.md
008-sklearn-minor-version-pickle-skew-and-v020-promotion.md 

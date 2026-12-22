# Google Cloud End-to-End MLOps: Claims & Transaction QA Triage

Cost-controlled GCP MLOps pipeline for **imbalanced claims and transaction exception detection**, running live on a **$0/month steady-state Always Free Tier** architecture in `us-central1`.

- **Live Portfolio & Logbook:** [vraidaten.com/logbook](https://vraidaten.com/logbook/)
- **Author:** Satyajit Chakraborty (Cloud Engineering, Cloud ML & MLOps)

## Architecture Overview

```mermaid
flowchart LR
    G["Generate Zero-PII CSVs"] --> T["Train & Calibrate (PR-AUC Gate)"]
    T --> GCS["GCS models/v0.2.0/ (SHA-256)"]
    GCS -->|"Read-Only Mount + Digest Check"| CR["Cloud Run Gen 2 (FastAPI)"]
    CR --> LOG["Cloud Logging (Zero-PII JSON)"]
    GCS --> DRIFT["Weekly Cloud Run Drift Job (PSI/KS)"]
    DRIFT --> BQ["BigQuery drift_reports"]
```

## System at a Glance

| Layer | Implementation | Key Guardrail |
| :--- | :--- | :--- |
| **Data Contract** | Seeded synthetic QA generator (`generate.py`) | Strict Pydantic v2 `extra="forbid"`, zero PII, ~2% base rate |
| **Model & Registry** | `HistGradientBoostingClassifier` (`v0.2.0`, `scikit-learn 1.10.0`) | 5-fold CV PR-AUC gate (`+0.157` lift, `0.889` ROC-AUC) |
| **Artifact Security** | Out-of-band `EXPECTED_MODEL_SHA256` (`0a6ffb2d47f1`) | Constant-time SHA-256 check before `joblib.load()`; fail-closed `503` |
| **Serving Runtime** | Non-root `python:3.13-slim` container (`uid=10001`) on Cloud Run Gen 2 | IAM-private, read-only GCS FUSE mount, `min=0`, `max=1` |
| **CI/CD & IaC** | 35 Terraform resources (`infra/`), keyless WIF, SHA-pinned Actions | `needs: ci` CD gate, `--no-traffic` startup probe + OIDC `/health` check |
| **Quality & Drift** | `ruff`, `mypy --strict`, `bandit`, `pip-audit`, Trivy, `pytest` | `98%+` coverage; weekly scheduled PSI/KS synthetic drift benchmark to BigQuery |

## Serving API

| Endpoint | Method | Purpose | Status Codes |
| :--- | :--- | :--- | :--- |
| `/health` | `GET` | Readiness probe returning model version and 12-char SHA-256 prefix | `200 OK` when verified; `503` if missing, tampered, or mismatched |
| `/predict` | `POST` | Scores 8-feature `ClaimInput` into `AUTO_PROCESS`, `STANDARD_QA`, or `PRIORITY_ESCALATION` | `200 OK`; `422` on invalid/extra PII fields; `503` if unready |

## Local Quickstart

Run the full DevSecOps suite (`ruff`, `mypy`, `bandit`, `pip-audit`, `detect-secrets`, `pytest`):

```bash
make all
```

Generate synthetic training and drifted datasets locally:

```bash
uv run --isolated python -m claims_triage.generate --n-samples 10000 --seed 42 --output data/claims_train.csv
uv run --isolated python -m claims_triage.generate --n-samples 2000 --seed 99 --drift --output data/claims_drift.csv
```

Train, calibrate thresholds, and export SHA-256 verified artifacts:

```bash
uv run --isolated python -m claims_triage.train --input data/claims_train.csv --output-dir artifacts --seed 42 --model-version 0.2.0
```

Build and run the non-root serving container locally:

```bash
docker build -t claims-triage:local .
docker run --rm -p 8080:8080 -v "$(pwd)/artifacts:/app/artifacts:ro" claims-triage:local
```

## Engineering Documentation (`docs/`)

### Core Specifications (6)
- [Requirements](docs/requirements.md) — Functional, statistical, FinOps, and security targets.
- [Architecture](docs/architecture.md) — Cloud topology, data flow, and least-privilege IAM map.
- [Security & Threat Model](docs/security-and-threat-model.md) — Zero-trust boundaries, supply chain, and mitigations.
- [Data Governance](docs/data-governance.md) — Zero-PII synthetic design, imbalance, and drift injection.
- [Runbook & FinOps](docs/runbook-and-finops.md) — Cost caps, model promotion, rollback, and teardown.
- [Known Limitations](docs/known-limitations.md) — Explicit scope boundaries and tradeoffs.

### Architectural Decision Records (7)
- [ADR 001](docs/decisions/001-use-case-synthetic-data-and-finops-architecture.md) — Use case, synthetic data, and FinOps architecture
- [ADR 002](docs/decisions/002-multi-repo-documentation-mirror-and-devsecops-gates.md) — Multi-repo doc mirror and DevSecOps gates
- [ADR 003](docs/decisions/003-deterministic-synthetic-generator-and-schema-contract.md) — Deterministic generator and schema contract
- [ADR 004](docs/decisions/004-leakage-free-pipeline-pr-auc-gate-and-artifact-integrity.md) — Leakage-free pipeline, PR-AUC gate, and artifact integrity
- [ADR 005](docs/decisions/005-fastapi-verified-serving-and-nonroot-multistage-docker.md) — FastAPI serving and non-root multi-stage Docker
- [ADR 006](docs/decisions/006-terraform-wif-cloud-run-canary-and-bqml-baseline.md) — Terraform, WIF, Cloud Run canary, and BQML baseline
- [ADR 007](docs/decisions/007-pinned-model-digest-ci-cd-gate-and-health-gated-rollout.md) — Pinned model digest, CI-gated CD, and health-gated rollout

### Operational Hurdles (9)
- [Hurdle 001](docs/hurdles/001-revoked-trivy-action-tag-and-dependabot-pr-ordering.md) — Revoked Trivy action tag and Dependabot ordering
- [Hurdle 002](docs/hurdles/002-column-transformer-object-dtype-and-ruff-skew.md) — ColumnTransformer object dtype and Ruff skew
- [Hurdle 003](docs/hurdles/003-symmetric-label-noise-and-pr-auc-collapse.md) — Symmetric label noise and PR-AUC collapse
- [Hurdle 004](docs/hurdles/004-base-image-pip-vendored-sbom-cves-in-trivy-scan.md) — Base image pip-vendored SBOM CVEs
- [Hurdle 005](docs/hurdles/005-overnight-debian-libzstd-cve-in-trivy-container-gate.md) — Overnight Debian `libzstd` CVE in Trivy gate
- [Hurdle 006](docs/hurdles/006-default-compute-editor-sa-and-wif-branch-hardening.md) — Default Compute SA cleanup and WIF branch lock
- [Hurdle 007](docs/hurdles/007-cloud-scheduler-proto3-retry-config-drift.md) — Cloud Scheduler proto3 retry config drift
- [Hurdle 008](docs/hurdles/008-sklearn-minor-version-pickle-skew-and-v020-promotion.md) — `scikit-learn` pickle skew and `v0.2.0` promotion
- [Hurdle 009](docs/hurdles/009-fastapi-nan-500-and-two-edge-psi-collapse.md) — FastAPI `NaN`/`Infinity` 500 crash and two-edge PSI collapse

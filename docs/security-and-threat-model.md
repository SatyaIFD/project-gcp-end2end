# Security Architecture & Threat Model

## 1. Zero-Trust Posture

- **No Static Keys:** Zero GCP JSON keys or `.env` files in Git; CI/CD uses keyless GitHub OIDC WIF locked to `refs/heads/main`.
- **Protected Branch & Gated CD:** `main` requires passing PR checks and up-to-date branches; `cd.yml` enforces `needs: ci` via `workflow_call` before authenticating to GCP.
- **Immutable CI Supply Chain:** Workflows default to `permissions: contents: read` (elevating `id-token: write` only in `deploy`) and pin all third-party Actions to 40-char commit SHAs.

## 2. Threat Model & Controls

| Threat | Primary Controls |
| :--- | :--- |
| **1. Credential Leakage** | Keyless WIF in CI/CD, short-lived local ADC, `.gitignore`, and `detect-secrets` in pre-commit + CI |
| **2. Malformed or PII Payloads** | Pydantic v2 `extra="forbid"`, bounded numeric ranges, enum allowlists (`HTTP 422` before inference) |
| **3. Denial-of-Wallet (DoS)** | IAM-private Cloud Run (`--no-allow-unauthenticated`), `max-instances=1`, BigQuery byte caps, $1/$5/$15 budget alerts |
| **4. Vulnerable Dependencies** | Locked `uv.lock`, SHA-pinned Actions, Dependabot, `pip-audit`, `bandit`, non-root Docker (`uid=10001`), Trivy (`HIGH,CRITICAL`) |
| **5. Accidental PII Storage** | 100% synthetic tabular data with zero identifiers and zero-PII JSON Cloud Logging |
| **6. Model Tampering & Pickle Skew** | Read-only `claims-triage-ci` GCS IAM, fail-closed `EXPECTED_MODEL_SHA256` (`hmac.compare_digest`), `--no-traffic` `/health` gate, coupled `scikit-learn` retraining (`v0.2.0`) |

### Immutable GitHub OIDC Identity Pinning
- The WIF provider `attribute_condition` enforces immutable numeric GitHub claims (`assertion.repository_id == '1467288802'` and `assertion.repository_owner_id == '141507181'`) plus `assertion.ref == 'refs/heads/main'` before federated token issuance, and the `roles/iam.workloadIdentityUser` `principalSet` scopes impersonation to `attribute.repository_id/1467288802`—preventing repository-rename or account-squatting impersonation.

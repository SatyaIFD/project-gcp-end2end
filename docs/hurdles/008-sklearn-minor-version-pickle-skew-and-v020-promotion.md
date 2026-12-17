# Hurdle 008: scikit-learn Minor-Version Pickle Skew & Coupled `v0.2.0` Artifact Promotion

- **Date:** 2026-12-17
- **Scope:** Dependabot PR #29 (`scikit-learn` `1.9.1` -> `1.10.0`), `gs://claims-triage-mlops-mlops-artifacts/models/`, and ADR 007 human-approved promotion flow
- **Severity:** Medium (Unchecked ML dependency merge would introduce 11 cross-version pickle deserialization warnings on live serving startup)

## Symptoms

- Dependabot opened PR #29 bumping `scikit-learn` from `1.9.1` to `1.10.0`. Unit tests passed because `tests/` train fresh temporary artifacts under the PR's runtime version.
- Downloading the live production `models/v0.1.0/model.joblib` (trained on `1.9.1`) and unpickling it locally under the PR #29 environment triggered **11 `InconsistentVersionWarning` alerts** across `StandardScaler`, `FunctionTransformer`, `OneHotEncoder`, `ColumnTransformer`, `LabelEncoder`, `_BinMapper`, `HistGradientBoostingClassifier`, and `Pipeline`.

## Root Cause

- **Artifact–Runtime Coupling:** Serialized `joblib`/pickle estimators embed internal scikit-learn class layouts that are only guaranteed compatible with the exact minor version used during training.
- **Blind Spot in Unit-Only CI:** Because CI trains ephemeral fixtures inside the PR container, automated dependency bumps for ML runtimes do not test backward compatibility against immutable model binaries already stored in GCS.

## Resolution

- **Pre-Merge Local Retrain & Strict Verification:** Checked out the rebased PR #29 branch locally, trained `v0.2.0` on the GCS `claims_train.csv` dataset (`10,000` rows, `seed=42`) under `scikit-learn 1.10.0`, and promoted `InconsistentVersionWarning` to a hard error during reload verification.
- **Deterministic Metric Parity Confirmed:** `v0.2.0` matched `v0.1.0` across all evaluation metrics (`candidate_cv_pr_auc = 0.3254`, `test_pr_auc = 0.3507`, `test_roc_auc = 0.8887`, `test_recall_at_qa = 0.8462`, `test_precision_at_priority = 1.0000`, `passed_quality_gate = true`) with zero deserialization warnings.
- **Live ADR 007 Promotion Boundary:** Uploaded `models/v0.2.0/` to GCS via operator credentials (preserving `models/v0.1.0/` prefix `9176a53f4b91` for rollback), updated GitHub Actions variables `MODEL_VERSION=v0.2.0` and `MODEL_SHA256` (prefix `0a6ffb2d47f1`), and then merged PR #29 (`95fd2a0`).
- **Atomic Health-Gated Cutover:** Hardened CD run `49972144028` verified the new `1.10.0` container and `v0.2.0` digest (`0a6ffb2d47f1`) on a `--no-traffic` candidate revision before shifting 100% live traffic.

## Prevention

- Never auto-merge Dependabot bumps for serialization-coupled ML libraries (`scikit-learn`, `numpy`, `joblib`) without first testing against the live GCS `model.joblib` with `InconsistentVersionWarning` treated as an error.
- Always sequence minor ML runtime upgrades atomically: train and verify new version -> operator upload to GCS -> update `MODEL_VERSION` and `MODEL_SHA256` -> merge dependency PR so a single CD run cuts over cleanly.

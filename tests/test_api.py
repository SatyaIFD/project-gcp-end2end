"""Integration tests for the Claims Triage FastAPI service."""

from __future__ import annotations

import json
import logging
from http import HTTPStatus
from pathlib import Path
from typing import Any

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from claims_triage.api import (
    EXPECTED_MODEL_SHA256_ENV_VAR,
    REQUIRE_PINNED_SHA256_ENV_VAR,
    SHA256_PREFIX_LENGTH,
    _emit_json_log,
    assign_triage_bucket,
    create_app,
)
from claims_triage.generate import generate_claims
from claims_triage.train import (
    METRICS_FILENAME,
    MODEL_FILENAME,
    SHA256_HEX_LENGTH,
    TriageThresholds,
    compute_file_sha256,
    save_model_artifacts,
    train_and_evaluate,
)

SAMPLE_ROWS: int = 1_500
SAMPLE_SPLITS: int = 3
SAMPLE_SEED: int = 42
TEST_MIN_PR_AUC_LIFT: float = -1.0
THRESHOLD_EPSILON: float = 0.05
DEFAULT_STANDARD_QA: float = 0.35
DEFAULT_PRIORITY_ESCALATION: float = 0.80
SAMPLE_CLAIM_AMOUNT: float = 4200.0
SAMPLE_PROCESSING_AGE_HOURS: float = 12.0
SAMPLE_RECONCILIATION_VARIANCE: float = 5.0
SAMPLE_PRIOR_QA_FLAGS: int = 0
SAMPLE_DOCUMENT_COUNT: int = 2
MISMATCHED_SHA256: str = "0" * SHA256_HEX_LENGTH


def _valid_claim_payload() -> dict[str, Any]:
    """Return a valid 8-feature payload matching `ClaimInput`."""
    return {
        "claim_amount": SAMPLE_CLAIM_AMOUNT,
        "processing_age_hours": SAMPLE_PROCESSING_AGE_HOURS,
        "reconciliation_variance": SAMPLE_RECONCILIATION_VARIANCE,
        "prior_qa_flags": SAMPLE_PRIOR_QA_FLAGS,
        "document_count": SAMPLE_DOCUMENT_COUNT,
        "submission_channel": "portal",
        "auth_doc_verified": True,
        "domain_type": "healthcare_claim",
    }


@pytest.fixture
def trained_artifacts_dir(tmp_path: Path) -> Path:
    """Train a compact model and save verified artifacts in a temp directory."""
    output_dir = tmp_path / "artifacts"
    records = generate_claims(n_samples=SAMPLE_ROWS, seed=SAMPLE_SEED)
    pipeline, report = train_and_evaluate(
        records,
        seed=SAMPLE_SEED,
        n_splits=SAMPLE_SPLITS,
        min_pr_auc_lift=TEST_MIN_PR_AUC_LIFT,
    )
    save_model_artifacts(
        pipeline,
        report,
        output_dir,
        training_rows=len(records),
        seed=SAMPLE_SEED,
    )
    return output_dir


def test_assign_triage_bucket_boundaries() -> None:
    """Verify bucket assignment across sub-threshold, exact, and elevated values."""
    thresholds = TriageThresholds(
        standard_qa=DEFAULT_STANDARD_QA,
        priority_escalation=DEFAULT_PRIORITY_ESCALATION,
    )

    assert (
        assign_triage_bucket(thresholds.standard_qa - THRESHOLD_EPSILON, thresholds)
        == "AUTO_PROCESS"
    )
    assert assign_triage_bucket(thresholds.standard_qa, thresholds) == "STANDARD_QA"
    assert (
        assign_triage_bucket(
            thresholds.standard_qa + THRESHOLD_EPSILON,
            thresholds,
        )
        == "STANDARD_QA"
    )
    assert (
        assign_triage_bucket(
            thresholds.priority_escalation - THRESHOLD_EPSILON,
            thresholds,
        )
        == "STANDARD_QA"
    )
    assert (
        assign_triage_bucket(thresholds.priority_escalation, thresholds)
        == "PRIORITY_ESCALATION"
    )
    assert (
        assign_triage_bucket(
            thresholds.priority_escalation + THRESHOLD_EPSILON,
            thresholds,
        )
        == "PRIORITY_ESCALATION"
    )


def test_health_and_predict_with_verified_artifact(
    trained_artifacts_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify `/health`, `/predict`, and structured prediction logging when ready."""
    app = create_app(trained_artifacts_dir)

    with TestClient(app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == status.HTTP_200_OK
        health_data = health_response.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert isinstance(health_data["model_version"], str)
        assert len(health_data["model_sha256_prefix"]) == SHA256_PREFIX_LENGTH

        with caplog.at_level(logging.INFO):
            predict_response = client.post("/predict", json=_valid_claim_payload())

        assert predict_response.status_code == status.HTTP_200_OK
        pred_data = predict_response.json()
        assert 0.0 <= pred_data["exception_probability"] <= 1.0
        assert pred_data["triage_bucket"] in {
            "AUTO_PROCESS",
            "STANDARD_QA",
            "PRIORITY_ESCALATION",
        }
        assert pred_data["model_version"] == health_data["model_version"]
        assert (
            0.0
            < pred_data["standard_qa_threshold"]
            < pred_data["priority_escalation_threshold"]
            < 1.0
        )

    logged_events = [
        json.loads(record.message)
        for record in caplog.records
        if record.message.startswith("{")
    ]
    prediction_logs = [
        event for event in logged_events if event.get("event") == "prediction_served"
    ]
    assert len(prediction_logs) == 1
    assert prediction_logs[0]["model_version"] == health_data["model_version"]
    assert prediction_logs[0]["triage_bucket"] == pred_data["triage_bucket"]
    assert "latency_ms" in prediction_logs[0]


def test_expected_model_sha256_env_matching_returns_200(
    trained_artifacts_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `/health` returns 200 when `EXPECTED_MODEL_SHA256` matches artifact."""
    actual_sha256 = compute_file_sha256(trained_artifacts_dir / MODEL_FILENAME)
    monkeypatch.setenv(EXPECTED_MODEL_SHA256_ENV_VAR, actual_sha256)

    app = create_app(trained_artifacts_dir)
    with TestClient(app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == status.HTTP_200_OK
        assert health_response.json()["model_loaded"] is True


def test_expected_model_sha256_env_mismatch_returns_503(
    trained_artifacts_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mismatched `EXPECTED_MODEL_SHA256` returns 503 on endpoints."""
    actual_sha256 = compute_file_sha256(trained_artifacts_dir / MODEL_FILENAME)
    different_sha256 = (
        MISMATCHED_SHA256
        if actual_sha256 != MISMATCHED_SHA256
        else "1" * SHA256_HEX_LENGTH
    )
    monkeypatch.setenv(EXPECTED_MODEL_SHA256_ENV_VAR, different_sha256)

    app = create_app(trained_artifacts_dir)
    with TestClient(app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert health_response.json()["model_loaded"] is False

        predict_response = client.post("/predict", json=_valid_claim_payload())
        assert predict_response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


def test_swapped_manifest_with_matching_pinned_sha256_returns_503(
    trained_artifacts_dir: Path,
) -> None:
    """Verify updating both `model.joblib` and `metrics.json` fails pinned check."""
    original_sha256 = compute_file_sha256(trained_artifacts_dir / MODEL_FILENAME)
    model_path = trained_artifacts_dir / MODEL_FILENAME
    with model_path.open("ab") as handle:
        handle.write(b"tampered")
    tampered_sha256 = compute_file_sha256(model_path)

    metrics_path = trained_artifacts_dir / METRICS_FILENAME
    manifest = json.loads(metrics_path.read_text(encoding="utf-8"))
    manifest["model_sha256"] = tampered_sha256
    metrics_path.write_text(json.dumps(manifest), encoding="utf-8")

    app = create_app(trained_artifacts_dir, expected_sha256=original_sha256)
    with TestClient(app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert health_response.json()["model_loaded"] is False


def test_require_pinned_sha256_fails_closed_when_unset(
    trained_artifacts_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `REQUIRE_PINNED_SHA256=true` returns 503 when digest is missing."""
    monkeypatch.setenv(REQUIRE_PINNED_SHA256_ENV_VAR, "true")
    monkeypatch.delenv(EXPECTED_MODEL_SHA256_ENV_VAR, raising=False)

    app = create_app(trained_artifacts_dir)
    with TestClient(app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert health_response.json()["model_loaded"] is False

        predict_response = client.post("/predict", json=_valid_claim_payload())
        assert predict_response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


def test_predict_rejects_pii_and_target_label_with_422(
    trained_artifacts_dir: Path,
) -> None:
    """Verify `/predict` rejects extra PII attributes and leaked target labels."""
    app = create_app(trained_artifacts_dir)

    with TestClient(app) as client:
        pii_payload = {**_valid_claim_payload(), "customer_email": "user@example.com"}
        pii_response = client.post("/predict", json=pii_payload)
        assert pii_response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

        target_payload = {**_valid_claim_payload(), "is_exception": 1}
        target_response = client.post("/predict", json=target_payload)
        assert target_response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_missing_artifact_returns_503_not_ready(tmp_path: Path) -> None:
    """Verify missing artifacts surface 503 on both `/health` and `/predict`."""
    missing_dir = tmp_path / "missing_artifacts"
    app = create_app(missing_dir)

    with TestClient(app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        health_data = health_response.json()
        assert health_data["status"] == "not_ready"
        assert health_data["model_loaded"] is False

        predict_response = client.post("/predict", json=_valid_claim_payload())
        assert predict_response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


def test_tampered_artifact_fails_sha256_and_blocks_serving(
    trained_artifacts_dir: Path,
) -> None:
    """Verify corrupted model binaries fail SHA-256 verification and stay unserved."""
    model_path = trained_artifacts_dir / "model.joblib"
    with model_path.open("ab") as handle:
        handle.write(b"x")

    app = create_app(trained_artifacts_dir)

    with TestClient(app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert health_response.json()["model_loaded"] is False

        predict_response = client.post("/predict", json=_valid_claim_payload())
        assert predict_response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


@pytest.mark.parametrize("bad_value", ["NaN", "Infinity", "-Infinity"])
def test_predict_rejects_non_finite_json_numbers_with_422(
    trained_artifacts_dir: Path,
    bad_value: str,
) -> None:
    """Verify non-finite JSON floats return 422 without echoing raw input."""
    app = create_app(artifacts_dir=trained_artifacts_dir)
    raw_payload = (
        '{"claim_amount": '
        + bad_value
        + ', "processing_age_hours": 12.0, "reconciliation_variance": 5.0, '
        '"prior_qa_flags": 0, "document_count": 2, "submission_channel": "portal", '
        '"auth_doc_verified": true, "domain_type": "healthcare_claim"}'
    )
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            content=raw_payload,
            headers={"content-type": "application/json"},
        )
    assert response.status_code == int(HTTPStatus.UNPROCESSABLE_ENTITY)
    body = response.json()
    assert "detail" in body
    assert all("input" not in err for err in body["detail"])


def test_emit_json_log_includes_cloud_logging_severity(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify structured JSON logs include top-level severity for Cloud Logging."""
    with caplog.at_level(logging.INFO):
        _emit_json_log(logging.ERROR, {"event": "probe_error"})
    parsed = json.loads(caplog.records[-1].getMessage())
    assert parsed["severity"] == "ERROR"
    assert parsed["event"] == "probe_error"


def test_lifespan_fails_closed_on_corrupt_pickle(
    trained_artifacts_dir: Path,
) -> None:
    """Corrupt pickle bytes with a matching SHA-256 fail closed with HTTP 503."""
    model_path = trained_artifacts_dir / MODEL_FILENAME
    metrics_path = trained_artifacts_dir / METRICS_FILENAME
    model_path.write_bytes(b"not-a-valid-pickle-stream")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["model_sha256"] = compute_file_sha256(model_path)
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    app = create_app(artifacts_dir=trained_artifacts_dir)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        pred = client.post("/predict", json=_valid_claim_payload())
        assert pred.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


def test_predict_rejects_non_finite_probability(
    trained_artifacts_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-finite model probabilities return HTTP 500 instead of AUTO_PROCESS."""
    import numpy as np
    from sklearn.pipeline import Pipeline

    def _nan_predict_proba(self: Pipeline, x: object) -> object:
        return np.array([[0.0, float("nan")]], dtype=np.float64)

    monkeypatch.setattr(Pipeline, "predict_proba", _nan_predict_proba)

    app = create_app(artifacts_dir=trained_artifacts_dir)
    with TestClient(app) as client:
        response = client.post("/predict", json=_valid_claim_payload())
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert "non-finite" in response.json()["detail"].lower()

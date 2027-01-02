from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from claims_triage.features import records_to_feature_matrix
from claims_triage.generate import generate_claims, write_claims_csv
from claims_triage.train import (
    DEFAULT_SEED,
    METRICS_FILENAME,
    MIN_LIFT,
    MIN_METRIC,
    MODEL_FILENAME,
    SHA256_HEX_LENGTH,
    ArtifactIntegrityError,
    QualityGateError,
    TriageThresholds,
    build_baseline_pipeline,
    build_candidate_pipeline,
    calibrate_triage_thresholds,
    compute_file_sha256,
    evaluate_cv_pr_auc,
    load_verified_artifact,
    main,
    save_model_artifacts,
    train_and_evaluate,
)

SAMPLE_COUNT: int = 1500
CV_SPLITS: int = 3
ALTERNATE_SHA256: str = "0" * SHA256_HEX_LENGTH


def test_triage_thresholds_ordering_and_extra_forbid() -> None:
    valid_qa = 0.25
    valid_priority = 0.75
    thresholds = TriageThresholds(
        standard_qa=valid_qa,
        priority_escalation=valid_priority,
    )
    assert thresholds.standard_qa == valid_qa
    assert thresholds.priority_escalation == valid_priority

    equal_threshold = 0.6
    with pytest.raises(ValidationError):
        TriageThresholds(
            standard_qa=equal_threshold,
            priority_escalation=equal_threshold,
        )

    inverted_qa = 0.6
    inverted_priority = 0.4
    with pytest.raises(ValidationError):
        TriageThresholds(
            standard_qa=inverted_qa,
            priority_escalation=inverted_priority,
        )

    with pytest.raises(ValidationError):
        TriageThresholds.model_validate(
            {
                "standard_qa": valid_qa,
                "priority_escalation": valid_priority,
                "unexpected_field": 0.9,
            }
        )


def test_evaluate_cv_pr_auc_rejects_invalid_splits() -> None:
    sample_count = 20
    invalid_splits = 1
    records = generate_claims(n_samples=sample_count, seed=DEFAULT_SEED)
    x_data, y_data = records_to_feature_matrix(records)
    pipeline = build_baseline_pipeline(seed=DEFAULT_SEED)

    with pytest.raises(ValueError, match="n_splits"):
        evaluate_cv_pr_auc(
            pipeline,
            x_data,
            y_data,
            n_splits=invalid_splits,
            seed=DEFAULT_SEED,
        )


def test_baseline_and_candidate_cv_pr_auc_scores_realistic() -> None:
    records = generate_claims(n_samples=SAMPLE_COUNT, seed=DEFAULT_SEED)
    x_data, y_data = records_to_feature_matrix(records)

    baseline_score = evaluate_cv_pr_auc(
        build_baseline_pipeline(seed=DEFAULT_SEED),
        x_data,
        y_data,
        n_splits=CV_SPLITS,
        seed=DEFAULT_SEED,
    )
    candidate_score = evaluate_cv_pr_auc(
        build_candidate_pipeline(seed=DEFAULT_SEED),
        x_data,
        y_data,
        n_splits=CV_SPLITS,
        seed=DEFAULT_SEED,
    )

    assert MIN_METRIC < baseline_score < 1.0
    assert MIN_METRIC < candidate_score < 1.0


def test_calibrate_triage_thresholds_valid_and_fallbacks() -> None:
    y_val = np.asarray([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    y_prob = np.asarray(
        [0.05, 0.12, 0.18, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85, 0.95],
        dtype=np.float64,
    )

    thresholds = calibrate_triage_thresholds(y_val, y_prob)
    assert MIN_METRIC < thresholds.standard_qa < thresholds.priority_escalation < 1.0

    impossible_precision = 1.01
    fallback_thresholds = calibrate_triage_thresholds(
        y_val,
        y_prob,
        min_priority_precision=impossible_precision,
    )
    assert (
        MIN_METRIC
        < fallback_thresholds.standard_qa
        < fallback_thresholds.priority_escalation
        < 1.0
    )

    with pytest.raises(ValueError, match="non-empty"):
        calibrate_triage_thresholds(
            np.asarray([], dtype=np.int64),
            np.asarray([], dtype=np.float64),
        )

    single_class_y = np.asarray([0, 0, 0, 0], dtype=np.int64)
    single_class_prob = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    with pytest.raises(ValueError, match="both classes"):
        calibrate_triage_thresholds(single_class_y, single_class_prob)


def test_train_and_evaluate_returns_valid_report_and_fitted_pipeline() -> None:
    fresh_sample_count = 5
    fresh_seed = 99
    records = generate_claims(n_samples=SAMPLE_COUNT, seed=DEFAULT_SEED)

    pipeline, report = train_and_evaluate(
        records,
        seed=DEFAULT_SEED,
        n_splits=CV_SPLITS,
        min_pr_auc_lift=MIN_LIFT,
        enforce_gate=True,
    )

    assert report.passed_quality_gate is True
    assert MIN_METRIC < report.test_pr_auc < 1.0
    assert MIN_METRIC < report.test_roc_auc < 1.0
    assert (
        MIN_METRIC
        < report.thresholds.standard_qa
        < report.thresholds.priority_escalation
        < 1.0
    )

    fresh_records = generate_claims(n_samples=fresh_sample_count, seed=fresh_seed)
    x_fresh, _ = records_to_feature_matrix(fresh_records)
    probs = pipeline.predict_proba(x_fresh)
    assert probs.shape == (fresh_sample_count, 2)


def test_train_and_evaluate_quality_gate_blocks_unmet_lift() -> None:
    strict_lift = 0.95
    records = generate_claims(n_samples=SAMPLE_COUNT, seed=DEFAULT_SEED)

    with pytest.raises(QualityGateError, match="quality gate"):
        train_and_evaluate(
            records,
            seed=DEFAULT_SEED,
            n_splits=CV_SPLITS,
            min_pr_auc_lift=strict_lift,
            enforce_gate=True,
        )


def test_train_and_evaluate_enforce_gate_false_records_failure() -> None:
    strict_lift = 0.95
    records = generate_claims(n_samples=SAMPLE_COUNT, seed=DEFAULT_SEED)

    pipeline, report = train_and_evaluate(
        records,
        seed=DEFAULT_SEED,
        n_splits=CV_SPLITS,
        min_pr_auc_lift=strict_lift,
        enforce_gate=False,
    )

    assert report.passed_quality_gate is False
    assert pipeline is not None


def test_save_and_load_verified_artifact_roundtrip(tmp_path: Path) -> None:
    records = generate_claims(n_samples=SAMPLE_COUNT, seed=DEFAULT_SEED)
    pipeline, report = train_and_evaluate(
        records,
        seed=DEFAULT_SEED,
        n_splits=CV_SPLITS,
        min_pr_auc_lift=MIN_LIFT,
        enforce_gate=True,
    )

    artifacts_dir = tmp_path / "artifacts"
    metadata = save_model_artifacts(
        pipeline,
        report,
        artifacts_dir,
        training_rows=SAMPLE_COUNT,
        seed=DEFAULT_SEED,
    )

    model_path = artifacts_dir / MODEL_FILENAME
    assert metadata.model_sha256 == compute_file_sha256(model_path)

    reloaded_pipeline, reloaded_metadata = load_verified_artifact(artifacts_dir)
    assert reloaded_metadata.model_sha256 == metadata.model_sha256

    x_sample, _ = records_to_feature_matrix(records[:10])
    orig_probs = pipeline.predict_proba(x_sample)
    reloaded_probs = reloaded_pipeline.predict_proba(x_sample)
    assert np.allclose(orig_probs, reloaded_probs)


def test_load_verified_artifact_accepts_normalized_expected_sha256(
    tmp_path: Path,
) -> None:
    records = generate_claims(n_samples=SAMPLE_COUNT, seed=DEFAULT_SEED)
    pipeline, report = train_and_evaluate(
        records,
        seed=DEFAULT_SEED,
        n_splits=CV_SPLITS,
        min_pr_auc_lift=MIN_LIFT,
        enforce_gate=True,
    )

    artifacts_dir = tmp_path / "artifacts"
    metadata = save_model_artifacts(
        pipeline,
        report,
        artifacts_dir,
        training_rows=SAMPLE_COUNT,
        seed=DEFAULT_SEED,
    )

    padded_uppercase_digest = f"  {metadata.model_sha256.upper()} \n"
    reloaded_pipeline, reloaded_metadata = load_verified_artifact(
        artifacts_dir,
        expected_sha256=padded_uppercase_digest,
    )
    assert reloaded_metadata.model_sha256 == metadata.model_sha256
    assert reloaded_pipeline is not None


def test_load_verified_artifact_detects_tampering(tmp_path: Path) -> None:
    records = generate_claims(n_samples=SAMPLE_COUNT, seed=DEFAULT_SEED)
    pipeline, report = train_and_evaluate(
        records,
        seed=DEFAULT_SEED,
        n_splits=CV_SPLITS,
        min_pr_auc_lift=MIN_LIFT,
        enforce_gate=True,
    )

    artifacts_dir = tmp_path / "artifacts"
    save_model_artifacts(
        pipeline,
        report,
        artifacts_dir,
        training_rows=SAMPLE_COUNT,
        seed=DEFAULT_SEED,
    )

    model_path = artifacts_dir / MODEL_FILENAME
    with model_path.open("ab") as handle:
        handle.write(b"x")

    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        load_verified_artifact(artifacts_dir)


def test_load_verified_artifact_blocks_swapped_manifest_against_expected_sha256(
    tmp_path: Path,
) -> None:
    records = generate_claims(n_samples=SAMPLE_COUNT, seed=DEFAULT_SEED)
    pipeline, report = train_and_evaluate(
        records,
        seed=DEFAULT_SEED,
        n_splits=CV_SPLITS,
        min_pr_auc_lift=MIN_LIFT,
        enforce_gate=True,
    )

    artifacts_dir = tmp_path / "artifacts"
    metadata = save_model_artifacts(
        pipeline,
        report,
        artifacts_dir,
        training_rows=SAMPLE_COUNT,
        seed=DEFAULT_SEED,
    )
    original_sha256 = metadata.model_sha256

    model_path = artifacts_dir / MODEL_FILENAME
    with model_path.open("ab") as handle:
        handle.write(b"tampered")
    tampered_sha256 = compute_file_sha256(model_path)

    metrics_path = artifacts_dir / METRICS_FILENAME
    manifest_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    manifest_payload["model_sha256"] = tampered_sha256
    metrics_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="pinned SHA-256 mismatch"):
        load_verified_artifact(artifacts_dir, expected_sha256=original_sha256)


def test_load_verified_artifact_rejects_mismatched_and_malformed_expected_sha256(
    tmp_path: Path,
) -> None:
    records = generate_claims(n_samples=SAMPLE_COUNT, seed=DEFAULT_SEED)
    pipeline, report = train_and_evaluate(
        records,
        seed=DEFAULT_SEED,
        n_splits=CV_SPLITS,
        min_pr_auc_lift=MIN_LIFT,
        enforce_gate=True,
    )

    artifacts_dir = tmp_path / "artifacts"
    metadata = save_model_artifacts(
        pipeline,
        report,
        artifacts_dir,
        training_rows=SAMPLE_COUNT,
        seed=DEFAULT_SEED,
    )
    different_sha256 = (
        ALTERNATE_SHA256
        if metadata.model_sha256 != ALTERNATE_SHA256
        else "1" * SHA256_HEX_LENGTH
    )

    with pytest.raises(ArtifactIntegrityError, match="pinned SHA-256 mismatch"):
        load_verified_artifact(artifacts_dir, expected_sha256=different_sha256)

    for malformed in ("", "   ", "not-a-valid-sha", "g" * 64, "abcd"):
        with pytest.raises(ArtifactIntegrityError, match="Invalid expected SHA-256"):
            load_verified_artifact(artifacts_dir, expected_sha256=malformed)


def test_load_verified_artifact_blocks_path_traversal(tmp_path: Path) -> None:
    records = generate_claims(n_samples=SAMPLE_COUNT, seed=DEFAULT_SEED)
    pipeline, report = train_and_evaluate(
        records,
        seed=DEFAULT_SEED,
        n_splits=CV_SPLITS,
        min_pr_auc_lift=MIN_LIFT,
        enforce_gate=True,
    )

    artifacts_dir = tmp_path / "artifacts"
    save_model_artifacts(
        pipeline,
        report,
        artifacts_dir,
        training_rows=SAMPLE_COUNT,
        seed=DEFAULT_SEED,
    )

    metrics_path = artifacts_dir / METRICS_FILENAME
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    payload["model_filename"] = "../outside.joblib"
    metrics_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="escapes artifacts directory"):
        load_verified_artifact(artifacts_dir)


def test_cli_main_trains_saves_artifacts_and_logs_json(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    records = generate_claims(n_samples=SAMPLE_COUNT, seed=DEFAULT_SEED)
    csv_path = tmp_path / "train.csv"
    write_claims_csv(records, csv_path)
    out_dir = tmp_path / "out_artifacts"

    with caplog.at_level(logging.INFO):
        metadata = main(
            [
                "--input",
                str(csv_path),
                "--output-dir",
                str(out_dir),
                "--n-splits",
                str(CV_SPLITS),
                "--min-pr-auc-lift",
                str(MIN_LIFT),
            ]
        )

    assert (out_dir / MODEL_FILENAME).exists()
    assert (out_dir / METRICS_FILENAME).exists()

    log_payload = json.loads(caplog.records[-1].message)
    assert log_payload["event"] == "model_trained_and_saved"
    assert log_payload["model_sha256"] == metadata.model_sha256


def test_read_and_verify_model_bytes_rejects_oversized_artifact(tmp_path: Path) -> None:
    """Single-read verifier rejects artifacts exceeding the configured byte cap."""
    from claims_triage.train import _read_and_verify_model_bytes

    max_bytes = 16
    artifact = tmp_path / "oversized.joblib"
    payload = b"x" * (max_bytes + 1)
    artifact.write_bytes(payload)

    with pytest.raises(ArtifactIntegrityError, match="exceeds maximum allowed size"):
        _read_and_verify_model_bytes(
            artifact,
            "0" * 64,
            max_bytes=max_bytes,
        )

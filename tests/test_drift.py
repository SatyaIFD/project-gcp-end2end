"""Unit and integration tests for claims_triage.drift."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from claims_triage.drift import (
    DriftReport,
    compute_categorical_psi,
    compute_drift_report,
    compute_ks_test,
    compute_numeric_psi,
)
from claims_triage.features import ALL_FEATURES, TARGET_COLUMN

NEAR_ZERO_PSI_MAX: float = 1e-4
NEAR_ZERO_KS_MAX: float = 1e-2
DRIFT_PSI_MIN: float = 0.25
HIGH_P_VALUE_MAX: float = 0.01
SAMPLE_ROWS: int = 60


def test_identical_numeric_distributions_ok() -> None:
    """Identical numeric arrays produce near-zero PSI, low KS stat, and OK status."""
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=100.0, scale=15.0, size=1000)
    cur = ref.copy()

    psi = compute_numeric_psi(ref, cur)
    ks_stat, ks_pval = compute_ks_test(ref, cur)

    assert 0.0 <= psi < NEAR_ZERO_PSI_MAX
    assert 0.0 <= ks_stat < NEAR_ZERO_KS_MAX
    assert 0.0 <= ks_pval <= 1.0


def test_strongly_shifted_numeric_distributions_drift_alert() -> None:
    """Strongly shifted numeric arrays produce PSI >= 0.25 and low KS p-value."""
    rng = np.random.default_rng(123)
    ref = rng.normal(loc=500.0, scale=50.0, size=500)
    cur = rng.normal(loc=50000.0, scale=5000.0, size=500)

    psi = compute_numeric_psi(ref, cur)
    ks_stat, ks_pval = compute_ks_test(ref, cur)

    assert psi >= DRIFT_PSI_MIN
    assert 0.0 < ks_stat <= 1.0
    assert ks_pval < HIGH_P_VALUE_MAX


def test_categorical_psi_with_unseen_category() -> None:
    """Categorical PSI handles unseen categories cleanly without NaN or errors."""
    reference = ["portal", "api", "batch_file"] * 30
    current = ["manual_email", "unseen_channel"] * 45

    psi = compute_categorical_psi(reference, current)

    assert np.isfinite(psi)
    assert psi > DRIFT_PSI_MIN


def test_empty_inputs_raise_value_error() -> None:
    """Empty numeric arrays or category sequences raise ValueError."""
    empty_arr = np.array([], dtype=np.float64)
    non_empty_arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    with pytest.raises(ValueError, match="non-empty"):
        compute_numeric_psi(empty_arr, non_empty_arr)

    with pytest.raises(ValueError, match="non-empty"):
        compute_numeric_psi(non_empty_arr, empty_arr)

    with pytest.raises(ValueError, match="non-empty"):
        compute_ks_test(empty_arr, non_empty_arr)

    with pytest.raises(ValueError, match="non-empty"):
        compute_categorical_psi([], ["portal"])


def test_compute_drift_report_end_to_end(tmp_path: Path) -> None:
    """End-to-end report validates schema, serialization, and overall_status."""
    ref_csv = tmp_path / "ref.csv"
    cur_csv = tmp_path / "cur.csv"

    header = [*ALL_FEATURES, TARGET_COLUMN]

    ref_rows = [
        {
            "claim_amount": str(1000.0 + idx * 10.0),
            "processing_age_hours": str(12.0 + (idx % 24)),
            "reconciliation_variance": "0.0",
            "prior_qa_flags": str(idx % 2),
            "document_count": str(2 + (idx % 3)),
            "submission_channel": "portal" if idx % 2 == 0 else "api",
            "auth_doc_verified": "True",
            "domain_type": "pension_contribution",
            TARGET_COLUMN: "0",
        }
        for idx in range(SAMPLE_ROWS)
    ]

    cur_rows = [
        {
            "claim_amount": str(250000.0 + idx * 5000.0),
            "processing_age_hours": str(400.0 + (idx % 100)),
            "reconciliation_variance": str(15000.0 + idx * 200.0),
            "prior_qa_flags": str(10 + (idx % 5)),
            "document_count": str(15 + (idx % 5)),
            "submission_channel": "manual_email",
            "auth_doc_verified": "False",
            "domain_type": "healthcare_claim",
            TARGET_COLUMN: "1" if idx % 5 == 0 else "0",
        }
        for idx in range(SAMPLE_ROWS)
    ]

    for path, rows in ((ref_csv, ref_rows), (cur_csv, cur_rows)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)

    report = compute_drift_report(ref_csv, cur_csv)

    assert isinstance(report, DriftReport)
    assert report.reference_rows == SAMPLE_ROWS
    assert report.current_rows == SAMPLE_ROWS
    assert report.overall_status == "DRIFT_ALERT"
    assert len(report.drifted_features) > 0
    assert len(report.features) == len(ALL_FEATURES)

    serialized = report.model_dump(mode="json")
    round_tripped = DriftReport.model_validate(json.loads(json.dumps(serialized)))
    assert round_tripped.overall_status == "DRIFT_ALERT"

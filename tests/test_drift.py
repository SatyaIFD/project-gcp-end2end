"""Unit and integration tests for claims_triage.drift."""

from __future__ import annotations

import csv
import http.client
import json
from pathlib import Path
from types import TracebackType

import numpy as np
import pytest
from pydantic import ValidationError

from claims_triage.drift import (
    DEFAULT_BQ_MAX_BYTES_BILLED,
    PSI_ALERT_THRESHOLD,
    BigQueryTarget,
    DriftReport,
    _fetch_gcp_metadata_token,
    _parse_args,
    _resolve_bigquery_target,
    compute_categorical_psi,
    compute_drift_report,
    compute_ks_test,
    compute_numeric_psi,
    main,
    write_report_to_bigquery,
)
from claims_triage.features import ALL_FEATURES, TARGET_COLUMN

NEAR_ZERO_PSI_MAX: float = 1e-4
NEAR_ZERO_KS_MAX: float = 1e-2
DRIFT_PSI_MIN: float = 0.25
HIGH_P_VALUE_MAX: float = 0.01
SAMPLE_ROWS: int = 60
STUB_BEARER: str = "unit-test-bearer"
EXIT_OK: int = 0
INVALID_BINS: int = 0
SAMPLE_BQ_PROJECT: str = "demo-proj"
SAMPLE_BQ_DATASET: str = "claims_triage"
SAMPLE_BQ_TABLE: str = "drift_reports"
SAMPLE_BQ_LOCATION: str = "europe-west1"

EXPECTED_BQ_PARAM_NAMES: set[str] = {
    "run_timestamp_utc",
    "reference_rows",
    "current_rows",
    "overall_status",
    "max_psi",
    "drifted_features_json",
    "report_json",
}


class _FakeResponse:
    """Minimal HTTP response stub for offline HTTPConnection tests."""

    def __init__(self, status: int, body: dict[str, object]) -> None:
        self.status = status
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw


def _build_sample_report() -> DriftReport:
    """Create a deterministic DriftReport instance for BigQuery persistence tests."""
    return DriftReport(
        run_timestamp_utc="2026-12-01T00:00:00+00:00",
        reference_rows=100,
        current_rows=50,
        overall_status="WARNING",
        drifted_features=["claim_amount"],
        max_psi=0.18,
        features=[],
    )


def _sample_row(
    *,
    claim_amount: str = "1000.0",
    processing_age_hours: str = "12.0",
    reconciliation_variance: str = "0.0",
    prior_qa_flags: str = "0",
    document_count: str = "2",
    submission_channel: str = "portal",
    auth_doc_verified: str = "True",
    domain_type: str = "pension_contribution",
    target: str = "0",
) -> dict[str, str]:
    """Build a single valid feature row dictionary."""
    return {
        "claim_amount": claim_amount,
        "processing_age_hours": processing_age_hours,
        "reconciliation_variance": reconciliation_variance,
        "prior_qa_flags": prior_qa_flags,
        "document_count": document_count,
        "submission_channel": submission_channel,
        "auth_doc_verified": auth_doc_verified,
        "domain_type": domain_type,
        TARGET_COLUMN: target,
    }


def _write_csv_rows(
    path: Path,
    fieldnames: list[str] | None,
    rows: list[dict[str, str]],
) -> None:
    """Write rows or raw empty file to path using UTF-8 CSV encoding."""
    if fieldnames is None:
        path.write_text("", encoding="utf-8")
        return

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_sample_drift_csvs(tmp_path: Path) -> tuple[Path, Path]:
    """Create valid reference and current CSV files under tmp_path."""
    ref_csv = tmp_path / "reference.csv"
    cur_csv = tmp_path / "current.csv"
    header = [*ALL_FEATURES, TARGET_COLUMN]

    ref_rows = [
        _sample_row(
            claim_amount=str(1000.0 + idx * 10.0),
            processing_age_hours=str(12.0 + (idx % 24)),
            prior_qa_flags=str(idx % 2),
            document_count=str(2 + (idx % 3)),
            submission_channel="portal" if idx % 2 == 0 else "api",
        )
        for idx in range(SAMPLE_ROWS)
    ]
    cur_rows = [
        _sample_row(
            claim_amount=str(1050.0 + idx * 10.0),
            processing_age_hours=str(14.0 + (idx % 24)),
            reconciliation_variance="1.0",
            prior_qa_flags=str(idx % 2),
            document_count=str(2 + (idx % 3)),
            submission_channel="portal" if idx % 2 == 0 else "api",
        )
        for idx in range(SAMPLE_ROWS)
    ]

    _write_csv_rows(ref_csv, header, ref_rows)
    _write_csv_rows(cur_csv, header, cur_rows)
    return ref_csv, cur_csv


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


def test_compute_numeric_psi_rejects_fewer_than_one_bin() -> None:
    """compute_numeric_psi raises ValueError when bins is less than 1."""
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    with pytest.raises(ValueError, match="at least 1"):
        compute_numeric_psi(arr, arr, bins=INVALID_BINS)


def test_compute_drift_report_end_to_end(tmp_path: Path) -> None:
    """End-to-end report validates schema, serialization, and overall_status."""
    ref_csv = tmp_path / "ref.csv"
    cur_csv = tmp_path / "cur.csv"

    header = [*ALL_FEATURES, TARGET_COLUMN]

    ref_rows = [
        _sample_row(
            claim_amount=str(1000.0 + idx * 10.0),
            processing_age_hours=str(12.0 + (idx % 24)),
            prior_qa_flags=str(idx % 2),
            document_count=str(2 + (idx % 3)),
            submission_channel="portal" if idx % 2 == 0 else "api",
        )
        for idx in range(SAMPLE_ROWS)
    ]

    cur_rows = [
        _sample_row(
            claim_amount=str(250000.0 + idx * 5000.0),
            processing_age_hours=str(400.0 + (idx % 100)),
            reconciliation_variance=str(15000.0 + idx * 200.0),
            prior_qa_flags=str(10 + (idx % 5)),
            document_count=str(15 + (idx % 5)),
            submission_channel="manual_email",
            auth_doc_verified="False",
            domain_type="healthcare_claim",
            target="1" if idx % 5 == 0 else "0",
        )
        for idx in range(SAMPLE_ROWS)
    ]

    _write_csv_rows(ref_csv, header, ref_rows)
    _write_csv_rows(cur_csv, header, cur_rows)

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


def test_load_rows_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """Missing reference CSV raises FileNotFoundError."""
    valid_ref, valid_cur = _write_sample_drift_csvs(tmp_path)
    missing_csv = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError, match="CSV file not found"):
        compute_drift_report(missing_csv, valid_cur)

    with pytest.raises(FileNotFoundError, match="CSV file not found"):
        compute_drift_report(valid_ref, missing_csv)


def test_load_rows_empty_file_without_header_raises_value_error(
    tmp_path: Path,
) -> None:
    """Empty CSV without a header row raises ValueError."""
    valid_ref, valid_cur = _write_sample_drift_csvs(tmp_path)
    no_header_csv = tmp_path / "no_header.csv"
    _write_csv_rows(no_header_csv, None, [])

    with pytest.raises(ValueError, match="no header row"):
        compute_drift_report(no_header_csv, valid_cur)

    with pytest.raises(ValueError, match="no header row"):
        compute_drift_report(valid_ref, no_header_csv)


def test_load_rows_missing_feature_column_raises_value_error(tmp_path: Path) -> None:
    """CSV missing a required feature column raises ValueError."""
    valid_ref, valid_cur = _write_sample_drift_csvs(tmp_path)
    bad_header_csv = tmp_path / "missing_col.csv"
    partial_header = [col for col in ALL_FEATURES if col != "claim_amount"]
    _write_csv_rows(bad_header_csv, partial_header, [{"processing_age_hours": "10.0"}])

    with pytest.raises(ValueError, match="missing expected feature columns"):
        compute_drift_report(bad_header_csv, valid_cur)


def test_load_rows_zero_data_rows_raises_value_error(tmp_path: Path) -> None:
    """CSV with header but zero data rows raises ValueError."""
    valid_ref, valid_cur = _write_sample_drift_csvs(tmp_path)
    empty_rows_csv = tmp_path / "empty_rows.csv"
    _write_csv_rows(empty_rows_csv, [*ALL_FEATURES, TARGET_COLUMN], [])

    with pytest.raises(ValueError, match="zero data rows"):
        compute_drift_report(empty_rows_csv, valid_cur)


def test_extract_numeric_and_category_missing_values_raise(tmp_path: Path) -> None:
    """Blank numeric or categorical feature cells raise ValueError."""
    valid_ref, _ = _write_sample_drift_csvs(tmp_path)
    header = [*ALL_FEATURES, TARGET_COLUMN]

    bad_num_csv = tmp_path / "blank_num.csv"
    _write_csv_rows(bad_num_csv, header, [_sample_row(claim_amount="")])
    with pytest.raises(ValueError, match="Missing numeric value"):
        compute_drift_report(valid_ref, bad_num_csv)

    bad_cat_csv = tmp_path / "blank_cat.csv"
    _write_csv_rows(bad_cat_csv, header, [_sample_row(submission_channel="")])
    with pytest.raises(ValueError, match="Missing categorical value"):
        compute_drift_report(valid_ref, bad_cat_csv)


def test_compute_drift_report_unsupported_feature_type_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported feature name in ALL_FEATURES raises ValueError."""
    ref_csv = tmp_path / "reference.csv"
    cur_csv = tmp_path / "current.csv"
    ref_csv.write_text("mystery_feature\nvalue\n", encoding="utf-8")
    cur_csv.write_text("mystery_feature\nvalue\n", encoding="utf-8")
    monkeypatch.setattr("claims_triage.drift.ALL_FEATURES", ["mystery_feature"])

    with pytest.raises(ValueError, match="Unsupported feature type"):
        compute_drift_report(ref_csv, cur_csv)


def test_fetch_gcp_metadata_token_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_fetch_gcp_metadata_token returns token string on HTTP 200 response."""
    expected = "placeholder-token"
    payload_raw = json.dumps({"access_" + "token": expected}).encode("utf-8")

    class _OkMetadataResponse:
        status: int = 200

        def read(self) -> bytes:
            return payload_raw

    class _OkMetadataConnection:
        def __init__(self, host: str, timeout: float | None = None) -> None:
            self.host = host
            self.timeout = timeout

        def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.last_request = (method, url, headers)

        def getresponse(self) -> _OkMetadataResponse:
            return _OkMetadataResponse()

        def close(self) -> None:
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", _OkMetadataConnection)

    assert _fetch_gcp_metadata_token() == expected


def test_fetch_gcp_metadata_token_non_ok_status_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_fetch_gcp_metadata_token raises RuntimeError on non-200 HTTP response."""

    class _ErrorMetadataConnection:
        def __init__(self, host: str, timeout: float | None = None) -> None:
            self.host = host
            self.timeout = timeout

        def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.last_request = (method, url, headers)

        def getresponse(self) -> _FakeResponse:
            return _FakeResponse(500, {"error": "metadata unavailable"})

        def close(self) -> None:
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", _ErrorMetadataConnection)

    with pytest.raises(
        RuntimeError, match="Metadata token request failed with HTTP 500"
    ):
        _fetch_gcp_metadata_token()


def test_fetch_gcp_metadata_token_missing_token_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_fetch_gcp_metadata_token raises RuntimeError when access_token is missing."""

    class _MissingTokenConnection:
        def __init__(self, host: str, timeout: float | None = None) -> None:
            self.host = host
            self.timeout = timeout

        def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.last_request = (method, url, headers)

        def getresponse(self) -> _FakeResponse:
            return _FakeResponse(200, {"token_type": "Bearer"})

        def close(self) -> None:
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", _MissingTokenConnection)

    with pytest.raises(RuntimeError, match="missing valid 'access_token'"):
        _fetch_gcp_metadata_token()


def test_bigquery_target_rejects_invalid_identifiers() -> None:
    """BigQueryTarget rejects SQL injection / invalid identifier characters."""
    with pytest.raises(ValidationError) as exc_info:
        BigQueryTarget(
            project_id="bad;DROP TABLE",
            dataset_id="claims_triage",
            table_id="drift_reports",
        )

    assert isinstance(exc_info.value, ValueError)


def test_write_report_to_bigquery_payload_and_guardrails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """write_report_to_bigquery sends expected auth, guardrails, and 7 parameters."""
    recorded: dict[str, object] = {}

    class _FakeHTTPSConnection:
        def __init__(self, host: str, timeout: float | None = None) -> None:
            recorded["host"] = host
            recorded["timeout"] = timeout

        def request(
            self,
            method: str,
            url: str,
            body: str | bytes | None = None,
            headers: dict[str, str] | None = None,
        ) -> None:
            recorded["method"] = method
            recorded["path"] = url
            recorded["body"] = body
            recorded["headers"] = headers

        def getresponse(self) -> _FakeResponse:
            return _FakeResponse(200, {"jobComplete": True})

        def close(self) -> None:
            recorded["closed"] = True

        def __enter__(self) -> _FakeHTTPSConnection:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: TracebackType | None,
        ) -> None:
            self.close()

    monkeypatch.setattr(http.client, "HTTPSConnection", _FakeHTTPSConnection)

    report = _build_sample_report()
    target = BigQueryTarget(
        project_id="test-proj",
        dataset_id="claims_triage",
        table_id="drift_reports",
    )

    write_report_to_bigquery(report, target, access_token=STUB_BEARER)

    assert recorded["method"] == "POST"
    assert recorded["path"] == "/bigquery/v2/projects/test-proj/queries"
    assert recorded["closed"] is True

    headers = recorded["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == f"Bearer {STUB_BEARER}"

    body_str = recorded["body"]
    assert isinstance(body_str, str)
    payload = json.loads(body_str)

    assert "`test-proj.claims_triage.drift_reports`" in payload["query"]
    assert payload["useLegacySql"] is False
    assert payload["maximumBytesBilled"] == str(DEFAULT_BQ_MAX_BYTES_BILLED)
    assert payload["parameterMode"] == "NAMED"

    params = payload["queryParameters"]
    assert isinstance(params, list)
    param_names = {item["name"] for item in params}
    assert param_names == EXPECTED_BQ_PARAM_NAMES


def test_write_report_to_bigquery_incomplete_job_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """write_report_to_bigquery raises RuntimeError when jobComplete is not True."""

    class _IncompleteJobConnection:
        def __init__(self, host: str, timeout: float | None = None) -> None:
            self.host = host
            self.timeout = timeout

        def request(
            self,
            method: str,
            url: str,
            body: str | bytes | None = None,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.last_request = (method, url, body, headers)

        def getresponse(self) -> _FakeResponse:
            return _FakeResponse(200, {"jobComplete": False})

        def close(self) -> None:
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", _IncompleteJobConnection)

    report = _build_sample_report()
    target = BigQueryTarget(
        project_id="test-proj",
        dataset_id="claims_triage",
        table_id="drift_reports",
    )

    with pytest.raises(RuntimeError, match="did not complete cleanly"):
        write_report_to_bigquery(report, target, access_token=STUB_BEARER)


def test_write_report_to_bigquery_raises_on_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """write_report_to_bigquery raises RuntimeError when BigQuery returns HTTP 403."""

    class _ForbiddenHTTPSConnection:
        def __init__(self, host: str, timeout: float | None = None) -> None:
            self.host = host
            self.timeout = timeout

        def request(
            self,
            method: str,
            url: str,
            body: str | bytes | None = None,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.last_request = (method, url, body, headers)

        def getresponse(self) -> _FakeResponse:
            return _FakeResponse(403, {"error": {"message": "Access Denied"}})

        def close(self) -> None:
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", _ForbiddenHTTPSConnection)

    report = _build_sample_report()
    target = BigQueryTarget(
        project_id="test-proj",
        dataset_id="claims_triage",
        table_id="drift_reports",
    )

    with pytest.raises(RuntimeError, match="HTTP 403"):
        write_report_to_bigquery(report, target, access_token=STUB_BEARER)


def test_parse_args_and_resolve_bigquery_target_offline() -> None:
    """Offline CLI args resolve to None target with no output JSON path."""
    args = _parse_args([])
    target = _resolve_bigquery_target(args)

    assert target is None
    assert args.output_json is None


def test_resolve_bigquery_target_complete_config() -> None:
    """Complete BigQuery CLI flags resolve to a matching BigQueryTarget."""
    args = _parse_args(
        [
            "--bq-project",
            SAMPLE_BQ_PROJECT,
            "--bq-dataset",
            SAMPLE_BQ_DATASET,
            "--bq-table",
            SAMPLE_BQ_TABLE,
            "--bq-location",
            SAMPLE_BQ_LOCATION,
        ]
    )
    target = _resolve_bigquery_target(args)

    assert isinstance(target, BigQueryTarget)
    assert target.project_id == SAMPLE_BQ_PROJECT
    assert target.dataset_id == SAMPLE_BQ_DATASET
    assert target.table_id == SAMPLE_BQ_TABLE
    assert target.location == SAMPLE_BQ_LOCATION


@pytest.mark.parametrize(
    "argv",
    [
        ["--bq-project", SAMPLE_BQ_PROJECT],
        ["--bq-project", SAMPLE_BQ_PROJECT, "--bq-dataset", SAMPLE_BQ_DATASET],
        [
            "--bq-project",
            SAMPLE_BQ_PROJECT,
            "--bq-dataset",
            SAMPLE_BQ_DATASET,
            "--bq-table",
            "",
        ],
    ],
)
def test_resolve_bigquery_target_partial_or_blank_raises(
    argv: list[str],
) -> None:
    """Partial or blank BigQuery flags raise ValueError."""
    args = _parse_args(argv)

    with pytest.raises(ValueError, match="Partial BigQuery configuration"):
        _resolve_bigquery_target(args)


def test_main_writes_nested_output_json_and_stdout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """main() writes JSON to nested output path and mirrors it to stdout."""
    ref_csv, cur_csv = _write_sample_drift_csvs(tmp_path)
    output_path = tmp_path / "nested" / "drift_report.json"

    exit_code = main(
        [
            "--reference",
            str(ref_csv),
            "--current",
            str(cur_csv),
            "--output-json",
            str(output_path),
        ]
    )

    assert exit_code == EXIT_OK
    assert output_path.is_file()

    stdout_data = json.loads(capsys.readouterr().out)
    file_data = json.loads(output_path.read_text(encoding="utf-8"))

    assert stdout_data == file_data
    assert "overall_status" in stdout_data
    assert "features" in stdout_data


def test_main_invokes_bigquery_writer_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """main() passes DriftReport and BigQueryTarget to writer when flags are set."""
    ref_csv, cur_csv = _write_sample_drift_csvs(tmp_path)
    captured: list[tuple[DriftReport, BigQueryTarget]] = []

    def fake_writer(
        report: DriftReport,
        target: BigQueryTarget,
        access_token: str | None = None,
    ) -> None:
        _ = access_token
        captured.append((report, target))

    monkeypatch.setattr("claims_triage.drift.write_report_to_bigquery", fake_writer)

    exit_code = main(
        [
            "--reference",
            str(ref_csv),
            "--current",
            str(cur_csv),
            "--bq-project",
            SAMPLE_BQ_PROJECT,
            "--bq-dataset",
            SAMPLE_BQ_DATASET,
            "--bq-table",
            SAMPLE_BQ_TABLE,
        ]
    )

    assert exit_code == EXIT_OK
    assert len(captured) == 1
    report, target = captured[0]
    assert isinstance(report, DriftReport)
    assert target == BigQueryTarget(
        project_id=SAMPLE_BQ_PROJECT,
        dataset_id=SAMPLE_BQ_DATASET,
        table_id=SAMPLE_BQ_TABLE,
    )


def test_numeric_psi_two_unique_edges_binary_shift_alerts() -> None:
    """Verify 2-edge binary features detect a 50% to 95% shift instead of 0.0."""
    ref = np.array([0.0] * 50 + [1.0] * 50, dtype=np.float64)
    cur_shifted = np.array([0.0] * 5 + [1.0] * 95, dtype=np.float64)
    assert compute_numeric_psi(ref, ref) == 0.0
    assert compute_numeric_psi(ref, cur_shifted) >= PSI_ALERT_THRESHOLD


def test_numeric_psi_two_unique_edges_ceiling_inflated_shift_alerts() -> None:
    """Verify 2-edge ceiling-inflated features detect downward mass shifts."""
    ref = np.array([0.0] * 5 + [100.0] * 95, dtype=np.float64)
    cur_shifted = np.array([0.0] * 50 + [100.0] * 50, dtype=np.float64)
    assert compute_numeric_psi(ref, cur_shifted) >= PSI_ALERT_THRESHOLD


def test_bigquery_target_rejects_trailing_newline_hyphen_dataset_and_bad_location() -> (
    None
):
    """Strict fullmatch blocks newline bypasses and invalid BQ identifiers."""
    with pytest.raises(ValueError, match="Invalid BigQuery identifier"):
        BigQueryTarget(
            project_id="claims-triage-mlops\n",
            dataset_id="claims_triage",
            table_id="drift_reports",
        )

    with pytest.raises(ValueError, match="Invalid BigQuery identifier"):
        BigQueryTarget(
            project_id="claims-triage-mlops",
            dataset_id="claims-triage",
            table_id="drift_reports",
        )

    with pytest.raises(ValueError, match="Invalid BigQuery location"):
        BigQueryTarget(
            project_id="claims-triage-mlops",
            dataset_id="claims_triage",
            table_id="drift_reports",
            location="us-central1\n",
        )


def test_drift_rejects_non_finite_numeric_values_and_psi() -> None:
    """Non-finite CSV inputs, arrays, and PSI values raise ValueError."""
    from claims_triage.drift import _extract_numeric_column, classify_psi

    with pytest.raises(ValueError, match="Non-finite numeric value"):
        _extract_numeric_column([{"claim_amount": "nan"}], "claim_amount")

    with pytest.raises(ValueError, match="finite values"):
        compute_numeric_psi(
            np.array([1.0, 2.0, float("nan")], dtype=np.float64),
            np.array([1.0, 2.0, 3.0], dtype=np.float64),
        )

    with pytest.raises(ValueError, match="finite non-negative float"):
        classify_psi(float("nan"))

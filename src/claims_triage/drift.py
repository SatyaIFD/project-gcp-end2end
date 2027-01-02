"""Population Stability Index (PSI) and Kolmogorov-Smirnov drift detection."""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy import stats as scipy_stats  # type: ignore[import-untyped]

from claims_triage.features import (
    ALL_FEATURES,
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)

DEFAULT_REFERENCE_CSV: Path = Path("data/claims_train.csv")
DEFAULT_CURRENT_CSV: Path = Path("data/claims_drift.csv")
DEFAULT_BINS: int = 10
DEFAULT_EPS: float = 1e-6
MIN_BIN_EDGES: int = 2
MIN_HISTOGRAM_EDGES: int = 3

PSI_WARNING_THRESHOLD: float = 0.10
PSI_ALERT_THRESHOLD: float = 0.25

_BQ_PROJECT_PATTERN: re.Pattern[str] = re.compile(r"\A[A-Za-z0-9_-]+\Z")
_BQ_DATASET_TABLE_PATTERN: re.Pattern[str] = re.compile(r"\A[A-Za-z0-9_]+\Z")
_BQ_LOCATION_PATTERN: re.Pattern[str] = re.compile(r"\A[A-Za-z0-9-]+\Z")
DEFAULT_BQ_LOCATION: str = "us-central1"
DEFAULT_BQ_MAX_BYTES_BILLED: int = 104_857_600
METADATA_TIMEOUT_SECONDS: int = 5
BQ_TIMEOUT_SECONDS: int = 30
BQ_TIMEOUT_MS: int = 30_000

_METADATA_HOST: str = "metadata.google.internal"
_METADATA_SA_PATH: str = "/computeMetadata/v1/instance/service-accounts/default/token"
_BQ_HOST: str = "bigquery.googleapis.com"

DriftStatus = Literal["OK", "WARNING", "DRIFT_ALERT"]
FeatureType = Literal["numeric", "categorical"]

_STATUS_SEVERITY: dict[DriftStatus, int] = {
    "OK": 0,
    "WARNING": 1,
    "DRIFT_ALERT": 2,
}


class FeatureDriftMetric(BaseModel):
    """Drift diagnostic summary for a single input feature."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str = Field(min_length=1)
    feature_type: FeatureType
    psi: float = Field(ge=0.0, allow_inf_nan=False)
    ks_statistic: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    ks_p_value: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    status: DriftStatus


class DriftReport(BaseModel):
    """Aggregated dataset drift report across all configured input features."""

    model_config = ConfigDict(extra="forbid")

    run_timestamp_utc: str
    reference_rows: int = Field(ge=0)
    current_rows: int = Field(ge=0)
    overall_status: DriftStatus
    drifted_features: list[str]
    max_psi: float = Field(ge=0.0, allow_inf_nan=False)
    features: list[FeatureDriftMetric]


class BigQueryTarget(BaseModel):
    """Validated BigQuery destination for persisting drift reports."""

    model_config = ConfigDict(extra="forbid")

    project_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    table_id: str = Field(min_length=1)
    location: str = Field(default=DEFAULT_BQ_LOCATION, min_length=1)
    max_bytes_billed: int = Field(default=DEFAULT_BQ_MAX_BYTES_BILLED, gt=0)

    @field_validator("project_id")
    @classmethod
    def _validate_project_id(cls, value: str) -> str:
        """Allow only safe BigQuery project ID characters without trailing newlines."""
        if _BQ_PROJECT_PATTERN.fullmatch(value) is None:
            msg = f"Invalid BigQuery identifier: {value!r}"
            raise ValueError(msg)
        return value

    @field_validator("dataset_id", "table_id")
    @classmethod
    def _validate_dataset_or_table_id(cls, value: str) -> str:
        """Allow only alphanumeric and underscore characters for datasets and tables."""
        if _BQ_DATASET_TABLE_PATTERN.fullmatch(value) is None:
            msg = f"Invalid BigQuery identifier: {value!r}"
            raise ValueError(msg)
        return value

    @field_validator("location")
    @classmethod
    def _validate_location(cls, value: str) -> str:
        """Allow only alphanumeric and hyphen characters for BigQuery locations."""
        if _BQ_LOCATION_PATTERN.fullmatch(value) is None:
            msg = f"Invalid BigQuery location: {value!r}"
            raise ValueError(msg)
        return value


def _fetch_gcp_metadata_token() -> str:
    """Fetch a short-lived access token from the GCE/Cloud Run metadata server."""
    conn = http.client.HTTPConnection(_METADATA_HOST, timeout=METADATA_TIMEOUT_SECONDS)
    try:
        conn.request(
            "GET",
            _METADATA_SA_PATH,
            headers={"Metadata-Flavor": "Google"},
        )
        response = conn.getresponse()
        raw_body = response.read().decode("utf-8")
        if response.status != HTTPStatus.OK:
            msg = (
                f"Metadata token request failed with HTTP {response.status}: {raw_body}"
            )
            raise RuntimeError(msg)
    finally:
        conn.close()

    payload = json.loads(raw_body)
    token = payload.get("access_token") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token:
        msg = "Metadata token response missing valid 'access_token'."
        raise RuntimeError(msg)
    return token


def _build_query_payload(
    report: DriftReport, target: BigQueryTarget
) -> dict[str, object]:
    """Build BigQuery jobs.query payload with named parameters."""
    table_ref = f"`{target.project_id}.{target.dataset_id}.{target.table_id}`"
    query = " ".join(
        [
            "INSERT INTO",
            table_ref,
            "(run_timestamp_utc, reference_rows, current_rows, overall_status, max_psi,"
            " drifted_features_json, report_json)",
            "VALUES (TIMESTAMP(@run_timestamp_utc), @reference_rows, @current_rows,"
            " @overall_status, @max_psi, @drifted_features_json, @report_json)",
        ]
    )

    query_parameters: list[dict[str, object]] = [
        {
            "name": "run_timestamp_utc",
            "parameterType": {"type": "STRING"},
            "parameterValue": {"value": report.run_timestamp_utc},
        },
        {
            "name": "reference_rows",
            "parameterType": {"type": "INT64"},
            "parameterValue": {"value": str(report.reference_rows)},
        },
        {
            "name": "current_rows",
            "parameterType": {"type": "INT64"},
            "parameterValue": {"value": str(report.current_rows)},
        },
        {
            "name": "overall_status",
            "parameterType": {"type": "STRING"},
            "parameterValue": {"value": report.overall_status},
        },
        {
            "name": "max_psi",
            "parameterType": {"type": "FLOAT64"},
            "parameterValue": {"value": str(report.max_psi)},
        },
        {
            "name": "drifted_features_json",
            "parameterType": {"type": "STRING"},
            "parameterValue": {"value": json.dumps(report.drifted_features)},
        },
        {
            "name": "report_json",
            "parameterType": {"type": "STRING"},
            "parameterValue": {"value": report.model_dump_json()},
        },
    ]

    return {
        "query": query,
        "useLegacySql": False,
        "location": target.location,
        "maximumBytesBilled": str(target.max_bytes_billed),
        "timeoutMs": BQ_TIMEOUT_MS,
        "parameterMode": "NAMED",
        "queryParameters": query_parameters,
    }


def write_report_to_bigquery(
    report: DriftReport,
    target: BigQueryTarget,
    access_token: str | None = None,
) -> None:
    """Insert a DriftReport row into BigQuery via the REST jobs.query endpoint."""
    token = access_token if access_token is not None else _fetch_gcp_metadata_token()
    payload_json = json.dumps(_build_query_payload(report, target))
    path = f"/bigquery/v2/projects/{target.project_id}/queries"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    conn = http.client.HTTPSConnection(_BQ_HOST, timeout=BQ_TIMEOUT_SECONDS)
    try:
        conn.request("POST", path, body=payload_json, headers=headers)
        response = conn.getresponse()
        raw_body = response.read().decode("utf-8")
    finally:
        conn.close()

    if not (HTTPStatus.OK <= response.status < HTTPStatus.MULTIPLE_CHOICES):
        msg = f"BigQuery query failed with HTTP {response.status}: {raw_body}"
        raise RuntimeError(msg)

    response_body = json.loads(raw_body)
    if (
        not isinstance(response_body, dict)
        or response_body.get("jobComplete") is not True
    ):
        msg = f"BigQuery job did not complete cleanly: {raw_body}"
        raise RuntimeError(msg)


def _psi_from_proportions(
    ref_props: NDArray[np.float64],
    cur_props: NDArray[np.float64],
    eps: float,
) -> float:
    """Compute PSI given reference and current bin proportion vectors."""
    clipped_ref = np.clip(ref_props, eps, None)
    clipped_cur = np.clip(cur_props, eps, None)
    psi_terms = (clipped_cur - clipped_ref) * np.log(clipped_cur / clipped_ref)
    return float(np.sum(psi_terms))


def compute_numeric_psi(
    reference: NDArray[np.float64],
    current: NDArray[np.float64],
    bins: int = DEFAULT_BINS,
    eps: float = DEFAULT_EPS,
) -> float:
    """Compute Population Stability Index (PSI) for a numeric feature."""
    ref_arr = np.asarray(reference, dtype=np.float64).ravel()
    cur_arr = np.asarray(current, dtype=np.float64).ravel()

    if ref_arr.size == 0 or cur_arr.size == 0:
        msg = "Reference and current numeric arrays must be non-empty."
        raise ValueError(msg)

    if bins < 1:
        msg = "Number of bins must be at least 1."
        raise ValueError(msg)

    if not np.all(np.isfinite(ref_arr)) or not np.all(np.isfinite(cur_arr)):
        msg = "Reference and current numeric arrays must contain only finite values."
        raise ValueError(msg)

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    raw_edges = np.quantile(ref_arr, quantiles)
    edges: NDArray[np.float64] = np.unique(raw_edges)

    if edges.size < MIN_BIN_EDGES:
        ref_const = float(edges[0])
        shifted_share = float(np.mean(cur_arr != ref_const))
        ref_props = np.array([1.0 - eps, eps], dtype=np.float64)
        cur_props = np.array([1.0 - shifted_share, shifted_share], dtype=np.float64)
        return _psi_from_proportions(ref_props, cur_props, eps)

    if edges.size < MIN_HISTOGRAM_EDGES:
        low, high = float(edges[0]), float(edges[1])
        ref_at_low = float(np.mean(ref_arr <= low))
        ref_at_high = float(np.mean(ref_arr >= high))
        if ref_at_low >= ref_at_high:
            ref_low = ref_at_low
            cur_low = float(np.mean(cur_arr <= low))
        else:
            ref_low = float(np.mean(ref_arr < high))
            cur_low = float(np.mean(cur_arr < high))
        ref_props = np.array([ref_low, 1.0 - ref_low], dtype=np.float64)
        cur_props = np.array([cur_low, 1.0 - cur_low], dtype=np.float64)
        return _psi_from_proportions(ref_props, cur_props, eps)

    edges = edges.copy()
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_arr, bins=edges)
    cur_counts, _ = np.histogram(cur_arr, bins=edges)

    ref_props = ref_counts.astype(np.float64) / float(ref_arr.size)
    cur_props = cur_counts.astype(np.float64) / float(cur_arr.size)

    return _psi_from_proportions(ref_props, cur_props, eps)


def compute_ks_test(
    reference: NDArray[np.float64],
    current: NDArray[np.float64],
) -> tuple[float, float]:
    """Run a two-sample Kolmogorov-Smirnov test on two numeric arrays."""
    ref_arr = np.asarray(reference, dtype=np.float64).ravel()
    cur_arr = np.asarray(current, dtype=np.float64).ravel()

    if ref_arr.size == 0 or cur_arr.size == 0:
        msg = "Reference and current numeric arrays must be non-empty."
        raise ValueError(msg)

    if not np.all(np.isfinite(ref_arr)) or not np.all(np.isfinite(cur_arr)):
        msg = "Reference and current numeric arrays must contain only finite values."
        raise ValueError(msg)

    result = scipy_stats.ks_2samp(ref_arr, cur_arr)
    statistic = float(result.statistic)
    p_value = float(result.pvalue)
    return statistic, p_value


def compute_categorical_psi(
    reference: Sequence[str],
    current: Sequence[str],
    eps: float = DEFAULT_EPS,
) -> float:
    """Compute PSI for categorical or stringified boolean sequences."""
    ref_list = list(reference)
    cur_list = list(current)

    if not ref_list or not cur_list:
        msg = "Reference and current category sequences must be non-empty."
        raise ValueError(msg)

    ref_counts: Counter[str] = Counter(ref_list)
    cur_counts: Counter[str] = Counter(cur_list)
    categories = sorted(set(ref_counts) | set(cur_counts))

    ref_total = float(len(ref_list))
    cur_total = float(len(cur_list))

    ref_props = np.array(
        [ref_counts[cat] / ref_total for cat in categories],
        dtype=np.float64,
    )
    cur_props = np.array(
        [cur_counts[cat] / cur_total for cat in categories],
        dtype=np.float64,
    )

    return _psi_from_proportions(ref_props, cur_props, eps)


def classify_psi(psi: float) -> DriftStatus:
    """Map a PSI value to its standard MLOps drift status."""
    if not math.isfinite(psi) or psi < 0.0:
        msg = f"PSI must be a finite non-negative float, got {psi!r}."
        raise ValueError(msg)
    if psi >= PSI_ALERT_THRESHOLD:
        return "DRIFT_ALERT"
    if psi >= PSI_WARNING_THRESHOLD:
        return "WARNING"
    return "OK"


def _load_rows(csv_path: Path) -> list[dict[str, str]]:
    """Read rows from a UTF-8 CSV file using csv.DictReader."""
    if not csv_path.exists():
        msg = f"CSV file not found: {csv_path}"
        raise FileNotFoundError(msg)

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            msg = f"CSV file has no header row: {csv_path}"
            raise ValueError(msg)

        missing_cols = [col for col in ALL_FEATURES if col not in reader.fieldnames]
        if missing_cols:
            msg = f"CSV {csv_path} missing expected feature columns: {missing_cols}"
            raise ValueError(msg)

        rows: list[dict[str, str]] = []
        for raw_row in reader:
            cleaned: dict[str, str] = {}
            for key, val in raw_row.items():
                if key is not None:
                    cleaned[key] = (val or "").strip()
            rows.append(cleaned)

    if not rows:
        msg = f"CSV file contains zero data rows: {csv_path}"
        raise ValueError(msg)

    return rows


def _extract_numeric_column(
    rows: Sequence[dict[str, str]], col: str
) -> NDArray[np.float64]:
    """Parse a feature column into a 1D float64 NumPy array."""
    values: list[float] = []
    for row in rows:
        raw = row.get(col, "")
        if raw == "":
            msg = f"Missing numeric value for feature '{col}'."
            raise ValueError(msg)
        parsed = float(raw)
        if not math.isfinite(parsed):
            msg = f"Non-finite numeric value for feature '{col}': {raw!r}."
            raise ValueError(msg)
        values.append(parsed)
    return np.asarray(values, dtype=np.float64)


def _extract_category_column(rows: Sequence[dict[str, str]], col: str) -> list[str]:
    """Extract a feature column as clean non-empty string labels."""
    values: list[str] = []
    for row in rows:
        raw = row.get(col, "")
        if raw == "":
            msg = f"Missing categorical value for feature '{col}'."
            raise ValueError(msg)
        values.append(str(raw))
    return values


def compute_drift_report(
    reference_csv: Path,
    current_csv: Path,
    bins: int = DEFAULT_BINS,
    eps: float = DEFAULT_EPS,
) -> DriftReport:
    """Compute drift metrics across all configured features between two CSVs."""
    ref_rows = _load_rows(reference_csv)
    cur_rows = _load_rows(current_csv)

    categorical_set = set(CATEGORICAL_FEATURES) | set(BOOLEAN_FEATURES)
    metrics: list[FeatureDriftMetric] = []
    drifted_features: list[str] = []
    overall_status: DriftStatus = "OK"
    max_psi = 0.0

    for feature_name in ALL_FEATURES:
        if feature_name in NUMERIC_FEATURES:
            ref_num = _extract_numeric_column(ref_rows, feature_name)
            cur_num = _extract_numeric_column(cur_rows, feature_name)
            psi = compute_numeric_psi(ref_num, cur_num, bins=bins, eps=eps)
            ks_stat, ks_pval = compute_ks_test(ref_num, cur_num)
            status = classify_psi(psi)
            metric = FeatureDriftMetric(
                feature_name=feature_name,
                feature_type="numeric",
                psi=psi,
                ks_statistic=ks_stat,
                ks_p_value=ks_pval,
                status=status,
            )
        elif feature_name in categorical_set:
            ref_cat = _extract_category_column(ref_rows, feature_name)
            cur_cat = _extract_category_column(cur_rows, feature_name)
            psi = compute_categorical_psi(ref_cat, cur_cat, eps=eps)
            status = classify_psi(psi)
            metric = FeatureDriftMetric(
                feature_name=feature_name,
                feature_type="categorical",
                psi=psi,
                ks_statistic=None,
                ks_p_value=None,
                status=status,
            )
        else:
            msg = f"Unsupported feature type for column: {feature_name}"
            raise ValueError(msg)

        metrics.append(metric)
        if psi > max_psi:
            max_psi = psi
        if status == "DRIFT_ALERT":
            drifted_features.append(feature_name)
        if _STATUS_SEVERITY[status] > _STATUS_SEVERITY[overall_status]:
            overall_status = status

    return DriftReport(
        run_timestamp_utc=datetime.now(UTC).isoformat(),
        reference_rows=len(ref_rows),
        current_rows=len(cur_rows),
        overall_status=overall_status,
        drifted_features=drifted_features,
        max_psi=max_psi,
        features=metrics,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for drift evaluation."""
    parser = argparse.ArgumentParser(
        description=("Compute PSI and KS drift report for reference and current CSVs."),
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE_CSV,
        help=f"Path to reference dataset CSV (default: {DEFAULT_REFERENCE_CSV}).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        default=DEFAULT_CURRENT_CSV,
        help=f"Path to current dataset CSV (default: {DEFAULT_CURRENT_CSV}).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional file path to write the JSON drift report.",
    )
    parser.add_argument(
        "--bq-project",
        type=str,
        default=None,
        help="Optional GCP project ID for BigQuery drift persistence.",
    )
    parser.add_argument(
        "--bq-dataset",
        type=str,
        default=None,
        help="Optional BigQuery dataset ID for drift persistence.",
    )
    parser.add_argument(
        "--bq-table",
        type=str,
        default=None,
        help="Optional BigQuery table ID for drift persistence.",
    )
    parser.add_argument(
        "--bq-location",
        type=str,
        default=DEFAULT_BQ_LOCATION,
        help=f"BigQuery query location (default: {DEFAULT_BQ_LOCATION}).",
    )
    return parser.parse_args(argv)


def _resolve_bigquery_target(args: argparse.Namespace) -> BigQueryTarget | None:
    """Build BigQueryTarget if BigQuery flags are supplied, or None for offline mode."""
    bq_values = (args.bq_project, args.bq_dataset, args.bq_table)
    if all(val is None for val in bq_values):
        return None
    if not all(val is not None and val != "" for val in bq_values):
        msg = (
            "Partial BigQuery configuration: --bq-project, --bq-dataset, and "
            "--bq-table must all be provided together."
        )
        raise ValueError(msg)

    return BigQueryTarget(
        project_id=args.bq_project,
        dataset_id=args.bq_dataset,
        table_id=args.bq_table,
        location=args.bq_location,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running drift detection and printing JSON."""
    args = _parse_args(argv)
    bq_target = _resolve_bigquery_target(args)
    report = compute_drift_report(
        reference_csv=args.reference,
        current_csv=args.current,
    )
    formatted_json = json.dumps(report.model_dump(mode="json"), indent=2)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(formatted_json + "\n", encoding="utf-8")

    if bq_target is not None:
        write_report_to_bigquery(report, bq_target)

    print(formatted_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

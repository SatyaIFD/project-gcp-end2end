"""Population Stability Index (PSI) and Kolmogorov-Smirnov drift detection."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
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

PSI_WARNING_THRESHOLD: float = 0.10
PSI_ALERT_THRESHOLD: float = 0.25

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
    psi: float = Field(ge=0.0)
    ks_statistic: float | None = Field(default=None, ge=0.0, le=1.0)
    ks_p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    status: DriftStatus


class DriftReport(BaseModel):
    """Aggregated dataset drift report across all configured input features."""

    model_config = ConfigDict(extra="forbid")

    run_timestamp_utc: str
    reference_rows: int = Field(ge=0)
    current_rows: int = Field(ge=0)
    overall_status: DriftStatus
    drifted_features: list[str]
    max_psi: float = Field(ge=0.0)
    features: list[FeatureDriftMetric]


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

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    raw_edges = np.quantile(ref_arr, quantiles)
    edges: NDArray[np.float64] = np.unique(raw_edges)

    if edges.size < MIN_BIN_EDGES:
        ref_const = float(edges[0])
        shifted_share = float(np.mean(cur_arr != ref_const))
        ref_props = np.array([1.0 - eps, eps], dtype=np.float64)
        cur_props = np.array([1.0 - shifted_share, shifted_share], dtype=np.float64)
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
        values.append(float(raw))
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running drift detection and printing JSON."""
    args = _parse_args(argv)
    report = compute_drift_report(
        reference_csv=args.reference,
        current_csv=args.current,
    )
    formatted_json = json.dumps(report.model_dump(mode="json"), indent=2)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(formatted_json + "\n", encoding="utf-8")

    print(formatted_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

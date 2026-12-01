resource "google_bigquery_table" "drift_reports" {
  project             = var.project_id
  dataset_id          = google_bigquery_dataset.claims_triage.dataset_id
  table_id            = "drift_reports"
  deletion_protection = false

  time_partitioning {
    type  = "DAY"
    field = "run_timestamp_utc"
  }

  schema = jsonencode([
    {
      name        = "run_timestamp_utc"
      type        = "TIMESTAMP"
      mode        = "REQUIRED"
      description = "UTC timestamp when the drift detection evaluation ran."
    },
    {
      name        = "reference_rows"
      type        = "INT64"
      mode        = "REQUIRED"
      description = "Row count in the reference training dataset used for comparison."
    },
    {
      name        = "current_rows"
      type        = "INT64"
      mode        = "REQUIRED"
      description = "Row count in the evaluated current or drift dataset."
    },
    {
      name        = "overall_status"
      type        = "STRING"
      mode        = "REQUIRED"
      description = "Summary drift status across evaluated features (e.g., OK, WARN, DRIFT)."
    },
    {
      name        = "max_psi"
      type        = "FLOAT64"
      mode        = "REQUIRED"
      description = "Maximum Population Stability Index observed across monitored features."
    },
    {
      name        = "drifted_features_json"
      type        = "STRING"
      mode        = "REQUIRED"
      description = "JSON-encoded list of features exceeding drift thresholds."
    },
    {
      name        = "report_json"
      type        = "STRING"
      mode        = "REQUIRED"
      description = "JSON-encoded full drift report payload and per-feature metrics."
    }
  ])

  depends_on = [google_project_service.enabled_apis]
}

resource "google_service_account" "drift_scheduler" {
  account_id   = "claims-triage-scheduler"
  display_name = "Claims Triage Drift Scheduler"
  description  = "Invokes the scheduled Cloud Run drift detection job with job-scoped run.invoker only."

  depends_on = [google_project_service.enabled_apis]
}
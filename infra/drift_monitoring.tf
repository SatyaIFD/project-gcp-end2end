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
  project      = var.project_id
  account_id   = "claims-triage-scheduler"
  display_name = "Claims Triage Drift Scheduler"
  description  = "Invokes the scheduled Cloud Run drift detection job with job-scoped run.invoker only."

  depends_on = [google_project_service.enabled_apis]
}

resource "google_cloud_run_v2_job_iam_member" "scheduler_run_invoker" {
  project  = var.project_id
  location = var.region
  name     = var.drift_job_name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.drift_scheduler.email}"

  depends_on = [google_project_service.enabled_apis]
}

resource "google_cloud_scheduler_job" "weekly_drift_check" {
  name             = "claims-triage-weekly-drift"
  region           = var.region
  project          = var.project_id
  schedule         = var.drift_schedule
  time_zone        = "UTC"
  attempt_deadline = "180s"

  # Cloud Scheduler defaults retry_count to 0 (no retries), and omitting the all-zero block prevents perpetual Proto3 JSON drift in terraform plan.

  http_target {
    http_method = "POST"
    uri         = "https://run.googleapis.com/v2/projects/${var.project_id}/locations/${var.region}/jobs/${var.drift_job_name}:run"

    oauth_token {
      service_account_email = google_service_account.drift_scheduler.email
      scope                 = "https://www.googleapis.com/auth/cloud-platform"
    }
  }

  depends_on = [
    google_project_service.enabled_apis,
    google_cloud_run_v2_job_iam_member.scheduler_run_invoker,
  ]
}
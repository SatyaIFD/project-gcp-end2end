variable "project_id" {
  description = "Target GCP project ID (no default to enforce explicit environment targeting)."
  type        = string
}

variable "region" {
  description = "GCP region for Always Free Tier co-location (us-central1)."
  type        = string
  default     = "us-central1"
}

variable "github_repo" {
  description = "GitHub repository in owner/repo format for Workload Identity Federation."
  type        = string
  default     = "SatyaIFD/project-gcp-end2end"
}

variable "github_repository_id" {
  description = "Immutable numeric GitHub repository ID for Workload Identity Federation."
  type        = string
  default     = "1467288802"
}

variable "github_repository_owner_id" {
  description = "Immutable numeric GitHub owner ID for Workload Identity Federation."
  type        = string
  default     = "141507181"
}

variable "artifact_repo_id" {
  description = "Artifact Registry Docker repository ID."
  type        = string
  default     = "claims-triage"
}

variable "bq_dataset_id" {
  description = "BigQuery dataset ID co-located in the primary region."
  type        = string
  default     = "claims_triage"
}

variable "drift_job_name" {
  description = "Name of the Cloud Run v2 drift detection job invoked by Cloud Scheduler."
  type        = string
  default     = "claims-triage-drift-job"
}

variable "drift_schedule" {
  description = "Cron schedule for the weekly drift check in UTC (default: Monday 06:00 UTC)."
  type        = string
  default     = "0 6 * * 1"
}
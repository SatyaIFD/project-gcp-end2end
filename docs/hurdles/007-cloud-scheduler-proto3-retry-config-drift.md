# Hurdle 007: Perpetual Terraform Plan Drift on Cloud Scheduler `retry_count = 0`

- **Date:** 2026-12-04
- **Phase:** Phase 4 (Task 4.4 — Automated Cloud Scheduler Drift Trigger)
- **Severity:** Low (False-positive IaC drift breaking `-detailed-exitcode`)

## Symptom

Immediately after `terraform apply` created `google_cloud_scheduler_job.weekly_drift_check` cleanly (`2 added, 0 changed, 0 destroyed`), running `terraform plan -detailed-exitcode` exited with code `2` and proposed an infinite in-place update re-adding `retry_config { retry_count = 0 }`.

## Root Cause

- Google Cloud Scheduler's `v1.RetryConfig` protobuf schema defines `retry_count = 0` (zero retries) as the native default.
- Under Proto3 JSON serialization, GCP omits an all-default `retryConfig` object from subsequent `GET` responses.
- When Terraform refreshes state, GCP returns an empty `retryConfig`, causing Terraform to detect permanent drift against an explicit `retry_config { retry_count = 0 }` block in HCL.

## Resolution

- Removed the redundant `retry_config { retry_count = 0 }` block from `infra/drift_monitoring.tf` and added an inline HCL comment documenting that Cloud Scheduler enforces zero retries by default.
- Verified `terraform plan -var="project_id=claims-triage-mlops" -detailed-exitcode` exited `0` (`No changes`) across all `35` live Terraform resources, and confirmed `retryConfig` remained absent (0 retries) via `gcloud scheduler jobs describe`.

## Prevention

- Always run `terraform plan -detailed-exitcode` immediately after `terraform apply` to catch provider serialization quirks before merging IaC branches.
- Omit all-zero Proto3 default blocks in Google provider resources unless setting a non-zero override, documenting the default behavior inline.

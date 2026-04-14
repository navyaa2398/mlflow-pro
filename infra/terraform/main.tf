terraform {
  required_providers { aws = { source = "hashicorp/aws", version = "~> 5.0" } }
}
provider "aws" { region = var.aws_region }

resource "aws_s3_bucket" "artifacts" {
  bucket = "mlflow-pro-artifacts"
  tags   = { Project = "mlflow-pro" }
}
resource "aws_sns_topic" "drift_alerts" { name = "mlflow-pro-drift-alerts" }
resource "aws_ecr_repository" "training" { name = "mlflow-pro-training" }

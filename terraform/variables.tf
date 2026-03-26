variable "aws_region" {
  description = "AWS region for all resources"
  type        = string
  default     = "eu-west-2"
}

variable "environment" {
  description = "Deployment environment (dev, staging, prod)"
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of: dev, staging, prod"
  }
}

variable "project_name" {
  description = "Project name used for resource naming and tagging"
  type        = string
  default     = "ai-platform"
}

variable "data_lake_bucket_name" {
  description = "S3 bucket name for the ML data lake"
  type        = string
  default     = ""
}

variable "ecr_repo_name" {
  description = "ECR repository name for ML training containers"
  type        = string
  default     = "ml-training"
}

variable "sagemaker_domain_name" {
  description = "SageMaker Studio domain name"
  type        = string
  default     = "ai-platform-studio"
}

variable "sagemaker_execution_role_arn" {
  description = "IAM role ARN for SageMaker execution"
  type        = string
  default     = ""
}

variable "eks_cluster_version" {
  description = "Kubernetes version for EKS cluster"
  type        = string
  default     = "1.29"
}

variable "eks_node_instance_type" {
  description = "EC2 instance type for EKS worker nodes"
  type        = string
  default     = "m5.xlarge"
}

variable "eks_node_desired_count" {
  description = "Desired number of EKS worker nodes"
  type        = number
  default     = 2
}

variable "eks_node_min_count" {
  description = "Minimum number of EKS worker nodes"
  type        = number
  default     = 1
}

variable "eks_node_max_count" {
  description = "Maximum number of EKS worker nodes"
  type        = number
  default     = 10
}

variable "mlflow_artifact_bucket" {
  description = "S3 bucket for MLflow artifact storage"
  type        = string
  default     = ""
}

variable "tags" {
  description = "Common tags to apply to all resources"
  type        = map(string)
  default = {
    ManagedBy = "terraform"
    Project   = "ai-platform"
  }
}

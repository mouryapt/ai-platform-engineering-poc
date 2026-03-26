output "data_lake_bucket_name" {
  description = "Name of the S3 data lake bucket"
  value       = aws_s3_bucket.data_lake.bucket
}

output "data_lake_bucket_arn" {
  description = "ARN of the S3 data lake bucket"
  value       = aws_s3_bucket.data_lake.arn
}

output "mlflow_artifacts_bucket_name" {
  description = "Name of the S3 MLflow artifact bucket"
  value       = aws_s3_bucket.mlflow_artifacts.bucket
}

output "ecr_repository_url" {
  description = "URL of the ECR repository for ML training containers"
  value       = aws_ecr_repository.ml_training.repository_url
}

output "sagemaker_execution_role_arn" {
  description = "IAM role ARN for SageMaker execution"
  value       = aws_iam_role.sagemaker_execution.arn
}

output "eks_cluster_name" {
  description = "Name of the EKS cluster"
  value       = aws_eks_cluster.main.name
}

output "eks_cluster_endpoint" {
  description = "Endpoint URL of the EKS cluster"
  value       = aws_eks_cluster.main.endpoint
}

output "eks_cluster_version" {
  description = "Kubernetes version of the EKS cluster"
  value       = aws_eks_cluster.main.version
}

output "vpc_id" {
  description = "VPC ID for the AI platform"
  value       = aws_vpc.main.id
}

output "private_subnet_ids" {
  description = "IDs of private subnets for ML workloads"
  value       = aws_subnet.private[*].id
}

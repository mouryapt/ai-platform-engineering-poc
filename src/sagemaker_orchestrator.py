"""
sagemaker_orchestrator.py — AWS SageMaker training job lifecycle management.

Provides platform-level abstractions for:
- Submitting and monitoring SageMaker training jobs
- Managing training job configurations with boto3
- Spot instance training with checkpoint support
- Model artifact retrieval and deployment preparation
- Training job cost estimation
"""

import os
import time
import json
import hashlib
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

# SageMaker training job terminal states
TERMINAL_STATES = {"Completed", "Failed", "Stopped"}
ACTIVE_STATES = {"InProgress", "Stopping"}


class SageMakerOrchestrator:
    """
    Orchestrates SageMaker training jobs for the AI platform.
    Supports on-demand and Spot instance training with checkpoint recovery.
    """

    def __init__(
        self,
        region: str = "eu-west-2",
        role_arn: Optional[str] = None,
        boto_session: Optional[boto3.Session] = None,
    ):
        """
        Initialise the SageMaker orchestrator.

        Args:
            region: AWS region for SageMaker API calls
            role_arn: IAM role ARN that SageMaker uses to access S3, ECR, etc.
            boto_session: Optional pre-configured boto3 session (useful for testing with moto)
        """
        self.region = region
        self.role_arn = role_arn
        session = boto_session or boto3.Session(region_name=region)
        self.sm_client = session.client("sagemaker", region_name=region)
        logger.info(f"SageMakerOrchestrator initialised in region {region}")

    # ------------------------------------------------------------------ #
    #  Training job submission                                             #
    # ------------------------------------------------------------------ #

    def submit_training_job(
        self,
        job_name: str,
        image_uri: str,
        role_arn: str,
        s3_input_uri: str,
        s3_output_uri: str,
        instance_type: str = "ml.m5.xlarge",
        instance_count: int = 1,
        hyperparameters: Optional[Dict[str, str]] = None,
        use_spot: bool = False,
        max_wait_seconds: int = 7200,
        checkpoint_s3_uri: Optional[str] = None,
        volume_size_gb: int = 30,
        tags: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Submit a SageMaker training job.

        Args:
            job_name: Unique training job name
            image_uri: ECR image URI for the training container
            role_arn: IAM role ARN for SageMaker execution
            s3_input_uri: S3 URI for training data
            s3_output_uri: S3 URI for model artifacts output
            instance_type: SageMaker instance type
            instance_count: Number of training instances
            hyperparameters: Hyperparameter dict (all values must be strings)
            use_spot: Whether to use Spot instances
            max_wait_seconds: Maximum wait time (required when use_spot=True)
            checkpoint_s3_uri: S3 URI for checkpoints (required for Spot recovery)
            volume_size_gb: EBS volume size in GB
            tags: List of {'Key': ..., 'Value': ...} tag dicts

        Returns:
            Dict with JobName, status, and estimated details
        """
        resource_config = {
            "InstanceType": instance_type,
            "InstanceCount": instance_count,
            "VolumeSizeInGB": volume_size_gb,
        }

        stopping_condition: Dict[str, Any] = {"MaxRuntimeInSeconds": max_wait_seconds}
        if use_spot:
            stopping_condition["MaxWaitTimeInSeconds"] = max_wait_seconds

        job_config: Dict[str, Any] = {
            "TrainingJobName": job_name,
            "RoleArn": role_arn,
            "AlgorithmSpecification": {
                "TrainingImage": image_uri,
                "TrainingInputMode": "File",
            },
            "InputDataConfig": [
                {
                    "ChannelName": "train",
                    "DataSource": {
                        "S3DataSource": {
                            "S3DataType": "S3Prefix",
                            "S3Uri": s3_input_uri,
                            "S3DataDistributionType": "FullyReplicated",
                        }
                    },
                }
            ],
            "OutputDataConfig": {"S3OutputPath": s3_output_uri},
            "ResourceConfig": resource_config,
            "StoppingCondition": stopping_condition,
            "EnableManagedSpotTraining": use_spot,
        }

        if hyperparameters:
            job_config["HyperParameters"] = hyperparameters

        if use_spot and checkpoint_s3_uri:
            job_config["CheckpointConfig"] = {"S3Uri": checkpoint_s3_uri}

        if tags:
            job_config["Tags"] = tags

        response = self.sm_client.create_training_job(**job_config)
        logger.info(f"Submitted SageMaker training job: {job_name}")
        return {
            "JobName": job_name,
            "TrainingJobArn": response.get("TrainingJobArn", ""),
            "InstanceType": instance_type,
            "UseSpot": use_spot,
            "Status": "InProgress",
        }

    # ------------------------------------------------------------------ #
    #  Job monitoring                                                      #
    # ------------------------------------------------------------------ #

    def get_job_status(self, job_name: str) -> Dict[str, Any]:
        """
        Get the current status of a training job.

        Args:
            job_name: Training job name

        Returns:
            Dict with JobName, Status, FailureReason (if any), and timing info
        """
        try:
            resp = self.sm_client.describe_training_job(TrainingJobName=job_name)
            result = {
                "JobName": resp["TrainingJobName"],
                "Status": resp["TrainingJobStatus"],
                "CreationTime": str(resp.get("CreationTime", "")),
                "LastModifiedTime": str(resp.get("LastModifiedTime", "")),
            }
            if resp.get("FailureReason"):
                result["FailureReason"] = resp["FailureReason"]
            if resp.get("TrainingEndTime") and resp.get("TrainingStartTime"):
                duration = (resp["TrainingEndTime"] - resp["TrainingStartTime"]).total_seconds()
                result["DurationSeconds"] = int(duration)
            if resp.get("ModelArtifacts"):
                result["ModelArtifactS3Uri"] = resp["ModelArtifacts"].get("S3ModelArtifacts", "")
            return result
        except ClientError as e:
            if e.response["Error"]["Code"] == "ValidationException":
                raise ValueError(f"Training job '{job_name}' not found") from e
            raise

    def wait_for_job(
        self,
        job_name: str,
        poll_interval_seconds: int = 30,
        timeout_seconds: int = 7200,
    ) -> Dict[str, Any]:
        """
        Poll until a training job reaches a terminal state.

        Args:
            job_name: Training job name to wait for
            poll_interval_seconds: Seconds between status checks
            timeout_seconds: Maximum total wait time before raising TimeoutError

        Returns:
            Final job status dict

        Raises:
            TimeoutError: If job doesn't complete within timeout_seconds
        """
        start = time.time()
        while True:
            status_info = self.get_job_status(job_name)
            status = status_info["Status"]
            logger.info(f"Job {job_name} status: {status}")

            if status in TERMINAL_STATES:
                return status_info

            elapsed = time.time() - start
            if elapsed > timeout_seconds:
                raise TimeoutError(
                    f"Job '{job_name}' did not complete within {timeout_seconds}s. "
                    f"Last status: {status}"
                )
            time.sleep(poll_interval_seconds)

    def list_training_jobs(
        self,
        status_filter: Optional[str] = None,
        max_results: int = 50,
        name_prefix: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        List SageMaker training jobs with optional filters.

        Args:
            status_filter: Filter by status — 'InProgress', 'Completed', 'Failed', 'Stopped'
            max_results: Maximum number of results to return
            name_prefix: Filter jobs whose name starts with this prefix

        Returns:
            List of job summary dicts
        """
        kwargs: Dict[str, Any] = {"MaxResults": max_results}
        if status_filter:
            kwargs["StatusEquals"] = status_filter
        if name_prefix:
            kwargs["NameContains"] = name_prefix

        resp = self.sm_client.list_training_jobs(**kwargs)
        return [
            {
                "JobName": j["TrainingJobName"],
                "Status": j["TrainingJobStatus"],
                "CreationTime": str(j.get("CreationTime", "")),
                "LastModifiedTime": str(j.get("LastModifiedTime", "")),
            }
            for j in resp.get("TrainingJobSummaries", [])
        ]

    def stop_training_job(self, job_name: str) -> None:
        """
        Stop a running training job.

        Args:
            job_name: Training job name to stop
        """
        self.sm_client.stop_training_job(TrainingJobName=job_name)
        logger.info(f"Requested stop for training job: {job_name}")

    # ------------------------------------------------------------------ #
    #  Cost estimation                                                     #
    # ------------------------------------------------------------------ #

    # Approximate on-demand prices in USD/hour for common instance types (eu-west-2)
    INSTANCE_PRICE_PER_HOUR: Dict[str, float] = {
        "ml.m5.large": 0.134,
        "ml.m5.xlarge": 0.269,
        "ml.m5.2xlarge": 0.538,
        "ml.m5.4xlarge": 1.075,
        "ml.p3.2xlarge": 4.131,
        "ml.p3.8xlarge": 16.524,
        "ml.g4dn.xlarge": 0.736,
        "ml.g4dn.2xlarge": 1.346,
        "ml.c5.xlarge": 0.238,
        "ml.c5.2xlarge": 0.476,
    }
    SPOT_DISCOUNT = 0.7  # Approx 30% discount vs on-demand

    def estimate_job_cost(
        self,
        instance_type: str,
        duration_seconds: int,
        instance_count: int = 1,
        use_spot: bool = False,
    ) -> Dict[str, float]:
        """
        Estimate the cost of a training job.

        Args:
            instance_type: SageMaker instance type
            duration_seconds: Actual or estimated duration
            instance_count: Number of instances
            use_spot: Whether Spot pricing applies

        Returns:
            Dict with estimated_usd and hourly_rate
        """
        hourly = self.INSTANCE_PRICE_PER_HOUR.get(instance_type, 1.0)
        if use_spot:
            hourly *= self.SPOT_DISCOUNT
        total = hourly * instance_count * (duration_seconds / 3600)
        return {
            "instance_type": instance_type,
            "hourly_rate_usd": round(hourly, 4),
            "instance_count": instance_count,
            "duration_seconds": duration_seconds,
            "use_spot": use_spot,
            "estimated_usd": round(total, 4),
        }

    # ------------------------------------------------------------------ #
    #  Idempotency helpers                                                 #
    # ------------------------------------------------------------------ #

    def build_job_name(self, base_name: str, params: Dict[str, Any]) -> str:
        """
        Build a deterministic, unique job name from a base name and params hash.
        SageMaker job names must be ≤ 63 chars.

        Args:
            base_name: Human-readable base (e.g. 'fraud-detector-train')
            params: Hyperparameter dict to hash for uniqueness

        Returns:
            Job name string
        """
        param_hash = hashlib.sha256(
            json.dumps(params, sort_keys=True).encode()
        ).hexdigest()[:6]
        candidate = f"{base_name}-{param_hash}"
        return candidate[:63]

    def job_exists(self, job_name: str) -> bool:
        """
        Check whether a training job with the given name already exists.

        Args:
            job_name: Training job name

        Returns:
            True if the job exists (regardless of status), False otherwise
        """
        try:
            self.sm_client.describe_training_job(TrainingJobName=job_name)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "ValidationException":
                return False
            raise

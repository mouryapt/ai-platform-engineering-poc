"""
Tests for sagemaker_orchestrator.py — SageMaker training job lifecycle.
Uses moto to mock the AWS SageMaker API.
"""

import os
import sys
import json
import time
import pytest
import boto3
from unittest.mock import patch, MagicMock

# Make src importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sagemaker_orchestrator import SageMakerOrchestrator, TERMINAL_STATES

try:
    from moto import mock_aws
    MOTO_AVAILABLE = True
except ImportError:
    try:
        from moto import mock_sagemaker as mock_aws
        MOTO_AVAILABLE = True
    except ImportError:
        MOTO_AVAILABLE = False

# Fixtures and helpers

ROLE_ARN = "arn:aws:iam::123456789012:role/SageMakerExecutionRole"
IMAGE_URI = "123456789012.dkr.ecr.eu-west-2.amazonaws.com/training:latest"
REGION = "us-east-1"


def make_orchestrator(boto_session):
    return SageMakerOrchestrator(
        region=REGION,
        role_arn=ROLE_ARN,
        boto_session=boto_session,
    )


# ------------------------------------------------------------------ #
#  Job submission tests                                                #
# ------------------------------------------------------------------ #

class TestJobSubmission:

    @pytest.mark.skipif(not MOTO_AVAILABLE, reason="moto not available")
    def test_submit_training_job_returns_job_name(self):
        """Submitting a training job returns the expected job name."""
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            orchestrator = make_orchestrator(session)
            result = orchestrator.submit_training_job(
                job_name="test-job-001",
                image_uri=IMAGE_URI,
                role_arn=ROLE_ARN,
                s3_input_uri="s3://my-bucket/train/",
                s3_output_uri="s3://my-bucket/output/",
                instance_type="ml.m5.xlarge",
            )
            assert result["JobName"] == "test-job-001"

    @pytest.mark.skipif(not MOTO_AVAILABLE, reason="moto not available")
    def test_submit_training_job_contains_arn(self):
        """Submitted training job result contains a TrainingJobArn."""
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            orchestrator = make_orchestrator(session)
            result = orchestrator.submit_training_job(
                job_name="test-job-arn",
                image_uri=IMAGE_URI,
                role_arn=ROLE_ARN,
                s3_input_uri="s3://my-bucket/train/",
                s3_output_uri="s3://my-bucket/output/",
            )
            assert "TrainingJobArn" in result

    @pytest.mark.skipif(not MOTO_AVAILABLE, reason="moto not available")
    def test_submit_spot_training_job(self):
        """Spot training job submission sets UseSpot=True in the result."""
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            orchestrator = make_orchestrator(session)
            result = orchestrator.submit_training_job(
                job_name="spot-job-001",
                image_uri=IMAGE_URI,
                role_arn=ROLE_ARN,
                s3_input_uri="s3://my-bucket/train/",
                s3_output_uri="s3://my-bucket/output/",
                use_spot=True,
                checkpoint_s3_uri="s3://my-bucket/checkpoints/",
            )
            assert result["UseSpot"] is True

    @pytest.mark.skipif(not MOTO_AVAILABLE, reason="moto not available")
    def test_submit_job_with_hyperparameters(self):
        """Training job submission accepts hyperparameters dict."""
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            orchestrator = make_orchestrator(session)
            result = orchestrator.submit_training_job(
                job_name="hp-job-001",
                image_uri=IMAGE_URI,
                role_arn=ROLE_ARN,
                s3_input_uri="s3://my-bucket/train/",
                s3_output_uri="s3://my-bucket/output/",
                hyperparameters={"epochs": "10", "lr": "0.001"},
            )
            assert result["JobName"] == "hp-job-001"


# ------------------------------------------------------------------ #
#  Job status and monitoring tests                                     #
# ------------------------------------------------------------------ #

class TestJobMonitoring:

    @pytest.mark.skipif(not MOTO_AVAILABLE, reason="moto not available")
    def test_get_job_status_after_submit(self):
        """Getting status of a submitted job returns a valid status dict."""
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            orchestrator = make_orchestrator(session)
            orchestrator.submit_training_job(
                job_name="status-job-001",
                image_uri=IMAGE_URI,
                role_arn=ROLE_ARN,
                s3_input_uri="s3://my-bucket/train/",
                s3_output_uri="s3://my-bucket/output/",
            )
            status = orchestrator.get_job_status("status-job-001")
            assert "Status" in status
            assert status["JobName"] == "status-job-001"

    @pytest.mark.skipif(not MOTO_AVAILABLE, reason="moto not available")
    def test_get_nonexistent_job_raises_value_error(self):
        """Getting status of a nonexistent job raises ValueError."""
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            orchestrator = make_orchestrator(session)
            with pytest.raises(ValueError, match="not found"):
                orchestrator.get_job_status("nonexistent-job-xyz")

    @pytest.mark.skipif(not MOTO_AVAILABLE, reason="moto not available")
    def test_list_training_jobs_returns_submitted(self):
        """list_training_jobs includes a job that was just submitted."""
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            orchestrator = make_orchestrator(session)
            orchestrator.submit_training_job(
                job_name="list-job-001",
                image_uri=IMAGE_URI,
                role_arn=ROLE_ARN,
                s3_input_uri="s3://my-bucket/train/",
                s3_output_uri="s3://my-bucket/output/",
            )
            jobs = orchestrator.list_training_jobs()
            job_names = [j["JobName"] for j in jobs]
            assert "list-job-001" in job_names

    @pytest.mark.skipif(not MOTO_AVAILABLE, reason="moto not available")
    def test_job_exists_true_after_submit(self):
        """job_exists returns True for a submitted job."""
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            orchestrator = make_orchestrator(session)
            orchestrator.submit_training_job(
                job_name="exists-job-001",
                image_uri=IMAGE_URI,
                role_arn=ROLE_ARN,
                s3_input_uri="s3://my-bucket/train/",
                s3_output_uri="s3://my-bucket/output/",
            )
            assert orchestrator.job_exists("exists-job-001") is True

    @pytest.mark.skipif(not MOTO_AVAILABLE, reason="moto not available")
    def test_job_exists_false_for_unknown(self):
        """job_exists returns False for a job that was never submitted."""
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            orchestrator = make_orchestrator(session)
            assert orchestrator.job_exists("never-submitted-job") is False


# ------------------------------------------------------------------ #
#  Cost estimation tests                                               #
# ------------------------------------------------------------------ #

class TestCostEstimation:

    def test_estimate_cost_on_demand(self):
        """On-demand cost estimate is positive and proportional to duration."""
        orchestrator = SageMakerOrchestrator(region=REGION, role_arn=ROLE_ARN,
                                              boto_session=MagicMock())
        result = orchestrator.estimate_job_cost(
            instance_type="ml.m5.xlarge",
            duration_seconds=3600,
            instance_count=1,
            use_spot=False,
        )
        assert result["estimated_usd"] > 0
        assert result["use_spot"] is False

    def test_estimate_cost_spot_is_cheaper(self):
        """Spot cost estimate is less than on-demand for same configuration."""
        orchestrator = SageMakerOrchestrator(region=REGION, role_arn=ROLE_ARN,
                                              boto_session=MagicMock())
        od = orchestrator.estimate_job_cost("ml.m5.xlarge", 3600, 1, False)
        spot = orchestrator.estimate_job_cost("ml.m5.xlarge", 3600, 1, True)
        assert spot["estimated_usd"] < od["estimated_usd"]

    def test_estimate_cost_scales_with_instance_count(self):
        """Cost with 4 instances is 4x cost with 1 instance."""
        orchestrator = SageMakerOrchestrator(region=REGION, role_arn=ROLE_ARN,
                                              boto_session=MagicMock())
        single = orchestrator.estimate_job_cost("ml.m5.xlarge", 3600, 1, False)
        multi = orchestrator.estimate_job_cost("ml.m5.xlarge", 3600, 4, False)
        assert abs(multi["estimated_usd"] - single["estimated_usd"] * 4) < 0.001

    def test_estimate_cost_unknown_instance_defaults(self):
        """Unknown instance type uses fallback price without raising."""
        orchestrator = SageMakerOrchestrator(region=REGION, role_arn=ROLE_ARN,
                                              boto_session=MagicMock())
        result = orchestrator.estimate_job_cost("ml.unknown.custom", 3600, 1, False)
        assert result["estimated_usd"] > 0


# ------------------------------------------------------------------ #
#  Idempotency helpers tests                                           #
# ------------------------------------------------------------------ #

class TestIdempotencyHelpers:

    def test_build_job_name_deterministic(self):
        """build_job_name produces the same name for same inputs."""
        orchestrator = SageMakerOrchestrator(region=REGION, role_arn=ROLE_ARN,
                                              boto_session=MagicMock())
        params = {"lr": 0.01, "epochs": 10}
        name1 = orchestrator.build_job_name("fraud-model", params)
        name2 = orchestrator.build_job_name("fraud-model", params)
        assert name1 == name2

    def test_build_job_name_max_63_chars(self):
        """Built job name does not exceed 63 characters."""
        orchestrator = SageMakerOrchestrator(region=REGION, role_arn=ROLE_ARN,
                                              boto_session=MagicMock())
        long_base = "a" * 60
        name = orchestrator.build_job_name(long_base, {"x": 1})
        assert len(name) <= 63

    def test_build_job_name_different_params_differ(self):
        """Different param dicts produce different job names."""
        orchestrator = SageMakerOrchestrator(region=REGION, role_arn=ROLE_ARN,
                                              boto_session=MagicMock())
        name1 = orchestrator.build_job_name("model", {"lr": 0.01})
        name2 = orchestrator.build_job_name("model", {"lr": 0.001})
        assert name1 != name2

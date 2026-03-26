"""
Tests for data_lake_manager.py — S3 data lake management.
Uses moto to mock the AWS S3 API.
"""

import os
import sys
import json
import tempfile
import pytest
import boto3

# Make src importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_lake_manager import DataLakeManager

try:
    from moto import mock_aws
    MOTO_AVAILABLE = True
except ImportError:
    try:
        from moto import mock_s3 as mock_aws
        MOTO_AVAILABLE = True
    except ImportError:
        MOTO_AVAILABLE = False

REGION = "us-east-1"
BUCKET = "test-ml-data-lake"


@pytest.fixture
def mocked_manager():
    """Provide a DataLakeManager with a mocked S3 bucket."""
    if not MOTO_AVAILABLE:
        pytest.skip("moto not available")
    with mock_aws():
        session = boto3.Session(region_name=REGION)
        mgr = DataLakeManager(bucket_name=BUCKET, region=REGION, boto_session=session)
        mgr.ensure_bucket(enable_versioning=True)
        yield mgr


@pytest.fixture
def sample_file(tmp_path):
    """Create a small sample CSV file for upload tests."""
    p = tmp_path / "train_data.csv"
    p.write_text("feature1,feature2,label\n1,2,0\n3,4,1\n5,6,0\n")
    return str(p)


# ------------------------------------------------------------------ #
#  Bucket management tests                                             #
# ------------------------------------------------------------------ #

class TestBucketManagement:

    def test_ensure_bucket_creates_bucket(self):
        """ensure_bucket creates the S3 bucket successfully."""
        if not MOTO_AVAILABLE:
            pytest.skip("moto not available")
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            mgr = DataLakeManager(BUCKET, REGION, boto_session=session)
            mgr.ensure_bucket()
            s3 = session.client("s3", region_name=REGION)
            resp = s3.list_buckets()
            names = [b["Name"] for b in resp["Buckets"]]
            assert BUCKET in names

    def test_ensure_bucket_is_idempotent(self):
        """ensure_bucket called twice does not raise an error."""
        if not MOTO_AVAILABLE:
            pytest.skip("moto not available")
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            mgr = DataLakeManager(BUCKET, REGION, boto_session=session)
            mgr.ensure_bucket()
            mgr.ensure_bucket()  # Second call should not raise

    def test_versioning_enabled(self, mocked_manager):
        """Versioning is enabled on the data lake bucket."""
        status = mocked_manager.get_versioning_status()
        assert status == "Enabled"


# ------------------------------------------------------------------ #
#  Dataset upload and listing tests                                    #
# ------------------------------------------------------------------ #

class TestDatasetOperations:

    def test_upload_dataset_returns_s3_uri(self, mocked_manager, sample_file):
        """Uploading a dataset returns a result with a valid S3 URI."""
        result = mocked_manager.upload_dataset(sample_file, "fraud-features", "v1.0.0")
        assert result["s3_uri"].startswith(f"s3://{BUCKET}/")
        assert "fraud-features" in result["s3_uri"]

    def test_upload_dataset_returns_checksum(self, mocked_manager, sample_file):
        """Upload result includes a non-empty MD5 checksum."""
        result = mocked_manager.upload_dataset(sample_file, "fraud-features", "v1.0.0")
        assert len(result["checksum_md5"]) == 32  # MD5 hex digest is 32 chars

    def test_list_dataset_versions_after_upload(self, mocked_manager, sample_file):
        """Uploaded dataset appears in list_dataset_versions."""
        mocked_manager.upload_dataset(sample_file, "customer-churn", "v2.0.0")
        versions = mocked_manager.list_dataset_versions("customer-churn")
        assert len(versions) >= 1
        assert any("v2.0.0" in v["version"] for v in versions)

    def test_get_dataset_uri_format(self, mocked_manager):
        """get_dataset_uri returns correctly formatted S3 URI."""
        uri = mocked_manager.get_dataset_uri("my-dataset", "v1.5.0")
        assert uri == f"s3://{BUCKET}/datasets/my-dataset/v1.5.0/"

    def test_delete_dataset_version(self, mocked_manager, sample_file):
        """Deleting a dataset version removes the objects."""
        mocked_manager.upload_dataset(sample_file, "deletable-ds", "v1.0.0")
        count = mocked_manager.delete_dataset_version("deletable-ds", "v1.0.0")
        assert count >= 1
        # After deletion, listing that version should return empty
        versions = mocked_manager.list_dataset_versions("deletable-ds")
        assert not any("v1.0.0" in v.get("version", "") for v in versions)


# ------------------------------------------------------------------ #
#  Lifecycle policy tests                                              #
# ------------------------------------------------------------------ #

class TestLifecyclePolicy:

    def test_apply_lifecycle_policy(self, mocked_manager):
        """Applying a lifecycle policy succeeds without error."""
        mocked_manager.apply_lifecycle_policy(raw_expiry_days=365)
        # If we get here without exception, it passed

    def test_get_lifecycle_rules_after_apply(self, mocked_manager):
        """After applying a lifecycle policy, rules are retrievable."""
        mocked_manager.apply_lifecycle_policy()
        rules = mocked_manager.get_lifecycle_rules()
        assert len(rules) > 0

    def test_get_lifecycle_rules_empty_before_apply(self):
        """get_lifecycle_rules returns empty list when no policy set."""
        if not MOTO_AVAILABLE:
            pytest.skip("moto not available")
        with mock_aws():
            session = boto3.Session(region_name=REGION)
            mgr = DataLakeManager("fresh-bucket", REGION, boto_session=session)
            mgr.ensure_bucket()
            rules = mgr.get_lifecycle_rules()
            assert rules == []


# ------------------------------------------------------------------ #
#  Metadata and catalogue tests                                        #
# ------------------------------------------------------------------ #

class TestMetadataAndCatalogue:

    def test_put_and_get_metadata(self, mocked_manager):
        """Metadata stored via put_dataset_metadata is retrievable."""
        meta = {"row_count": 50000, "features": ["age", "income", "score"], "schema_version": "1"}
        mocked_manager.put_dataset_metadata("loan-ds", "v3.0.0", meta)
        result = mocked_manager.get_dataset_metadata("loan-ds", "v3.0.0")
        assert result is not None
        assert result["row_count"] == 50000
        assert result["dataset_name"] == "loan-ds"

    def test_get_metadata_returns_none_when_missing(self, mocked_manager):
        """get_dataset_metadata returns None when no metadata exists."""
        result = mocked_manager.get_dataset_metadata("nonexistent-ds", "v9.9.9")
        assert result is None

    def test_validate_dataset_fails_for_missing_data(self, mocked_manager):
        """Validation fails for a dataset that was never uploaded."""
        result = mocked_manager.validate_dataset("ghost-dataset", "v1.0.0")
        assert result["passed"] is False
        assert len(result["issues"]) > 0

    def test_validate_dataset_passes_after_upload_and_metadata(self, mocked_manager, sample_file):
        """Validation passes when data is uploaded and metadata is stored."""
        mocked_manager.upload_dataset(sample_file, "valid-ds", "v1.0.0")
        mocked_manager.put_dataset_metadata("valid-ds", "v1.0.0", {"rows": 3})
        result = mocked_manager.validate_dataset("valid-ds", "v1.0.0")
        assert result["passed"] is True
        assert result["file_count"] >= 1

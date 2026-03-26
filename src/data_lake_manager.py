"""
data_lake_manager.py — S3 data lake management for ML datasets.

Provides platform-level abstractions for:
- Dataset registration and versioning
- S3 lifecycle policy management
- Dataset access control via bucket policies
- Data catalogue metadata management
- Dataset health validation
"""

import os
import json
import hashlib
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)


class DataLakeManager:
    """
    Manages S3-based data lake for ML training datasets.
    Supports versioning, lifecycle policies, and access control.
    """

    def __init__(
        self,
        bucket_name: str,
        region: str = "eu-west-2",
        boto_session: Optional[boto3.Session] = None,
    ):
        """
        Initialise the data lake manager.

        Args:
            bucket_name: S3 bucket name for the data lake
            region: AWS region
            boto_session: Optional pre-configured boto3 session (useful for moto testing)
        """
        self.bucket_name = bucket_name
        self.region = region
        session = boto_session or boto3.Session(region_name=region)
        self.s3 = session.client("s3", region_name=region)
        logger.info(f"DataLakeManager initialised: bucket={bucket_name}")

    # ------------------------------------------------------------------ #
    #  Bucket management                                                   #
    # ------------------------------------------------------------------ #

    def ensure_bucket(self, enable_versioning: bool = True) -> None:
        """
        Create the data lake bucket if it doesn't exist, and enable versioning.

        Args:
            enable_versioning: Whether to enable S3 object versioning
        """
        try:
            self.s3.head_bucket(Bucket=self.bucket_name)
            logger.info(f"Bucket '{self.bucket_name}' already exists")
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                create_kwargs: Dict[str, Any] = {"Bucket": self.bucket_name}
                if self.region != "us-east-1":
                    create_kwargs["CreateBucketConfiguration"] = {
                        "LocationConstraint": self.region
                    }
                self.s3.create_bucket(**create_kwargs)
                logger.info(f"Created bucket '{self.bucket_name}'")
            else:
                raise

        if enable_versioning:
            self.s3.put_bucket_versioning(
                Bucket=self.bucket_name,
                VersioningConfiguration={"Status": "Enabled"},
            )
            logger.info(f"Versioning enabled on '{self.bucket_name}'")

    def get_versioning_status(self) -> str:
        """
        Get the versioning status of the data lake bucket.

        Returns:
            'Enabled', 'Suspended', or 'Disabled'
        """
        resp = self.s3.get_bucket_versioning(Bucket=self.bucket_name)
        return resp.get("Status", "Disabled")

    # ------------------------------------------------------------------ #
    #  Dataset operations                                                  #
    # ------------------------------------------------------------------ #

    def upload_dataset(
        self,
        local_path: str,
        dataset_name: str,
        version: str,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Upload a dataset file to the data lake with version tagging.

        Args:
            local_path: Local file path to upload
            dataset_name: Logical dataset name (used as S3 key prefix)
            version: Dataset version string, e.g. 'v1.0.0'
            metadata: Optional S3 object metadata key-value pairs

        Returns:
            Dict with s3_key, version_id, checksum, upload_time
        """
        filename = os.path.basename(local_path)
        s3_key = f"datasets/{dataset_name}/{version}/{filename}"

        # Compute MD5 checksum for integrity verification
        with open(local_path, "rb") as f:
            content = f.read()
        checksum = hashlib.md5(content).hexdigest()

        extra_args: Dict[str, Any] = {
            "Metadata": {
                "dataset_name": dataset_name,
                "version": version,
                "checksum_md5": checksum,
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
                **(metadata or {}),
            }
        }

        self.s3.upload_file(local_path, self.bucket_name, s3_key, ExtraArgs=extra_args)

        # Retrieve the version ID assigned by S3 versioning
        head = self.s3.head_object(Bucket=self.bucket_name, Key=s3_key)
        version_id = head.get("VersionId", "")

        logger.info(f"Uploaded dataset {dataset_name}@{version} -> s3://{self.bucket_name}/{s3_key}")
        return {
            "s3_key": s3_key,
            "s3_uri": f"s3://{self.bucket_name}/{s3_key}",
            "version_id": version_id,
            "checksum_md5": checksum,
            "upload_time": datetime.now(timezone.utc).isoformat(),
        }

    def list_dataset_versions(self, dataset_name: str) -> List[Dict[str, Any]]:
        """
        List all versions of a dataset available in the data lake.

        Args:
            dataset_name: Logical dataset name

        Returns:
            List of dicts with version, s3_key, size_bytes, last_modified
        """
        prefix = f"datasets/{dataset_name}/"
        paginator = self.s3.get_paginator("list_objects_v2")
        results = []
        for page in paginator.paginate(Bucket=self.bucket_name, Prefix=prefix, Delimiter="/"):
            for cp in page.get("CommonPrefixes", []):
                version_prefix = cp["Prefix"]
                version = version_prefix.rstrip("/").split("/")[-1]
                # List files under this version
                sub_resp = self.s3.list_objects_v2(
                    Bucket=self.bucket_name, Prefix=version_prefix
                )
                for obj in sub_resp.get("Contents", []):
                    results.append({
                        "dataset_name": dataset_name,
                        "version": version,
                        "s3_key": obj["Key"],
                        "s3_uri": f"s3://{self.bucket_name}/{obj['Key']}",
                        "size_bytes": obj["Size"],
                        "last_modified": str(obj["LastModified"]),
                    })
        return results

    def get_dataset_uri(self, dataset_name: str, version: str) -> str:
        """
        Get the S3 URI prefix for a specific dataset version.

        Args:
            dataset_name: Logical dataset name
            version: Dataset version string

        Returns:
            S3 URI prefix string
        """
        return f"s3://{self.bucket_name}/datasets/{dataset_name}/{version}/"

    def delete_dataset_version(self, dataset_name: str, version: str) -> int:
        """
        Delete all objects for a specific dataset version.

        Args:
            dataset_name: Logical dataset name
            version: Version to delete

        Returns:
            Number of objects deleted
        """
        prefix = f"datasets/{dataset_name}/{version}/"
        resp = self.s3.list_objects_v2(Bucket=self.bucket_name, Prefix=prefix)
        objects = [{"Key": obj["Key"]} for obj in resp.get("Contents", [])]
        if objects:
            self.s3.delete_objects(
                Bucket=self.bucket_name,
                Delete={"Objects": objects},
            )
            logger.info(f"Deleted {len(objects)} objects for {dataset_name}@{version}")
        return len(objects)

    # ------------------------------------------------------------------ #
    #  Lifecycle policies                                                  #
    # ------------------------------------------------------------------ #

    def apply_lifecycle_policy(
        self,
        raw_expiry_days: int = 365,
        processed_transition_days: int = 90,
        archive_prefix: str = "archive/",
    ) -> None:
        """
        Apply a tiered S3 lifecycle policy to the data lake bucket.

        Policy rules:
        - Raw datasets: expire after raw_expiry_days
        - Processed datasets: transition to Glacier after processed_transition_days
        - Archive prefix: transition to Glacier Instant Retrieval immediately

        Args:
            raw_expiry_days: Days before raw data objects expire
            processed_transition_days: Days before processed data transitions to Glacier
            archive_prefix: S3 prefix for archive tier
        """
        lifecycle_config = {
            "Rules": [
                {
                    "ID": "raw-data-expiry",
                    "Status": "Enabled",
                    "Filter": {"Prefix": "datasets/raw/"},
                    "Expiration": {"Days": raw_expiry_days},
                },
                {
                    "ID": "processed-data-glacier",
                    "Status": "Enabled",
                    "Filter": {"Prefix": "datasets/processed/"},
                    "Transitions": [
                        {
                            "Days": processed_transition_days,
                            "StorageClass": "GLACIER",
                        }
                    ],
                },
                {
                    "ID": "archive-tier",
                    "Status": "Enabled",
                    "Filter": {"Prefix": archive_prefix},
                    "Transitions": [
                        {
                            "Days": 0,
                            "StorageClass": "GLACIER_IR",
                        }
                    ],
                },
            ]
        }
        self.s3.put_bucket_lifecycle_configuration(
            Bucket=self.bucket_name,
            LifecycleConfiguration=lifecycle_config,
        )
        logger.info(f"Applied lifecycle policy to bucket '{self.bucket_name}'")

    def get_lifecycle_rules(self) -> List[Dict[str, Any]]:
        """
        Retrieve the current lifecycle rules for the data lake bucket.

        Returns:
            List of lifecycle rule dicts, or empty list if none configured
        """
        try:
            resp = self.s3.get_bucket_lifecycle_configuration(Bucket=self.bucket_name)
            return resp.get("Rules", [])
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchLifecycleConfiguration":
                return []
            raise

    # ------------------------------------------------------------------ #
    #  Metadata & catalogue                                                #
    # ------------------------------------------------------------------ #

    def put_dataset_metadata(
        self, dataset_name: str, version: str, metadata: Dict[str, Any]
    ) -> None:
        """
        Store dataset metadata as a JSON catalogue entry in S3.

        Args:
            dataset_name: Logical dataset name
            version: Dataset version string
            metadata: Metadata dict to store (schema, row count, feature list, etc.)
        """
        key = f"catalogue/{dataset_name}/{version}/metadata.json"
        body = json.dumps(
            {
                "dataset_name": dataset_name,
                "version": version,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                **metadata,
            },
            indent=2,
        ).encode("utf-8")
        self.s3.put_object(Bucket=self.bucket_name, Key=key, Body=body, ContentType="application/json")
        logger.info(f"Stored metadata for {dataset_name}@{version}")

    def get_dataset_metadata(self, dataset_name: str, version: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve dataset metadata from the catalogue.

        Args:
            dataset_name: Logical dataset name
            version: Dataset version string

        Returns:
            Metadata dict or None if not found
        """
        key = f"catalogue/{dataset_name}/{version}/metadata.json"
        try:
            resp = self.s3.get_object(Bucket=self.bucket_name, Key=key)
            return json.loads(resp["Body"].read().decode("utf-8"))
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                return None
            raise

    # ------------------------------------------------------------------ #
    #  Validation                                                          #
    # ------------------------------------------------------------------ #

    def validate_dataset(self, dataset_name: str, version: str) -> Dict[str, Any]:
        """
        Validate that a dataset version exists and has expected metadata.

        Args:
            dataset_name: Logical dataset name
            version: Dataset version string

        Returns:
            Validation result dict with passed, issues list, file_count, total_bytes
        """
        issues = []
        prefix = f"datasets/{dataset_name}/{version}/"
        resp = self.s3.list_objects_v2(Bucket=self.bucket_name, Prefix=prefix)
        objects = resp.get("Contents", [])

        if not objects:
            issues.append(f"No files found at s3://{self.bucket_name}/{prefix}")

        total_bytes = sum(obj["Size"] for obj in objects)
        if total_bytes == 0:
            issues.append("Dataset files have zero total size")

        # Check catalogue entry exists
        metadata = self.get_dataset_metadata(dataset_name, version)
        if metadata is None:
            issues.append(f"No catalogue metadata found for {dataset_name}@{version}")

        return {
            "dataset_name": dataset_name,
            "version": version,
            "passed": len(issues) == 0,
            "issues": issues,
            "file_count": len(objects),
            "total_bytes": total_bytes,
        }

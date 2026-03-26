"""
mlflow_manager.py — MLflow experiment tracking and model registry management.

Provides platform-level abstractions for:
- Creating and managing experiments
- Logging runs with metrics, params, and artifacts
- Model registry operations: registration, staging, production promotion
- Experiment comparison and cleanup utilities
"""

import os
import json
import hashlib
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from mlflow.entities import ViewType
from mlflow.exceptions import MlflowException

logger = logging.getLogger(__name__)


class MLflowManager:
    """
    Central manager for MLflow experiment tracking and model registry.
    Designed for AI platform teams supporting multiple data science squads.
    """

    def __init__(self, tracking_uri: str, s3_artifact_root: Optional[str] = None):
        """
        Initialise the MLflow manager.

        Args:
            tracking_uri: MLflow tracking server URI (local path or remote URI)
            s3_artifact_root: S3 URI prefix for artifact storage, e.g. s3://bucket/mlflow
        """
        self.tracking_uri = tracking_uri
        self.s3_artifact_root = s3_artifact_root
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=tracking_uri)
        logger.info(f"MLflowManager initialised: tracking_uri={tracking_uri}")

    # ------------------------------------------------------------------ #
    #  Experiment management                                               #
    # ------------------------------------------------------------------ #

    def get_or_create_experiment(self, name: str, tags: Optional[Dict[str, str]] = None) -> str:
        """
        Get an existing experiment by name, or create it if it doesn't exist.

        Args:
            name: Experiment name
            tags: Optional key-value tags to attach to the experiment

        Returns:
            Experiment ID string
        """
        experiment = self.client.get_experiment_by_name(name)
        if experiment is not None:
            if experiment.lifecycle_stage == "deleted":
                raise ValueError(f"Experiment '{name}' exists but has been deleted.")
            logger.info(f"Found existing experiment '{name}' (id={experiment.experiment_id})")
            return experiment.experiment_id

        artifact_location = None
        if self.s3_artifact_root:
            artifact_location = f"{self.s3_artifact_root}/{name}"

        experiment_id = self.client.create_experiment(
            name=name,
            artifact_location=artifact_location,
            tags=tags or {},
        )
        logger.info(f"Created experiment '{name}' (id={experiment_id})")
        return experiment_id

    def list_experiments(self, view_type: str = "active") -> List[Dict[str, Any]]:
        """
        List all experiments.

        Args:
            view_type: 'active', 'deleted', or 'all'

        Returns:
            List of experiment dicts with id, name, lifecycle_stage, tags
        """
        vt_map = {
            "active": ViewType.ACTIVE_ONLY,
            "deleted": ViewType.DELETED_ONLY,
            "all": ViewType.ALL,
        }
        vt = vt_map.get(view_type, ViewType.ACTIVE_ONLY)
        experiments = self.client.search_experiments(view_type=vt)
        return [
            {
                "experiment_id": e.experiment_id,
                "name": e.name,
                "lifecycle_stage": e.lifecycle_stage,
                "artifact_location": e.artifact_location,
                "tags": dict(e.tags),
            }
            for e in experiments
        ]

    def delete_experiment(self, experiment_id: str) -> None:
        """Soft-delete an experiment by ID."""
        self.client.delete_experiment(experiment_id)
        logger.info(f"Deleted experiment id={experiment_id}")

    # ------------------------------------------------------------------ #
    #  Run management                                                      #
    # ------------------------------------------------------------------ #

    def start_run(
        self,
        experiment_id: str,
        run_name: str,
        params: Optional[Dict[str, Any]] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> str:
        """
        Start a new MLflow run and log initial params and tags.

        Args:
            experiment_id: Parent experiment ID
            run_name: Human-readable run name
            params: Hyperparameters or config to log
            tags: Run-level tags

        Returns:
            Run ID string
        """
        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=run_name,
            tags=tags or {},
        ) as run:
            if params:
                mlflow.log_params(params)
            run_id = run.info.run_id

        logger.info(f"Started run '{run_name}' (id={run_id}) in experiment {experiment_id}")
        return run_id

    def log_metrics(self, run_id: str, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """
        Log metrics to an existing run.

        Args:
            run_id: Target run ID
            metrics: Dict of metric_name -> value
            step: Optional training step/epoch number
        """
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics, step=step)
        logger.debug(f"Logged metrics to run {run_id}: {metrics}")

    def log_artifact(self, run_id: str, local_path: str, artifact_path: Optional[str] = None) -> None:
        """
        Upload a local file or directory as a run artifact.

        Args:
            run_id: Target run ID
            local_path: Local file or directory path
            artifact_path: Optional subdirectory within the artifact store
        """
        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifact(local_path, artifact_path=artifact_path)
        logger.info(f"Logged artifact '{local_path}' to run {run_id}")

    def get_run(self, run_id: str) -> Dict[str, Any]:
        """
        Retrieve run metadata, params, and metrics.

        Args:
            run_id: Run ID to fetch

        Returns:
            Dict with run_id, status, params, metrics, tags, start_time
        """
        run = self.client.get_run(run_id)
        return {
            "run_id": run.info.run_id,
            "status": run.info.status,
            "experiment_id": run.info.experiment_id,
            "start_time": run.info.start_time,
            "end_time": run.info.end_time,
            "params": dict(run.data.params),
            "metrics": dict(run.data.metrics),
            "tags": dict(run.data.tags),
        }

    def search_runs(
        self,
        experiment_ids: List[str],
        filter_string: str = "",
        max_results: int = 100,
        order_by: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search runs across experiments with optional filter expressions.

        Args:
            experiment_ids: List of experiment IDs to search
            filter_string: MLflow filter string, e.g. "metrics.accuracy > 0.9"
            max_results: Maximum number of runs to return
            order_by: List of order-by clauses, e.g. ["metrics.accuracy DESC"]

        Returns:
            List of run dicts
        """
        runs = self.client.search_runs(
            experiment_ids=experiment_ids,
            filter_string=filter_string,
            max_results=max_results,
            order_by=order_by or [],
        )
        return [
            {
                "run_id": r.info.run_id,
                "status": r.info.status,
                "params": dict(r.data.params),
                "metrics": dict(r.data.metrics),
                "tags": dict(r.data.tags),
            }
            for r in runs
        ]

    # ------------------------------------------------------------------ #
    #  Model registry                                                      #
    # ------------------------------------------------------------------ #

    def register_model(self, run_id: str, model_uri: str, model_name: str) -> Dict[str, Any]:
        """
        Register a model from a run into the MLflow Model Registry.

        Args:
            run_id: Source run ID (for reference)
            model_uri: URI of the model artifact, e.g. 'runs:/<run_id>/model'
            model_name: Registered model name

        Returns:
            Dict with name, version, current_stage, status
        """
        mv = mlflow.register_model(model_uri=model_uri, name=model_name)
        logger.info(f"Registered model '{model_name}' version {mv.version} from run {run_id}")
        return {
            "name": mv.name,
            "version": mv.version,
            "current_stage": mv.current_stage,
            "status": mv.status,
            "run_id": mv.run_id,
        }

    def transition_model_stage(
        self,
        model_name: str,
        version: int,
        stage: str,
        archive_existing: bool = True,
    ) -> Dict[str, Any]:
        """
        Transition a model version to a new stage (Staging / Production / Archived).

        Args:
            model_name: Registered model name
            version: Model version number
            stage: Target stage — 'Staging', 'Production', or 'Archived'
            archive_existing: Whether to archive existing models in that stage

        Returns:
            Updated model version dict
        """
        valid_stages = {"Staging", "Production", "Archived", "None"}
        if stage not in valid_stages:
            raise ValueError(f"Invalid stage '{stage}'. Must be one of {valid_stages}")

        mv = self.client.transition_model_version_stage(
            name=model_name,
            version=str(version),
            stage=stage,
            archive_existing_versions=archive_existing,
        )
        logger.info(f"Transitioned {model_name} v{version} to {stage}")
        return {
            "name": mv.name,
            "version": mv.version,
            "current_stage": mv.current_stage,
            "status": mv.status,
        }

    def get_production_model(self, model_name: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve the current Production version of a registered model.

        Args:
            model_name: Registered model name

        Returns:
            Model version dict or None if no production version exists
        """
        versions = self.client.get_latest_versions(model_name, stages=["Production"])
        if not versions:
            logger.warning(f"No Production version found for model '{model_name}'")
            return None
        mv = versions[0]
        return {
            "name": mv.name,
            "version": mv.version,
            "current_stage": mv.current_stage,
            "run_id": mv.run_id,
            "source": mv.source,
        }

    def list_registered_models(self) -> List[Dict[str, Any]]:
        """
        List all registered models in the model registry.

        Returns:
            List of model dicts with name and latest versions
        """
        models = self.client.search_registered_models()
        return [
            {
                "name": m.name,
                "latest_versions": [
                    {"version": v.version, "stage": v.current_stage}
                    for v in m.latest_versions
                ],
                "tags": dict(m.tags),
            }
            for m in models
        ]

    def delete_model_version(self, model_name: str, version: int) -> None:
        """Delete a specific model version from the registry."""
        self.client.delete_model_version(name=model_name, version=str(version))
        logger.info(f"Deleted model '{model_name}' version {version}")

    # ------------------------------------------------------------------ #
    #  Utility helpers                                                     #
    # ------------------------------------------------------------------ #

    def compute_run_hash(self, params: Dict[str, Any]) -> str:
        """
        Compute a deterministic hash of run parameters for idempotency checks.

        Args:
            params: Parameter dict

        Returns:
            Short hex hash string (8 chars)
        """
        serialised = json.dumps(params, sort_keys=True)
        return hashlib.sha256(serialised.encode()).hexdigest()[:8]

    def find_run_by_hash(self, experiment_id: str, param_hash: str) -> Optional[str]:
        """
        Find an existing run matching a parameter hash tag, to avoid re-running.

        Args:
            experiment_id: Experiment to search
            param_hash: Hash string from compute_run_hash

        Returns:
            run_id if found, else None
        """
        runs = self.client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.param_hash = '{param_hash}'",
        )
        if runs:
            return runs[0].info.run_id
        return None

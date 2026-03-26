"""
Tests for mlflow_manager.py — MLflow experiment tracking and model registry.
Uses a local file-based MLflow tracking store for full isolation.
"""

import os
import sys
import json
import tempfile
import shutil
import pytest

# Make src importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mlflow_manager import MLflowManager
import mlflow


@pytest.fixture
def tmp_tracking_dir(tmp_path):
    """Create a temporary directory for the MLflow tracking store."""
    tracking_dir = tmp_path / "mlruns"
    tracking_dir.mkdir()
    return str(tracking_dir)


@pytest.fixture
def manager(tmp_path):
    """Provide an MLflowManager with a SQLite-backed tracking store.
    SQLite works cross-platform including Windows.
    """
    db_path = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path}"
    return MLflowManager(tracking_uri=tracking_uri)


# ------------------------------------------------------------------ #
#  Experiment management                                               #
# ------------------------------------------------------------------ #

class TestExperimentManagement:

    def test_create_new_experiment(self, manager):
        """Creating a new experiment returns a valid experiment ID string."""
        exp_id = manager.get_or_create_experiment("test-exp-create")
        assert isinstance(exp_id, str)
        assert len(exp_id) > 0

    def test_get_existing_experiment_is_idempotent(self, manager):
        """Calling get_or_create twice for the same name returns the same ID."""
        exp_id_1 = manager.get_or_create_experiment("test-exp-idempotent")
        exp_id_2 = manager.get_or_create_experiment("test-exp-idempotent")
        assert exp_id_1 == exp_id_2

    def test_list_experiments_returns_created(self, manager):
        """A freshly created experiment appears in list_experiments."""
        manager.get_or_create_experiment("test-list-exp")
        experiments = manager.list_experiments()
        names = [e["name"] for e in experiments]
        assert "test-list-exp" in names

    def test_experiment_has_required_fields(self, manager):
        """Experiment dicts contain all required fields."""
        manager.get_or_create_experiment("test-fields-exp")
        experiments = manager.list_experiments()
        for e in experiments:
            if e["name"] == "test-fields-exp":
                assert "experiment_id" in e
                assert "lifecycle_stage" in e
                assert "artifact_location" in e
                return
        pytest.fail("Expected experiment not found")

    def test_delete_experiment(self, manager):
        """Deleting an experiment changes its lifecycle stage to 'deleted'."""
        exp_id = manager.get_or_create_experiment("test-delete-exp")
        manager.delete_experiment(exp_id)
        all_experiments = manager.list_experiments(view_type="all")
        deleted = [e for e in all_experiments if e["experiment_id"] == exp_id]
        assert len(deleted) == 1
        assert deleted[0]["lifecycle_stage"] == "deleted"


# ------------------------------------------------------------------ #
#  Run management                                                      #
# ------------------------------------------------------------------ #

class TestRunManagement:

    def test_start_run_returns_run_id(self, manager):
        """Starting a run returns a non-empty run ID string."""
        exp_id = manager.get_or_create_experiment("run-mgmt-exp")
        run_id = manager.start_run(exp_id, "test-run-1", params={"lr": "0.01"})
        assert isinstance(run_id, str)
        assert len(run_id) > 0

    def test_get_run_returns_params(self, manager):
        """Getting a run returns the params that were logged."""
        exp_id = manager.get_or_create_experiment("run-params-exp")
        run_id = manager.start_run(exp_id, "params-run", params={"epochs": "10", "batch_size": "32"})
        run = manager.get_run(run_id)
        assert run["params"]["epochs"] == "10"
        assert run["params"]["batch_size"] == "32"

    def test_log_metrics_stored_on_run(self, manager):
        """Metrics logged to a run are retrievable via get_run."""
        exp_id = manager.get_or_create_experiment("metrics-exp")
        run_id = manager.start_run(exp_id, "metrics-run")
        manager.log_metrics(run_id, {"accuracy": 0.95, "loss": 0.12})
        run = manager.get_run(run_id)
        assert abs(run["metrics"]["accuracy"] - 0.95) < 1e-6
        assert abs(run["metrics"]["loss"] - 0.12) < 1e-6

    def test_search_runs_by_metric_filter(self, manager):
        """Search runs with a metric filter returns only matching runs."""
        exp_id = manager.get_or_create_experiment("search-exp")
        run_id_a = manager.start_run(exp_id, "search-run-a")
        run_id_b = manager.start_run(exp_id, "search-run-b")
        manager.log_metrics(run_id_a, {"accuracy": 0.95})
        manager.log_metrics(run_id_b, {"accuracy": 0.70})

        results = manager.search_runs(
            experiment_ids=[exp_id],
            filter_string="metrics.accuracy > 0.90",
        )
        run_ids = [r["run_id"] for r in results]
        assert run_id_a in run_ids
        assert run_id_b not in run_ids

    def test_search_runs_order_by_metric(self, manager):
        """Search runs with order_by returns runs in expected order."""
        exp_id = manager.get_or_create_experiment("orderby-exp")
        run_id_1 = manager.start_run(exp_id, "order-run-1")
        run_id_2 = manager.start_run(exp_id, "order-run-2")
        manager.log_metrics(run_id_1, {"val_loss": 0.30})
        manager.log_metrics(run_id_2, {"val_loss": 0.10})
        results = manager.search_runs(
            experiment_ids=[exp_id],
            order_by=["metrics.val_loss ASC"],
        )
        assert results[0]["run_id"] == run_id_2


# ------------------------------------------------------------------ #
#  Model registry                                                      #
# ------------------------------------------------------------------ #

class TestModelRegistry:

    def test_register_model_returns_version_1(self, manager):
        """First registration of a model produces version 1."""
        exp_id = manager.get_or_create_experiment("registry-exp")
        run_id = manager.start_run(exp_id, "registry-run")

        with mlflow.start_run(run_id=run_id):
            mlflow.log_param("registered", "true")
            # Log a dummy sklearn model
            from sklearn.linear_model import LogisticRegression
            model = LogisticRegression()
            mlflow.sklearn.log_model(model, "model")

        model_uri = f"runs:/{run_id}/model"
        result = manager.register_model(run_id, model_uri, "test-model-v1")
        assert result["name"] == "test-model-v1"
        assert int(result["version"]) == 1

    def test_transition_model_to_staging(self, manager):
        """Model version can be transitioned to Staging stage."""
        exp_id = manager.get_or_create_experiment("staging-exp")
        run_id = manager.start_run(exp_id, "staging-run")
        with mlflow.start_run(run_id=run_id):
            from sklearn.linear_model import LogisticRegression
            mlflow.sklearn.log_model(LogisticRegression(), "model")
        model_uri = f"runs:/{run_id}/model"
        reg = manager.register_model(run_id, model_uri, "staging-model")
        result = manager.transition_model_stage("staging-model", int(reg["version"]), "Staging")
        assert result["current_stage"] == "Staging"

    def test_transition_model_to_production(self, manager):
        """Model version can be transitioned to Production stage."""
        exp_id = manager.get_or_create_experiment("prod-exp")
        run_id = manager.start_run(exp_id, "prod-run")
        with mlflow.start_run(run_id=run_id):
            from sklearn.linear_model import LogisticRegression
            mlflow.sklearn.log_model(LogisticRegression(), "model")
        model_uri = f"runs:/{run_id}/model"
        reg = manager.register_model(run_id, model_uri, "prod-model")
        result = manager.transition_model_stage("prod-model", int(reg["version"]), "Production")
        assert result["current_stage"] == "Production"

    def test_invalid_stage_raises_value_error(self, manager):
        """Transitioning to an invalid stage raises ValueError."""
        exp_id = manager.get_or_create_experiment("invalid-stage-exp")
        run_id = manager.start_run(exp_id, "invalid-stage-run")
        with mlflow.start_run(run_id=run_id):
            from sklearn.linear_model import LogisticRegression
            mlflow.sklearn.log_model(LogisticRegression(), "model")
        model_uri = f"runs:/{run_id}/model"
        reg = manager.register_model(run_id, model_uri, "invalid-stage-model")
        with pytest.raises(ValueError, match="Invalid stage"):
            manager.transition_model_stage("invalid-stage-model", int(reg["version"]), "Canary")

    def test_list_registered_models(self, manager):
        """list_registered_models returns all registered models."""
        exp_id = manager.get_or_create_experiment("list-models-exp")
        run_id = manager.start_run(exp_id, "list-models-run")
        with mlflow.start_run(run_id=run_id):
            from sklearn.linear_model import LogisticRegression
            mlflow.sklearn.log_model(LogisticRegression(), "model")
        model_uri = f"runs:/{run_id}/model"
        manager.register_model(run_id, model_uri, "list-check-model")
        models = manager.list_registered_models()
        names = [m["name"] for m in models]
        assert "list-check-model" in names


# ------------------------------------------------------------------ #
#  Utility helpers                                                     #
# ------------------------------------------------------------------ #

class TestUtilityHelpers:

    def test_compute_run_hash_is_deterministic(self, manager):
        """Same params always produce the same hash."""
        params = {"lr": 0.01, "epochs": 10, "batch_size": 32}
        h1 = manager.compute_run_hash(params)
        h2 = manager.compute_run_hash(params)
        assert h1 == h2

    def test_compute_run_hash_differs_for_different_params(self, manager):
        """Different params produce different hashes."""
        h1 = manager.compute_run_hash({"lr": 0.01})
        h2 = manager.compute_run_hash({"lr": 0.001})
        assert h1 != h2

    def test_compute_run_hash_length_is_8(self, manager):
        """Hash output is exactly 8 characters."""
        h = manager.compute_run_hash({"x": 1})
        assert len(h) == 8

    def test_find_run_by_hash_returns_none_when_missing(self, manager):
        """find_run_by_hash returns None when no matching run exists."""
        exp_id = manager.get_or_create_experiment("hash-search-exp")
        result = manager.find_run_by_hash(exp_id, "deadbeef")
        assert result is None

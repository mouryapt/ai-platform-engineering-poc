"""
Tests for pipeline_monitor.py — ML pipeline health monitoring and SLO tracking.
Pure Python tests — no AWS mocking needed.
"""

import os
import sys
import pytest

# Make src importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline_monitor import PipelineMonitor


@pytest.fixture
def monitor():
    """Provide a fresh PipelineMonitor for each test."""
    return PipelineMonitor(pipeline_name="test-fraud-pipeline", slo_target_pct=99.0)


@pytest.fixture
def monitor_with_runs(monitor):
    """Provide a monitor pre-loaded with a mix of successful and failed runs."""
    for i in range(97):
        monitor.record_run(f"run-success-{i}", "success", 120.0 + i * 0.5)
    for i in range(3):
        monitor.record_run(f"run-fail-{i}", "failure", 60.0)
    return monitor


# ------------------------------------------------------------------ #
#  Initialisation tests                                                #
# ------------------------------------------------------------------ #

class TestInitialisation:

    def test_invalid_slo_below_zero_raises(self):
        """SLO target <= 0 raises ValueError."""
        with pytest.raises(ValueError):
            PipelineMonitor("test", slo_target_pct=-1.0)

    def test_invalid_slo_above_100_raises(self):
        """SLO target > 100 raises ValueError."""
        with pytest.raises(ValueError):
            PipelineMonitor("test", slo_target_pct=101.0)

    def test_valid_slo_initialises(self):
        """A valid SLO target initialises without error."""
        m = PipelineMonitor("test", slo_target_pct=95.0)
        assert m.slo_target_pct == 95.0


# ------------------------------------------------------------------ #
#  Run recording tests                                                 #
# ------------------------------------------------------------------ #

class TestRunRecording:

    def test_record_success_run(self, monitor):
        """Recording a successful run is stored in history."""
        monitor.record_run("run-001", "success", 90.5)
        history = monitor.get_run_history()
        assert len(history) == 1
        assert history[0]["status"] == "success"

    def test_record_failure_run(self, monitor):
        """Recording a failed run is stored in history."""
        monitor.record_run("run-002", "failure", 30.0)
        history = monitor.get_run_history()
        assert history[0]["status"] == "failure"

    def test_invalid_status_raises(self, monitor):
        """Recording a run with an invalid status raises ValueError."""
        with pytest.raises(ValueError, match="Invalid status"):
            monitor.record_run("run-bad", "unknown_status", 10.0)

    def test_get_run_history_limit(self, monitor):
        """get_run_history respects the limit parameter."""
        for i in range(10):
            monitor.record_run(f"run-{i}", "success", float(i))
        history = monitor.get_run_history(limit=5)
        assert len(history) == 5

    def test_get_run_history_most_recent_first(self, monitor):
        """get_run_history returns most recent runs first."""
        monitor.record_run("run-old", "success", 100.0)
        monitor.record_run("run-new", "success", 200.0)
        history = monitor.get_run_history()
        assert history[0]["run_id"] == "run-new"


# ------------------------------------------------------------------ #
#  SLO calculation tests                                               #
# ------------------------------------------------------------------ #

class TestSLOCalculation:

    def test_empty_history_returns_100_pct(self, monitor):
        """Empty run history returns 100% success rate and SLO met."""
        slo = monitor.calculate_slo()
        assert slo["success_rate_pct"] == 100.0
        assert slo["slo_met"] is True

    def test_all_success_meets_slo(self, monitor):
        """100% successful runs always meets the SLO."""
        for i in range(10):
            monitor.record_run(f"ok-{i}", "success", 60.0)
        slo = monitor.calculate_slo()
        assert slo["success_rate_pct"] == 100.0
        assert slo["slo_met"] is True

    def test_partial_failure_may_breach_slo(self):
        """With 80% success rate, SLO of 99% is breached."""
        m = PipelineMonitor("test", slo_target_pct=99.0)
        for i in range(8):
            m.record_run(f"s-{i}", "success", 60.0)
        for i in range(2):
            m.record_run(f"f-{i}", "failure", 10.0)
        slo = m.calculate_slo()
        assert slo["slo_met"] is False
        assert slo["success_rate_pct"] == 80.0

    def test_error_budget_depleted_on_breach(self):
        """Error budget remaining is 0 when success rate is well below SLO."""
        m = PipelineMonitor("test", slo_target_pct=99.0)
        for i in range(5):
            m.record_run(f"s-{i}", "success", 60.0)
        for i in range(5):
            m.record_run(f"f-{i}", "failure", 10.0)
        slo = m.calculate_slo()
        assert slo["error_budget_remaining_pct"] == 0.0

    def test_slo_window_considers_only_recent_runs(self):
        """SLO calculation with window parameter only considers recent N runs."""
        m = PipelineMonitor("test", slo_target_pct=99.0)
        # 10 failures first, then 10 successes
        for i in range(10):
            m.record_run(f"f-{i}", "failure", 10.0)
        for i in range(10):
            m.record_run(f"s-{i}", "success", 60.0)
        # Last 10 are all successes, so SLO should be met over window=10
        slo = m.calculate_slo(window=10)
        assert slo["slo_met"] is True


# ------------------------------------------------------------------ #
#  Latency statistics tests                                            #
# ------------------------------------------------------------------ #

class TestLatencyStats:

    def test_empty_returns_zeros(self, monitor):
        """Empty run history returns zero latency stats."""
        stats = monitor.calculate_latency_stats()
        assert stats["mean_seconds"] == 0.0
        assert stats["p95_seconds"] == 0.0

    def test_mean_latency_correct(self, monitor):
        """Mean latency is calculated correctly."""
        monitor.record_run("r1", "success", 100.0)
        monitor.record_run("r2", "success", 200.0)
        stats = monitor.calculate_latency_stats()
        assert stats["mean_seconds"] == 150.0

    def test_p95_exceeds_median(self, monitor):
        """P95 latency is greater than or equal to median latency."""
        for i in range(20):
            monitor.record_run(f"r-{i}", "success", float(i * 10))
        stats = monitor.calculate_latency_stats()
        assert stats["p95_seconds"] >= stats["median_seconds"]

    def test_failed_runs_excluded_from_latency(self, monitor):
        """Failed runs are excluded from latency calculations."""
        monitor.record_run("success-1", "success", 100.0)
        monitor.record_run("fail-1", "failure", 5.0)  # should not affect mean
        stats = monitor.calculate_latency_stats()
        assert stats["mean_seconds"] == 100.0


# ------------------------------------------------------------------ #
#  Alert rules tests                                                   #
# ------------------------------------------------------------------ #

class TestAlertRules:

    def test_add_alert_rule(self, monitor):
        """Adding an alert rule stores it without error."""
        monitor.add_alert_rule("low-success-rate", "success_rate_pct", 99.0, "less_than")
        alerts = monitor.evaluate_alerts()
        assert any(a["rule_name"] == "low-success-rate" for a in alerts)

    def test_invalid_comparison_raises(self, monitor):
        """Adding an alert rule with invalid comparison raises ValueError."""
        with pytest.raises(ValueError, match="Invalid comparison"):
            monitor.add_alert_rule("bad-rule", "success_rate_pct", 99.0, "not_equal")

    def test_alert_fires_on_breach(self):
        """Alert fires when success rate drops below threshold."""
        m = PipelineMonitor("test", slo_target_pct=99.0)
        for i in range(5):
            m.record_run(f"f-{i}", "failure", 10.0)
        m.add_alert_rule("slo-alert", "success_rate_pct", 99.0, "less_than")
        alerts = m.evaluate_alerts()
        firing = [a for a in alerts if a["firing"]]
        assert len(firing) == 1
        assert firing[0]["rule_name"] == "slo-alert"

    def test_alert_does_not_fire_when_healthy(self, monitor_with_runs):
        """Alert does not fire when success rate is at or above threshold."""
        # 97/100 = 97%, so alert for < 90% should NOT fire
        monitor_with_runs.add_alert_rule("critical-alert", "success_rate_pct", 90.0, "less_than")
        alerts = monitor_with_runs.evaluate_alerts()
        firing = [a for a in alerts if a["firing"] and a["rule_name"] == "critical-alert"]
        assert len(firing) == 0

    def test_remove_alert_rule(self, monitor):
        """Removing a registered alert rule returns True."""
        monitor.add_alert_rule("temp-rule", "success_rate_pct", 95.0, "less_than")
        result = monitor.remove_alert_rule("temp-rule")
        assert result is True

    def test_remove_nonexistent_rule_returns_false(self, monitor):
        """Removing a non-existent alert rule returns False."""
        result = monitor.remove_alert_rule("ghost-rule")
        assert result is False


# ------------------------------------------------------------------ #
#  Health report tests                                                 #
# ------------------------------------------------------------------ #

class TestHealthReport:

    def test_health_report_has_required_fields(self, monitor):
        """Generated health report contains all required fields."""
        report = monitor.generate_health_report()
        assert "pipeline_name" in report
        assert "overall_healthy" in report
        assert "slo" in report
        assert "latency" in report
        assert "alerts" in report
        assert "recommendations" in report

    def test_healthy_pipeline_report(self, monitor):
        """All-success pipeline with no alert rules reports overall_healthy=True."""
        for i in range(10):
            monitor.record_run(f"s-{i}", "success", 90.0)
        report = monitor.generate_health_report()
        assert report["overall_healthy"] is True

    def test_breached_slo_generates_recommendation(self):
        """SLO breach generates a recommendation in the health report."""
        m = PipelineMonitor("test", slo_target_pct=99.0)
        for i in range(10):
            m.record_run(f"f-{i}", "failure", 10.0)
        report = m.generate_health_report()
        assert len(report["recommendations"]) > 0
        assert any("SLO" in r for r in report["recommendations"])

"""
pipeline_monitor.py — ML pipeline health monitoring and SLO tracking.

Provides platform-level observability for:
- Training job success/failure rate tracking
- Pipeline SLO calculation (success rate, latency percentiles)
- Health check endpoint polling for ML services
- Alert rule evaluation for pipeline degradation
- Pipeline run history summarisation
"""

import time
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone, timedelta
from statistics import mean, median

logger = logging.getLogger(__name__)


class PipelineMonitor:
    """
    Monitors ML pipeline health, tracks SLOs, and evaluates alert conditions.
    Designed to feed into Prometheus/Grafana dashboards via metric emission.
    """

    def __init__(self, pipeline_name: str, slo_target_pct: float = 99.0):
        """
        Initialise the pipeline monitor.

        Args:
            pipeline_name: Logical name of the pipeline being monitored
            slo_target_pct: SLO target success rate percentage (e.g. 99.0 = 99%)
        """
        if not 0 < slo_target_pct <= 100:
            raise ValueError(f"slo_target_pct must be between 0 and 100, got {slo_target_pct}")
        self.pipeline_name = pipeline_name
        self.slo_target_pct = slo_target_pct
        self._run_history: List[Dict[str, Any]] = []
        self._alert_rules: Dict[str, Dict[str, Any]] = {}
        logger.info(f"PipelineMonitor initialised: pipeline={pipeline_name}, SLO={slo_target_pct}%")

    # ------------------------------------------------------------------ #
    #  Run recording                                                       #
    # ------------------------------------------------------------------ #

    def record_run(
        self,
        run_id: str,
        status: str,
        duration_seconds: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Record a pipeline run outcome.

        Args:
            run_id: Unique identifier for this run
            status: 'success', 'failure', or 'skipped'
            duration_seconds: How long the run took
            metadata: Optional extra context (model name, instance type, etc.)
        """
        valid_statuses = {"success", "failure", "skipped"}
        if status not in valid_statuses:
            raise ValueError(f"Invalid status '{status}'. Must be one of {valid_statuses}")

        entry = {
            "run_id": run_id,
            "status": status,
            "duration_seconds": duration_seconds,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        }
        self._run_history.append(entry)
        logger.debug(f"Recorded run {run_id}: status={status}, duration={duration_seconds:.1f}s")

    def get_run_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Retrieve run history, most recent first.

        Args:
            limit: Maximum number of records to return (None = all)

        Returns:
            List of run history dicts
        """
        history = list(reversed(self._run_history))
        if limit is not None:
            return history[:limit]
        return history

    # ------------------------------------------------------------------ #
    #  SLO calculation                                                     #
    # ------------------------------------------------------------------ #

    def calculate_slo(self, window: Optional[int] = None) -> Dict[str, Any]:
        """
        Calculate the pipeline SLO metrics over a rolling window.

        Args:
            window: Number of most recent runs to consider (None = all)

        Returns:
            Dict with success_rate_pct, slo_target_pct, slo_met, total_runs,
            successful_runs, failed_runs, error_budget_remaining_pct
        """
        runs = self._run_history if window is None else self._run_history[-window:]
        total = len(runs)
        if total == 0:
            return {
                "pipeline_name": self.pipeline_name,
                "total_runs": 0,
                "successful_runs": 0,
                "failed_runs": 0,
                "success_rate_pct": 100.0,
                "slo_target_pct": self.slo_target_pct,
                "slo_met": True,
                "error_budget_remaining_pct": 100.0,
            }

        successful = sum(1 for r in runs if r["status"] == "success")
        failed = sum(1 for r in runs if r["status"] == "failure")
        success_rate = (successful / total) * 100.0

        # Error budget: allowed failure rate = (100 - SLO target)%
        allowed_failure_rate = 100.0 - self.slo_target_pct
        actual_failure_rate = 100.0 - success_rate
        if allowed_failure_rate > 0:
            error_budget_consumed_pct = (actual_failure_rate / allowed_failure_rate) * 100.0
            error_budget_remaining = max(0.0, 100.0 - error_budget_consumed_pct)
        else:
            error_budget_remaining = 0.0 if failed > 0 else 100.0

        return {
            "pipeline_name": self.pipeline_name,
            "total_runs": total,
            "successful_runs": successful,
            "failed_runs": failed,
            "success_rate_pct": round(success_rate, 2),
            "slo_target_pct": self.slo_target_pct,
            "slo_met": success_rate >= self.slo_target_pct,
            "error_budget_remaining_pct": round(error_budget_remaining, 2),
        }

    def calculate_latency_stats(self, window: Optional[int] = None) -> Dict[str, float]:
        """
        Calculate latency statistics for successful pipeline runs.

        Args:
            window: Number of most recent runs to consider (None = all)

        Returns:
            Dict with mean_seconds, median_seconds, p95_seconds, p99_seconds, max_seconds
        """
        runs = self._run_history if window is None else self._run_history[-window:]
        durations = [r["duration_seconds"] for r in runs if r["status"] == "success"]

        if not durations:
            return {
                "mean_seconds": 0.0,
                "median_seconds": 0.0,
                "p95_seconds": 0.0,
                "p99_seconds": 0.0,
                "max_seconds": 0.0,
            }

        sorted_d = sorted(durations)
        n = len(sorted_d)

        def percentile(data: List[float], pct: float) -> float:
            k = (len(data) - 1) * pct / 100
            lo = int(k)
            hi = min(lo + 1, len(data) - 1)
            return data[lo] + (k - lo) * (data[hi] - data[lo])

        return {
            "mean_seconds": round(mean(durations), 2),
            "median_seconds": round(median(durations), 2),
            "p95_seconds": round(percentile(sorted_d, 95), 2),
            "p99_seconds": round(percentile(sorted_d, 99), 2),
            "max_seconds": round(max(durations), 2),
        }

    # ------------------------------------------------------------------ #
    #  Alert rules                                                         #
    # ------------------------------------------------------------------ #

    def add_alert_rule(
        self,
        rule_name: str,
        metric: str,
        threshold: float,
        comparison: str,
        window: int = 10,
    ) -> None:
        """
        Register an alert rule for pipeline health monitoring.

        Args:
            rule_name: Unique name for the alert rule
            metric: Metric to evaluate — 'success_rate_pct', 'error_budget_remaining_pct',
                    'mean_seconds', 'p95_seconds'
            threshold: Threshold value to compare against
            comparison: Comparison operator — 'less_than', 'greater_than', 'equals'
            window: Number of recent runs to evaluate over
        """
        valid_comparisons = {"less_than", "greater_than", "equals"}
        if comparison not in valid_comparisons:
            raise ValueError(f"Invalid comparison '{comparison}'. Must be one of {valid_comparisons}")

        self._alert_rules[rule_name] = {
            "metric": metric,
            "threshold": threshold,
            "comparison": comparison,
            "window": window,
        }
        logger.info(f"Registered alert rule '{rule_name}': {metric} {comparison} {threshold} (window={window})")

    def evaluate_alerts(self) -> List[Dict[str, Any]]:
        """
        Evaluate all registered alert rules against current pipeline metrics.

        Returns:
            List of firing alert dicts with rule_name, metric, current_value, threshold, firing
        """
        if not self._alert_rules:
            return []

        slo = self.calculate_slo()
        latency = self.calculate_latency_stats()
        all_metrics = {**slo, **latency}

        results = []
        for rule_name, rule in self._alert_rules.items():
            metric = rule["metric"]
            threshold = rule["threshold"]
            comparison = rule["comparison"]
            current = all_metrics.get(metric)

            if current is None:
                continue

            if comparison == "less_than":
                firing = current < threshold
            elif comparison == "greater_than":
                firing = current > threshold
            else:  # equals
                firing = current == threshold

            results.append({
                "rule_name": rule_name,
                "metric": metric,
                "current_value": current,
                "threshold": threshold,
                "comparison": comparison,
                "firing": firing,
            })

        return results

    def remove_alert_rule(self, rule_name: str) -> bool:
        """
        Remove a registered alert rule.

        Args:
            rule_name: Name of the rule to remove

        Returns:
            True if removed, False if not found
        """
        if rule_name in self._alert_rules:
            del self._alert_rules[rule_name]
            logger.info(f"Removed alert rule '{rule_name}'")
            return True
        return False

    # ------------------------------------------------------------------ #
    #  Summary reporting                                                   #
    # ------------------------------------------------------------------ #

    def generate_health_report(self) -> Dict[str, Any]:
        """
        Generate a full pipeline health report including SLO, latency, and alerts.

        Returns:
            Comprehensive health report dict
        """
        slo = self.calculate_slo()
        latency = self.calculate_latency_stats()
        alerts = self.evaluate_alerts()
        firing_alerts = [a for a in alerts if a["firing"]]

        overall_healthy = slo["slo_met"] and len(firing_alerts) == 0

        return {
            "pipeline_name": self.pipeline_name,
            "report_time": datetime.now(timezone.utc).isoformat(),
            "overall_healthy": overall_healthy,
            "slo": slo,
            "latency": latency,
            "alerts": alerts,
            "firing_alerts": len(firing_alerts),
            "recommendations": self._build_recommendations(slo, latency, firing_alerts),
        }

    def _build_recommendations(
        self,
        slo: Dict[str, Any],
        latency: Dict[str, float],
        firing_alerts: List[Dict[str, Any]],
    ) -> List[str]:
        """Build actionable recommendations based on current health metrics."""
        recs = []
        if not slo["slo_met"]:
            recs.append(
                f"SLO BREACH: success rate {slo['success_rate_pct']}% is below target "
                f"{self.slo_target_pct}%. Investigate recent failures."
            )
        if slo.get("error_budget_remaining_pct", 100) < 20:
            recs.append(
                f"Error budget critical: only {slo['error_budget_remaining_pct']}% remaining. "
                "Freeze non-critical changes and focus on reliability."
            )
        if latency.get("p95_seconds", 0) > 3600:
            recs.append(
                f"P95 latency {latency['p95_seconds']}s exceeds 1 hour. "
                "Consider switching to larger instance types or Spot with larger volumes."
            )
        for alert in firing_alerts:
            recs.append(f"Alert '{alert['rule_name']}' firing: {alert['metric']}={alert['current_value']}")
        return recs

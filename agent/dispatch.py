"""Which alerts start an agent investigation.

Alerts below ``AGENT_MIN_ALERT_SEVERITY`` are not investigated, and the same
zone + classification is investigated at most once per
``AGENT_INCIDENT_COOLDOWN_S`` (alert time), so a persistent attack does not
trigger a new agent run - and new LLM costs - for every reading (an
investigation that took no action is re-checked after
``AGENT_UNCONFIRMED_RECHECK_S`` if alerts continue). An incident
whose sensor isolations are still in place is *contained* and is not
re-investigated until the sensors are restored.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta
from typing import Any

from agent.actions import ALERT_SENSORS
from agent.data import SEVERITY_RANK
from agent.isolation import SensorIsolationRegistry
from config import AgentSettings
from database.models import AgentDecisionRecord


def incident_key(alert: dict[str, Any]) -> tuple[str | None, str]:
    return alert.get("zone_id"), str((alert.get("details") or {}).get("classification", alert.get("alert_type")))


class IncidentDispatcher:
    def __init__(self, settings: AgentSettings, isolation: SensorIsolationRegistry | None = None) -> None:
        self.settings, self.isolation = settings, isolation
        self._last: dict[tuple[str | None, str], datetime] = {}
        self._contained: dict[tuple[str | None, str], list[tuple[str, str]]] = {}
        self._acted: dict[tuple[str | None, str], bool] = {}
        self._lock = threading.Lock()

    def remember(self, alert: dict[str, Any], decision: AgentDecisionRecord) -> None:
        """Note which isolations an investigation executed (they contain the incident)."""
        isolated = [(a["zone_id"], a["parameters"]["sensor"]) for a in decision.actions
                    if a["action_type"] == "isolate_sensor" and a["status"] == "executed"]
        with self._lock:
            # An action waiting for the operator counts as acted: no re-investigation while the operator decides.
            self._acted[incident_key(alert)] = any(a["status"] in ("executed", "approved", "awaiting_approval")
                                                   for a in decision.actions)
            if isolated:
                self._contained[incident_key(alert)] = isolated

    def is_stale(self, alert: dict[str, Any], now: datetime | None) -> str | None:
        """Why an alert is too old to investigate (simulated time ``now`` = newest reading), or None."""
        if now is None:
            return None
        age = (now - datetime.fromisoformat(str(alert["detected_at"]))).total_seconds()
        if age > self.settings.max_alert_age_s:
            return f"stale: raised {age / 3600:.0f} simulated h before the newest reading"
        return None

    def should_investigate(self, alert: dict[str, Any]) -> tuple[bool, str]:
        severity = str(alert.get("severity", "low"))
        if SEVERITY_RANK.get(severity, 0) < SEVERITY_RANK[self.settings.min_alert_severity]:
            return False, f"severity {severity} below {self.settings.min_alert_severity}"
        key = incident_key(alert)
        when = datetime.fromisoformat(str(alert["detected_at"]))
        with self._lock:
            contained = self._contained.get(key)
            if contained and self.isolation and all(self.isolation.is_isolated(z, s) for z, s in contained):
                return False, "contained: sensor already isolated"
            # Also contained when every sensor this alert type implicates is already quarantined (e.g. by an
            # earlier investigation, restored from the database): re-investigating cannot add anything.
            sensors = ALERT_SENSORS.get(key[1])
            if sensors and key[0] and self.isolation and all(self.isolation.is_isolated(key[0], s) for s in sensors):
                return False, f"contained: {', '.join(sensors)} sensor(s) of {key[0]} already quarantined"
            last = self._last.get(key)
            cooldown = (self.settings.incident_cooldown_s if self._acted.get(key, True)
                        else min(self.settings.incident_cooldown_s, self.settings.unconfirmed_recheck_s))
            if last is not None and timedelta(0) <= when - last < timedelta(seconds=cooldown):
                return False, f"same incident investigated at {last.isoformat()}"
            self._last[key] = when
        return True, "investigate"

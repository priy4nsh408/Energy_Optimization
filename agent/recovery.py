"""Deterministic recovery: trust an isolated sensor again once its data look right.

After the agent isolates a sensor, the zone runs on its baseline schedule (the
optimizer pauses it). A sensor is restored when, for ``quiet_s`` of simulated
time (``AGENT_RECOVERY_QUIET_S``, default 30 min), readings kept arriving and no
alert that concerns *that* sensor was raised (an alert about the power meter
does not keep a temperature sensor quarantined; data drift never counts; alert
types that can concern any sensor, such as gradual manipulation, block all).
Then this policy proposes ``restore_sensor``. The proposal goes through the same safety validator and
gateway as every other action, so the restore is recorded like any action
and the optimizer resumes the zone. No LLM is involved.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from agent.actions import ProposedAction, alert_implicates
from agent.data import BuildingDataSource
from agent.executor import ActionGateway
from agent.isolation import SensorIsolationRegistry
from agent.safety import SafetyValidator

MIN_READING_SHARE = 0.5          # at least half the expected readings must have arrived in the quiet period


class RecoveryPolicy:
    def __init__(self, data: BuildingDataSource, isolation: SensorIsolationRegistry, validator: SafetyValidator,
                 gateway: ActionGateway, *, quiet_s: float = 1800.0) -> None:
        self.data, self.isolation, self.validator, self.gateway = data, isolation, validator, gateway
        self.quiet = timedelta(seconds=quiet_s)
        self.actions: list[ProposedAction] = []
        self._rejected_at: dict[tuple[str, str], datetime] = {}   # do not retry a rejected restore every tick

    def data_ok(self, zone_id: str, sensor: str, now: datetime) -> bool:
        """Readings kept arriving and nothing flagged this sensor during the quiet period."""
        alerts = self.data.alerts(zone_id, hours=24)
        if any(alert_implicates(a, sensor) and datetime.fromisoformat(str(a["detected_at"])) > now - self.quiet
               for a in alerts):
            return False
        events = self.data.recent_events(zone_id, self.quiet.total_seconds() / 60)
        interval = float(events[-1].get("interval_seconds") or 300) if events else 300.0
        return len(events) >= max(3, MIN_READING_SHARE * self.quiet.total_seconds() / interval)

    def check(self, now: datetime) -> list[ProposedAction]:
        """Restore every isolated sensor whose data have looked right for the quiet period."""
        done = []
        for item in self.isolation.isolated():
            if now - item.since < self.quiet or not self.data_ok(item.zone_id, item.sensor, now):
                continue
            key = (item.zone_id, item.sensor)
            if key in self._rejected_at and now - self._rejected_at[key] < timedelta(minutes=15):
                continue
            action = ProposedAction(
                zone_id=item.zone_id, action_type="restore_sensor", parameters={"sensor": item.sensor},
                reason=f"readings kept arriving and no alert concerned the {item.sensor} sensor of {item.zone_id} "
                       f"in the last {self.quiet.total_seconds() / 60:.0f} simulated min",
                created_at=now, decision_id=f"recovery|{item.zone_id}|{item.sensor}|{item.since.isoformat()}")
            verdict = self.validator.validate(action, latest_event=self.data.latest_event(item.zone_id), now=now,
                                              zone_alerts=self.data.alerts(item.zone_id, hours=24))
            action.safety_reason = verdict.text
            if verdict.approved:
                self.validator.record_approved(action, now)
                action.status, action.result = self.gateway.execute(action, now)
            else:
                action.status = "rejected"
                self._rejected_at[key] = now
            self.actions.append(action)
            done.append(action)
        return done

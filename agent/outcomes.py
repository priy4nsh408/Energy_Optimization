"""Measure what an executed agent action changed: the zone before vs after.

When the Executor agent carries out actions, :class:`OutcomeTracker` records
key performance indicators (KPIs) of the zone over the window *before* the
action. After ``outcome_settle_s`` plus ``outcome_window_s`` of simulated time
it measures the same KPIs over the window *after* the action (skipping the
settling period), compares them, and the Executor agent writes the
performance report.

KPIs (all from stored readings, alerts and optimizer commands; nothing is predicted):

* ``suspicious_readings_used_per_hour`` - flagged readings whose sensor was *not*
  quarantined, i.e. suspicious data the analytics and control still used; lower
  is better. This is what a quarantine is meant to achieve;
* ``suspicious_control_commands`` - optimizer commands issued while the zone had
  security alerts and its sensors were trusted; lower is better;
* ``mean_power_kw`` - average zone power; lower is better, but only judged when
  occupancy and outdoor temperature are comparable in both windows;
* ``comfort_gap_c`` - mean |temperature - target| while occupied, from the
  measured readings (not reported once the temperature sensor is quarantined);
* context, not judged: ``alerts_per_hour`` (attack activity: a quarantine does not
  stop an attacker, it stops the system trusting the sensor), ``mean_occupancy``,
  ``mean_outdoor_c``.

This is a before/after comparison in one zone, not a controlled experiment:
an attack ending or people leaving also changes the numbers. Reports say so.
"""

from __future__ import annotations

import json
import logging
import statistics
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Protocol

logger = logging.getLogger(__name__)

KPI_DIRECTIONS = {"suspicious_readings_used_per_hour": "lower", "suspicious_control_commands": "lower",
                  "mean_power_kw": "lower", "comfort_gap_c": "lower", "alerts_per_hour": None,
                  "mean_occupancy": None, "mean_outdoor_c": None, "readings": None}
KPI_LABELS = {"suspicious_readings_used_per_hour": "suspicious readings still used per hour",
              "suspicious_control_commands": "control commands based on suspicious readings",
              "mean_power_kw": "average power (kW)", "comfort_gap_c": "comfort gap (°C from target, occupied)",
              "alerts_per_hour": "detector alerts per hour (attack activity)", "mean_occupancy": "average people",
              "mean_outdoor_c": "outdoor temperature (°C)", "readings": "readings"}
NOT_ATTACKS = ("data_drift",)
# Sensors an alert type implicates (agent.llm.PLAYBOOK); an alert on a quarantined sensor is no longer "used".
ALERT_SENSORS = {"temperature_spoofing": ("temperature",), "occupancy_manipulation": ("occupancy",),
                 "replay": ("temperature", "occupancy"), "abnormal_power": ("power_meter",)}
COMPARABLE_OCCUPANCY = 0.25          # power is judged only if mean occupancy differs by less than this share
COMPARABLE_OUTDOOR_C = 2.0           # ... and outdoor temperature by less than this


def _time(value: Any) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))


def _classification(alert: dict[str, Any]) -> str:
    return str((alert.get("details") or {}).get("classification") or alert.get("alert_type") or "")


def _used(alert: dict[str, Any], quarantined: set[str]) -> bool:
    """Was the data behind this alert still trusted? (any quarantine covers alerts without a known sensor)"""
    sensors = ALERT_SENSORS.get(_classification(alert))
    return not (quarantined & set(sensors)) if sensors else not quarantined


def zone_kpis(data, zone_id: str, start: datetime, end: datetime, temperature_trusted: bool = True,
              quarantined: set[str] | None = None) -> dict[str, Any]:
    """KPIs of one zone for readings with ``start < time <= end`` (simulated time); ``quarantined``:
    the zone's sensors that were not trusted during the window."""
    quarantined = quarantined or set()
    latest = data.latest_event(zone_id)
    if latest is None:
        return {"readings": 0}
    minutes = (_time(latest["timestamp"]) - start).total_seconds() / 60 + 5
    events = [e for e in data.recent_events(zone_id, max(minutes, 5)) if start < _time(e["timestamp"]) <= end]
    hours = max((end - start).total_seconds() / 3600, 1e-6)
    now = data.now() or end
    alerts = [a for a in data.alerts(zone_id, hours=(now - start).total_seconds() / 3600 + 0.1)
              if start < _time(a["detected_at"]) <= end and _classification(a) not in NOT_ATTACKS]
    used = [a for a in alerts if _used(a, quarantined)]
    result: dict[str, Any] = {"readings": len(events), "window_start": start.isoformat(),
                              "window_end": end.isoformat(), "quarantined_sensors": sorted(quarantined),
                              "alerts_per_hour": round(len(alerts) / hours, 2),
                              "suspicious_readings_used_per_hour": round(len(used) / hours, 2)}
    commands = getattr(data, "optimizer_commands", None)
    if commands is not None:
        issued = commands(zone_id, start, end)
        result["suspicious_control_commands"] = len(issued) if used else 0
    if events:
        result["mean_power_kw"] = round(statistics.fmean(float(e["total_power_kw"]) for e in events), 3)
        result["mean_occupancy"] = round(statistics.fmean(float(e["occupancy_count"]) for e in events), 1)
        outdoor = [float(e["outdoor_temperature_c"]) for e in events if e.get("outdoor_temperature_c") is not None]
        result["mean_outdoor_c"] = round(statistics.fmean(outdoor), 1) if outdoor else None
        occupied = [abs(float(e["temperature_c"]) - float(e["hvac_setpoint_c"])) for e in events
                    if e.get("occupancy_count") and e.get("temperature_c") is not None]
        result["comfort_gap_c"] = (round(statistics.fmean(occupied), 2) if occupied and temperature_trusted
                                   else None)
    return result


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Per-KPI change and whether it is an improvement (``better`` is None when it cannot be judged)."""
    kpis = {}
    for name, direction in KPI_DIRECTIONS.items():
        b, a = before.get(name), after.get(name)
        if b is None or a is None or name == "readings":
            continue
        change = round(a - b, 3)
        entry = {"label": KPI_LABELS[name], "before": b, "after": a, "change": change,
                 "change_pct": round(100 * change / abs(b), 1) if b else None, "better": None}
        if direction == "lower" and abs(change) > 1e-9:
            entry["better"] = change < 0
        if name == "mean_power_kw" and not _comparable(before, after):
            entry["better"], entry["note"] = None, "not judged: occupancy or weather changed between the windows"
        kpis[name] = entry
    judged = [k for k in kpis.values() if k["better"] is not None]
    improved, worse = sum(k["better"] for k in judged), sum(not k["better"] for k in judged)
    verdict = ("improved" if improved and not worse else "worse" if worse and not improved else
               "mixed" if improved and worse else "no_change")
    return {"kpis": kpis, "improved": improved, "worse": worse, "verdict": verdict}


def _comparable(before: dict[str, Any], after: dict[str, Any]) -> bool:
    occ_b, occ_a = before.get("mean_occupancy"), after.get("mean_occupancy")
    out_b, out_a = before.get("mean_outdoor_c"), after.get("mean_outdoor_c")
    if occ_b is None or occ_a is None:
        return False
    occupancy_ok = abs(occ_a - occ_b) <= max(1.0, COMPARABLE_OCCUPANCY * max(occ_a, occ_b))
    outdoor_ok = out_b is None or out_a is None or abs(out_a - out_b) <= COMPARABLE_OUTDOOR_C
    return occupancy_ok and outdoor_ok


@dataclass
class OutcomeRecord:
    decision_id: str
    zone_id: str
    executed_at: datetime                 # simulated time of execution
    due_at: datetime                      # when the after-window is complete
    actions: list[dict[str, Any]]
    expected: str                         # the Planner's predicted effect
    before: dict[str, Any]
    status: str = "pending"               # pending | evaluated
    after: dict[str, Any] = field(default_factory=dict)
    improvement: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    summarized_by: str = ""
    evaluated_at: datetime | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"decision_id": self.decision_id, "zone_id": self.zone_id,
                "executed_at": self.executed_at.isoformat(), "due_at": self.due_at.isoformat(),
                "actions": self.actions, "expected": self.expected, "before": self.before, "status": self.status,
                "after": self.after, "improvement": self.improvement, "summary": self.summary,
                "summarized_by": self.summarized_by,
                "evaluated_at": self.evaluated_at.isoformat() if self.evaluated_at else None}


class OutcomeStore(Protocol):
    def save(self, record: OutcomeRecord) -> None: ...
    def due(self, now: datetime) -> list[OutcomeRecord]: ...


class MemoryOutcomeStore:
    def __init__(self) -> None:
        self.records: dict[str, OutcomeRecord] = {}
        self._lock = threading.Lock()

    def save(self, record: OutcomeRecord) -> None:
        with self._lock:
            self.records[record.decision_id] = record

    def due(self, now: datetime) -> list[OutcomeRecord]:
        with self._lock:
            return [r for r in self.records.values() if r.status == "pending" and r.due_at <= now]


class PostgresOutcomeStore:
    """``agent_outcomes`` table (schema version 6)."""

    COLUMNS = ("decision_id", "zone_id", "executed_at", "due_at", "actions", "expected", "before", "status",
               "after", "improvement", "summary", "summarized_by", "evaluated_at")

    def __init__(self, database) -> None:
        self.db = database

    def save(self, record: OutcomeRecord) -> None:
        values = record.as_dict()
        for key in ("actions", "before", "after", "improvement"):
            values[key] = json.dumps(values[key], default=str)
        placeholders = ", ".join(f"%({c})s" for c in self.COLUMNS)
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in self.COLUMNS if c != "decision_id")
        with self.db.transaction() as conn:
            conn.execute(f"INSERT INTO agent_outcomes ({', '.join(self.COLUMNS)}) VALUES ({placeholders}) "
                         f"ON CONFLICT (decision_id) DO UPDATE SET {updates}", values)

    def due(self, now: datetime) -> list[OutcomeRecord]:
        with self.db.transaction() as conn:
            cursor = conn.execute(f"SELECT {', '.join(self.COLUMNS)} FROM agent_outcomes "
                                  "WHERE status = 'pending' AND due_at <= %s ORDER BY due_at LIMIT 20", (now,))
            rows = [dict(zip(self.COLUMNS, row)) for row in cursor]
        return [OutcomeRecord(**{**row, "decision_id": str(row["decision_id"])}) for row in rows]


class OutcomeTracker:
    """Before-window KPIs at execution; after-window KPIs, comparison and report once due."""

    def __init__(self, data, store: OutcomeStore, isolation, *, settle_s: float = 900.0, window_s: float = 3600.0,
                 reporter=None) -> None:
        self.data, self.store, self.isolation = data, store, isolation
        self.settle = timedelta(seconds=settle_s)
        self.window = timedelta(seconds=window_s)
        self.reporter = reporter                     # the Executor agent (writes the performance report)

    def prepare(self, decision_id: str, zone_id: str, executed_at: datetime, actions: list[dict[str, Any]],
                expected: str) -> OutcomeRecord:
        """Measure the before-window now; :meth:`save` it once the decision itself is stored."""
        before = zone_kpis(self.data, zone_id, executed_at - self.window, executed_at)
        return OutcomeRecord(decision_id=decision_id, zone_id=zone_id, executed_at=executed_at,
                             due_at=executed_at + self.settle + self.window, actions=actions,
                             expected=expected, before=before)

    def save(self, record: OutcomeRecord) -> None:
        try:
            self.store.save(record)
        except Exception:  # noqa: BLE001 - a lost measurement must not stop incident handling
            logger.exception("Could not store the outcome measurement", extra={"decision_id": record.decision_id})

    def check(self, now: datetime | None = None) -> list[OutcomeRecord]:
        """Evaluate every outcome whose after-window is complete; returns the evaluated records."""
        now = now or self.data.now()
        if now is None:
            return []
        done = []
        for record in self.store.due(now):
            start = record.executed_at + self.settle
            trusted = not self.isolation.is_isolated(record.zone_id, "temperature")
            quarantined = {a["parameters"].get("sensor") for a in record.actions
                           if a.get("action_type") == "isolate_sensor"} - {None}
            record.after = zone_kpis(self.data, record.zone_id, start, start + self.window, trusted, quarantined)
            if not trusted:
                record.before = {**record.before, "comfort_gap_c": None}
            record.improvement = compare(record.before, record.after)
            if self.reporter is not None:
                record.summary, record.summarized_by = self.reporter.performance_report(record)
            record.status, record.evaluated_at = "evaluated", now
            self.store.save(record)
            logger.info("Agent action outcome measured", extra={
                "decision_id": record.decision_id, "zone_id": record.zone_id,
                "verdict": record.improvement["verdict"]})
            done.append(record)
        return done

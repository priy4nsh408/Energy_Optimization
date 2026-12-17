"""Service: investigate security alerts with three cooperating AI agents.

Consumes ``security_alerts`` (own consumer group, newest first). For each alert
that passes the dispatcher (severity, cooldown, containment) the agent team
(:mod:`agent.team`) handles it on its own: the **Detector** agent investigates
and describes the problem, the **Planner** agent proposes the fix and its
expected effect, the deterministic safety validator approves or rejects each
action, and the **Executor** agent carries out the approved ones and later
measures the zone's performance before vs after (:mod:`agent.outcomes`). The
agents run on a local model served by Ollama (``AGENT_OLLAMA_MODEL``, default
``mistral:7b``) with rule-based fallbacks; ``AGENT_LLM_PROVIDER=anthropic``
keeps the earlier single Claude agent (:mod:`agent.graph`).

* Approved control commands are published to ``optimization_commands``
  (source ``agent``, status ``approved``). They are executed only in the
  simulator: run ``python -m workers.sensor_publisher --apply-commands``,
  which applies them and reports ``executed``/``failed`` on ``agent_actions``.
* Sensor isolation is a software quarantine held by this service.
* Decisions are stored in ``agent_decisions`` and the JSON Lines audit log;
  action outcomes in ``optimization_actions`` and on ``agent_actions``.
* The quarantine (isolated sensors) is restored from PostgreSQL at start-up.
  A background thread runs :class:`agent.recovery.RecoveryPolicy` every
  ``AGENT_RECOVERY_INTERVAL_S``: sensors are restored once their zone has been
  quiet for an hour; restores are recorded like every other action, so the
  optimizer resumes the zone. Investigations and recovery share one lock, so
  they never act on the same state concurrently.
* Detectors for the investigation tools follow ``CONTROL_MODE`` /
  ``SECURITY_DETECTORS`` (the same set as ``workers.security_service``).
* The same background thread measures due outcomes of executed actions and has
  the Executor agent write the performance report.
* ``AGENT_APPROVAL_MODE=manual``: actions that pass the safety validator wait
  for an operator (:class:`agent.approval.ApprovalGate`), with a plain-language
  explanation (template, or a small language model with ``SLM_PROVIDER``).
  Operator answers arrive on ``operator_decisions`` (second consumer group);
  approved actions are re-validated before they run, unanswered ones expire.

The LLM provider is chosen with ``AGENT_LLM_PROVIDER`` (see config.AgentSettings).

    python -m workers.agent_service
"""

from __future__ import annotations

import argparse
import sys
import threading
from collections import Counter, OrderedDict
from datetime import datetime, timezone

from psycopg.types.json import Jsonb

from confluent_kafka import KafkaException

from agent.approval import ApprovalGate
from agent.data import PostgresDataSource
from agent.dispatch import IncidentDispatcher
from agent.executor import KafkaCommandGateway
from agent.explainer import ActionExplainer
from agent.graph import IncidentAgent
from agent.isolation import SensorIsolationRegistry
from agent.llm import create_llm
from agent.outcomes import OutcomeTracker, PostgresOutcomeStore
from agent.recorder import CompositeRecorder, JsonlRecorder, KafkaActionRecorder, PostgresRecorder
from agent.recovery import RecoveryPolicy
from agent.safety import SafetyValidator
from agent.slm import OllamaSLM, create_slm
from agent.team import IncidentTeam
from agent.tools import AgentToolbox
from config import ConfigurationError, SLMSettings, get_config
from database.db import Database, DatabaseUnavailableError
from optimization.hvac_optimizer import building_models
from optimization.optimizer import ZoneOptimizer
from processors.data_validator import ValidationError, validate_alert_message, validate_operator_decision
from security.train import SecurityModelNotFoundError, load_configured_models
from streaming.consumer import ConsumedMessage, JsonConsumer, KafkaConsumerFatalError
from streaming.kafka_config import KafkaUnavailableError, create_admin_client, wait_for_broker
from streaming.producer import JsonProducer
from streaming.topics import AGENT_ACTIONS, OPERATOR_DECISIONS, OPTIMIZATION_COMMANDS, SECURITY_ALERTS, ensure_topics
from utils.logging_config import configure_logging
from utils.shutdown import install_shutdown_handlers

SERVICE = "agent_service"


class IncidentQueue:
    """Alerts waiting for the agents: at most one per (zone, alert type), served in turn.

    A local model needs about a minute per incident while the simulation raises alerts every few
    seconds. A plain first-in-first-out queue made a new attack in one zone wait behind dozens of
    older alerts from another. Here a newer alert replaces the waiting one of the same zone and type
    (its place in the line is kept), so every zone gets its turn and the agents see the latest state.
    Alerts are acknowledged on Kafka when queued: waiting alerts are lost if the service stops.
    """

    def __init__(self) -> None:
        self._pending: OrderedDict[tuple, dict] = OrderedDict()
        self._cond = threading.Condition()
        self.replaced = 0

    @staticmethod
    def key(alert: dict) -> tuple:
        return alert.get("zone_id"), str((alert.get("details") or {}).get("classification") or alert.get("alert_type"))

    def put(self, alert: dict) -> None:
        with self._cond:
            key = self.key(alert)
            self.replaced += key in self._pending
            self._pending[key] = alert
            self._cond.notify()

    def get(self, timeout: float) -> dict | None:
        with self._cond:
            if not self._pending and not self._cond.wait_for(lambda: bool(self._pending), timeout):
                return None
            return self._pending.popitem(last=False)[1]

    def __len__(self) -> int:
        with self._cond:
            return len(self._pending)

    def snapshot(self) -> list[dict]:
        """The waiting alerts, oldest place in line first (for the workload view)."""
        with self._cond:
            return [{"zone_id": zone, "classification": kind, "detected_at": alert.get("detected_at")}
                    for (zone, kind), alert in self._pending.items()]


class AgentHandler:
    def __init__(self, agent: IncidentAgent, dispatcher: IncidentDispatcher, logger,
                 lock: threading.Lock | None = None, queue: IncidentQueue | None = None) -> None:
        self.agent, self.dispatcher, self.logger = agent, dispatcher, logger
        self.lock = lock or threading.Lock()
        self.queue = queue
        self.stats: Counter[str] = Counter()
        self.current: dict | None = None            # the incident in progress (for the workload view)

    def __call__(self, message: ConsumedMessage) -> None:
        alert = message.value
        try:
            validate_alert_message(alert)
        except ValidationError as exc:
            self.stats["invalid"] += 1
            self.logger.debug("Invalid alert skipped", extra={"errors": exc.errors})
            return
        if self.queue is not None:
            self.queue.put(alert)                   # investigated by run_queue() in its own thread
        else:
            self.handle(alert)

    def run_queue(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            alert = self.queue.get(timeout=1.0)
            if alert is None:
                continue
            try:
                self.handle(alert)
            except Exception:  # noqa: BLE001 - one failing incident must not stop the agents
                self.logger.exception("Incident handling failed", extra={"alert_id": alert.get("alert_id")})

    def handle(self, alert: dict) -> None:
        stale = self.dispatcher.is_stale(alert, self.agent.data.now())
        if stale:
            self.stats["stale"] += 1
            self.logger.debug("Alert not investigated", extra={"alert_id": alert["alert_id"], "reason": stale})
            return
        investigate, why = self.dispatcher.should_investigate(alert)
        if not investigate:
            self.stats["skipped"] += 1
            self.logger.debug("Alert not investigated", extra={"alert_id": alert["alert_id"], "reason": why})
            return
        self.current = {"zone_id": alert.get("zone_id"), "classification": IncidentQueue.key(alert)[1],
                        "detected_at": alert.get("detected_at"),
                        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        try:
            with self.lock:
                decision = self.agent.run(alert)
                self.dispatcher.remember(alert, decision)
        finally:
            self.current = None
        self.stats["investigated"] += 1
        self.logger.info("Incident handled", extra={
            "waiting": len(self.queue) if self.queue is not None else 0,
            "alert_id": alert["alert_id"], "zone_id": alert.get("zone_id"), "provider": decision.llm_provider,
            "likely_cause": decision.likely_cause, "confidence": decision.confidence,
            "outcome": decision.outcome, "errors": decision.errors})


class StatusWriter:
    """Writes the agent service's load to ``service_status`` every ``interval_s`` (wall clock)."""

    SERVICE = "agent_service"

    def __init__(self, database, handler: AgentHandler, logger, interval_s: float = 5.0) -> None:
        self.db, self.handler, self.logger, self.interval_s = database, handler, logger, interval_s
        self.started_at = datetime.now(timezone.utc)

    def status(self) -> dict:
        queue = self.handler.queue
        return {"started_at": self.started_at.isoformat(timespec="seconds"),
                "current": self.handler.current, "waiting": queue.snapshot() if queue else [],
                "superseded": queue.replaced if queue else 0, "counts": dict(self.handler.stats)}

    def write(self) -> None:
        with self.db.transaction() as conn:
            conn.execute("INSERT INTO service_status (service, updated_at, status) VALUES (%s, now(), %s) "
                         "ON CONFLICT (service) DO UPDATE SET updated_at = now(), status = EXCLUDED.status",
                         (self.SERVICE, Jsonb(self.status())))

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.wait(self.interval_s):
            try:
                self.write()
            except Exception:  # noqa: BLE001 - a missed status update must not stop the service
                self.logger.debug("Could not store the agent service status", exc_info=True)


class OperatorDecisionHandler:
    """Apply operator approvals/declines from the dashboard (``operator_decisions``)."""

    def __init__(self, gate: ApprovalGate, lock: threading.Lock, logger) -> None:
        self.gate, self.lock, self.logger = gate, lock, logger
        self.stats: Counter[str] = Counter()

    def __call__(self, message: ConsumedMessage) -> None:
        try:
            decision = validate_operator_decision(message.value)
        except ValidationError as exc:
            self.stats["invalid"] += 1
            self.logger.warning("Invalid operator decision skipped", extra={"errors": exc.errors})
            return
        with self.lock:
            action = self.gate.decide(str(decision["action_id"]), decision["decision"], decision["operator"],
                                      decision["note"])
        self.stats[decision["decision"] if action else "not_waiting"] += 1
        if action is None:
            self.logger.info("Operator decision for an action that is not waiting (already decided or expired)",
                             extra={"action_id": str(decision["action_id"])})


class RecoveryLoop:
    """Periodically restore isolated sensors whose zone is quiet (simulated time from PostgreSQL).

    Also expires actions that waited too long for an operator (``gate``, manual approval only).
    """

    def __init__(self, recovery: RecoveryPolicy, data: PostgresDataSource, recorder, lock: threading.Lock,
                 logger, interval_s: float, gate: ApprovalGate | None = None,
                 outcomes: OutcomeTracker | None = None) -> None:
        self.recovery, self.data, self.recorder, self.lock = recovery, data, recorder, lock
        self.logger, self.interval_s, self.gate, self.outcomes = logger, interval_s, gate, outcomes
        self.restored = 0
        self.measured = 0

    def run_once(self) -> int:
        if self.gate is not None:
            with self.lock:
                for action in self.gate.expire():
                    self.logger.info("Action expired without an operator decision",
                                     extra={"action_id": action.action_id, "zone_id": action.zone_id})
        now = self.data.now()
        if now is None:
            return 0
        with self.lock:
            actions = self.recovery.check(now)
        for action in actions:
            self.recorder.record_actions([action])
            self.logger.info("Recovery action", extra={"zone_id": action.zone_id, "status": action.status,
                                                       "sensor": action.parameters.get("sensor")})
        self.restored += sum(a.status == "executed" for a in actions)
        if self.outcomes is not None:
            # Outside the lock: the Executor agent's report can take a while with a local model.
            self.measured += len(self.outcomes.check(now))
        return len(actions)

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.wait(self.interval_s):
            try:
                self.run_once()
            except Exception:  # noqa: BLE001 - keep the loop alive (e.g. database briefly down)
                self.logger.exception("Recovery check failed")


def main(argv: list[str] | None = None, stop_event: threading.Event | None = None) -> int:
    parser = argparse.ArgumentParser(prog=f"python -m workers.{SERVICE}",
                                     description="Investigate security alerts with the incident agent.")
    parser.add_argument("--max-messages", type=int)
    parser.add_argument("--idle-timeout", type=float)
    parser.add_argument("--broker-wait", type=float, default=60.0)
    parser.add_argument("--from-beginning", action="store_true",
                        help="a new consumer group starts at the oldest alerts (default: newest)")
    args = parser.parse_args(argv)
    try:
        config = get_config()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    logger = configure_logging(config.LOGGING, SERVICE)
    if stop_event is None:
        stop_event = threading.Event()
        install_shutdown_handlers(stop_event)
    try:
        security_models = load_configured_models(config)
    except SecurityModelNotFoundError as exc:
        logger.warning("No trained detectors: anomaly/drift tools unavailable", extra={"error": str(exc)})
        security_models = None
    database = Database(config.DATABASE, name=SERVICE)
    try:
        database.open()
        database.require_schema()
        wait_for_broker(config.KAFKA, timeout_s=args.broker_wait)
        ensure_topics(create_admin_client(config.KAFKA), config.KAFKA)
    except (DatabaseUnavailableError, RuntimeError, KafkaUnavailableError, KafkaException) as exc:
        logger.error("Dependencies not available", extra={"error": str(exc)})
        database.close()
        return 1

    settings = config.AGENT
    producer = JsonProducer(config.KAFKA, name=SERVICE)
    isolation = SensorIsolationRegistry()
    restored = isolation.load_from_database(database)
    models = building_models()
    validator = SafetyValidator(settings, config.OPTIMIZATION, models, isolation,
                                restore_quiet_s=config.SYSTEM.recovery_quiet_s)
    data = PostgresDataSource(database)
    toolbox = AgentToolbox(data, isolation, validator, ZoneOptimizer(config.OPTIMIZATION, models), security_models)
    recorder = CompositeRecorder(JsonlRecorder(settings.audit_log), PostgresRecorder(database),
                                 KafkaActionRecorder(producer, AGENT_ACTIONS))
    action_recorder = CompositeRecorder(PostgresRecorder(database), KafkaActionRecorder(producer, AGENT_ACTIONS))
    gateway = KafkaCommandGateway(producer, isolation, OPTIMIZATION_COMMANDS)
    gate = None
    if settings.approval_mode == "manual":
        gate = ApprovalGate(gateway, validator, data, action_recorder,
                            ActionExplainer(data, create_slm(config.SLM)), timeout_s=settings.approval_timeout_s)
        waiting = gate.load_from_database(database)
        logger.info("Operator approval required for agent actions", extra={
            "timeout_s": settings.approval_timeout_s, "waiting_restored": waiting,
            "explanations": f"SLM {config.SLM.model}" if config.SLM.enabled else "template"})
    outcomes = None
    if settings.uses_team:
        model = None
        if settings.resolved_provider == "ollama":
            model = OllamaSLM(SLMSettings(provider="ollama", base_url=settings.ollama_url,
                                          model=settings.ollama_model, timeout_s=settings.ollama_timeout_s))
            ok, detail = model.available()
            (logger.info if ok else logger.warning)("Agent team model", extra={
                "detail": detail, "fallback": None if ok else "rule-based roles until Ollama answers"})
        outcomes = OutcomeTracker(data, PostgresOutcomeStore(database), isolation,
                                  settle_s=settings.outcome_settle_s, window_s=settings.outcome_window_s)
        agent = IncidentTeam(llm=model, toolbox=toolbox, data=data, isolation=isolation, validator=validator,
                             gateway=gate or gateway, recorder=recorder, outcomes=outcomes)
    else:
        agent = IncidentAgent(llm=create_llm(settings), toolbox=toolbox, data=data, isolation=isolation,
                              validator=validator, gateway=gate or gateway, recorder=recorder,
                              max_iterations=settings.max_iterations)
    lock = threading.Lock()
    handler = AgentHandler(agent, IncidentDispatcher(settings, isolation), logger, lock, IncidentQueue())
    incident_thread = threading.Thread(target=handler.run_queue, args=(stop_event,), name="incidents", daemon=True)
    incident_thread.start()
    status_thread = threading.Thread(target=StatusWriter(database, handler, logger).run, args=(stop_event,),
                                     name="status", daemon=True)
    status_thread.start()
    recovery = RecoveryLoop(RecoveryPolicy(data, isolation, validator,
                                           KafkaCommandGateway(producer, isolation, OPTIMIZATION_COMMANDS),
                                           quiet_s=config.SYSTEM.recovery_quiet_s),
                            data, action_recorder, lock, logger, config.SYSTEM.recovery_interval_s, gate, outcomes)
    recovery_thread = threading.Thread(target=recovery.run, args=(stop_event,), name="recovery", daemon=True)
    recovery_thread.start()
    decisions_consumer = decisions_thread = None
    if gate is not None:
        decisions_consumer = JsonConsumer(config.KAFKA, f"{SERVICE}_operator", [OPERATOR_DECISIONS],
                                          auto_offset_reset="earliest")
        decisions_thread = threading.Thread(
            target=decisions_consumer.run, args=(OperatorDecisionHandler(gate, lock, logger),),
            kwargs={"stop_event": stop_event}, name="operator-decisions", daemon=True)
        decisions_thread.start()
    consumer = JsonConsumer(config.KAFKA, SERVICE, [SECURITY_ALERTS],
                            auto_offset_reset="earliest" if args.from_beginning else "latest")
    logger.info("Agent service started", extra={
        "provider": agent.provider if settings.uses_team else agent.llm.provider,
        "model": agent.model if settings.uses_team else agent.llm.model,
        "architecture": "Detector + Planner + Executor agents" if settings.uses_team else "single agent",
        "min_severity": settings.min_alert_severity,
        "approval": settings.approval_mode,
        "detectors": security_models.metadata.get("version") if security_models else None,
        "detector_set": config.SYSTEM.detector_set, "isolated_sensors_restored": restored})
    try:
        consumer.run(handler, stop_event=stop_event, max_messages=args.max_messages,
                     idle_timeout_s=args.idle_timeout)
    except KafkaConsumerFatalError:
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupted")
    finally:
        stop_event.set()
        recovery_thread.join(timeout=10)
        incident_thread.join(timeout=30)
        if decisions_thread is not None:
            decisions_thread.join(timeout=10)
            decisions_consumer.close()
        consumer.close()
        producer.close()
        database.close()
        logger.info("Agent service stopped", extra={**handler.stats, "restored": recovery.restored,
                                                    "superseded_alerts": handler.queue.replaced,
                                                    "outcomes_measured": recovery.measured})
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Tests for the three-agent team (Detector, Planner, Executor), outcome measurement,
the Ollama JSON client and the dashboard chat agent."""

from __future__ import annotations

import json
import threading
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent.executor import SimulatorGateway
from agent.outcomes import MemoryOutcomeStore, OutcomeTracker, PostgresOutcomeStore, compare
from agent.recorder import CompositeRecorder, JsonlRecorder, PostgresRecorder
from agent.slm import OllamaSLM, SLMError
from agent.team import DETECTOR_SCHEMA, PLANNER_SCHEMA, IncidentTeam
from config import AgentSettings, SLMSettings
from services.chat import ChatAssistant
from tests.test_agent import Building

CONFIRMING = {"zone_id": "Z1", "history_hours": 30.0, "readings_evaluated": 24, "flagged": 9,
              "flagged_by_type": {"temperature_spoofing": 9}, "rules_triggered": {"hvac_contradiction": 9}}
QUIET = {**CONFIRMING, "flagged": 0, "flagged_by_type": {}, "rules_triggered": {}}
NO_DRIFT = {"zone_id": "Z1", "security_drift": {"windows_evaluated": 10, "windows_with_drift": 0},
            "data_drift": {"windows_evaluated": 10, "windows_with_drift": 0}}


def stub_detectors(b: Building, anomaly: dict, drift: dict = NO_DRIFT) -> None:
    b.toolbox._handlers["run_anomaly_detection"] = lambda args, ctx: dict(anomaly)
    b.toolbox._handlers["run_drift_analysis"] = lambda args, ctx: dict(drift)


def make_team(b: Building, tmp_path, llm=None, outcomes=None) -> IncidentTeam:
    return IncidentTeam(llm=llm, toolbox=b.toolbox, data=b.data, isolation=b.isolation, validator=b.validator,
                        gateway=SimulatorGateway(b.simulator, b.isolation),
                        recorder=JsonlRecorder(tmp_path / "audit.jsonl"), outcomes=outcomes)


class FakeModel:
    """Stands in for OllamaSLM: answers per schema (detector / planner / report)."""

    model = "mistral:7b"
    name = "mistral:7b (Ollama)"

    def __init__(self, detector: dict | None = None, planner: dict | None = None, fail: bool = False) -> None:
        self.detector, self.planner, self.fail, self.prompts = detector, planner, fail, []

    def generate_json(self, system, prompt, schema, *, max_tokens=700):
        self.prompts.append((schema, prompt))
        if self.fail:
            raise SLMError("mistral:7b (Ollama): Ollama not reachable")
        if schema is DETECTOR_SCHEMA:
            return self.detector
        if schema is PLANNER_SCHEMA:
            return self.planner
        return {"summary": "Done as planned."}


DETECTED = {"issue_detected": True, "issue_type": "temperature_spoofing", "affected_sensors": ["temperature", "x"],
            "severity": "high", "confidence": "high", "description": "Z1 reports temperatures that cannot be real.",
            "evidence": ["9 of 24 readings flagged"]}
PLAN = {"plan_summary": "Quarantine the temperature sensor and return Z1 to its schedule.",
        "actions": [{"action_type": "isolate_sensor", "sensor": "temperature", "reason": "spoofed",
                     "expected_effect": "readings ignored"},
                    {"action_type": "clear_overrides", "reason": "untrusted control", "expected_effect": "schedule"},
                    {"action_type": "delete_building", "reason": "nonsense", "expected_effect": "?"}],
        "expected_effect_on_readings": "Z1 temperatures are no longer used.",
        "expected_effect_on_energy": "about the same"}


class TestTeam:
    def test_offline_roles_confirm_fix_and_record_the_conversation(self, tmp_path):
        b = Building()
        stub_detectors(b, CONFIRMING)
        b.simulator.apply_command("Z1", setpoint_c=24.0)
        tracker = OutcomeTracker(b.data, MemoryOutcomeStore(), b.isolation, settle_s=900, window_s=1800)
        decision = make_team(b, tmp_path, outcomes=tracker).run(b.alert())
        statuses = {a["action_type"]: a["status"] for a in decision.actions}
        assert statuses == {"isolate_sensor": "executed", "clear_overrides": "executed"}
        assert b.isolation.is_isolated("Z1", "temperature")
        assert b.simulator.building.zones["Z1"].overrides.setpoint_c is None
        flow = [(m["agent"], m["to"], m["kind"]) for m in decision.team_log]
        assert flow == [("monitor", "detector", "alert"), ("detector", "tools", "investigation"),
                        ("detector", "planner", "report"), ("planner", "safety", "plan"),
                        ("safety", "executor", "verdict"), ("executor", "building", "execution"),
                        ("executor", "building", "measure")]
        assert decision.llm_provider == "offline" and decision.likely_cause == "manipulated (spoofed) temperature readings"
        plan = decision.team_log[3]["data"]
        assert "clear_overrides" in plan["catalog"] and "estimated_hvac_power_change_kw" in plan["catalog"]["clear_overrides"]
        record = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[0])
        assert len(record["team_log"]) == 7

        # Not due yet; after the settling period and the window it is measured and reported.
        assert tracker.check() == []
        b.tick(0.75)
        [outcome] = tracker.check()
        assert outcome.status == "evaluated" and outcome.improvement["verdict"] in (
            "improved", "mixed", "worse", "no_change")
        assert outcome.before["readings"] > 0 and outcome.after["readings"] > 0
        assert outcome.after["comfort_gap_c"] is None              # temperature sensor quarantined
        assert "before/after comparison" in outcome.summary and outcome.summarized_by == "rule-based-team-v1 (offline)"

    def test_unconfirmed_alert_goes_straight_to_the_executor(self, tmp_path):
        b = Building()
        stub_detectors(b, QUIET)
        decision = make_team(b, tmp_path).run(b.alert())
        flow = [(m["agent"], m["to"]) for m in decision.team_log]
        assert ("detector", "executor") in flow and not any(a == "planner" for a, _ in flow)
        assert decision.actions == [] and decision.likely_cause.startswith("possible false alarm")
        assert decision.team_log[-1]["title"] == "Nothing to execute"

    def test_model_answers_drive_the_plan_and_unknown_actions_are_dropped(self, tmp_path):
        b = Building()
        stub_detectors(b, CONFIRMING)
        model = FakeModel(DETECTED, PLAN)
        decision = make_team(b, tmp_path, llm=model).run(b.alert())
        assert decision.llm_provider == "ollama" and decision.llm_model == "mistral:7b"
        assert {a["action_type"] for a in decision.actions} == {"isolate_sensor", "clear_overrides"}
        report = decision.team_log[2]
        assert report["provider"] == "ollama" and report["data"]["affected_sensors"] == ["temperature"]
        assert decision.diagnosis.startswith("Z1 reports temperatures") and "9 of 24" in decision.diagnosis
        assert decision.operational_impact == "Z1 temperatures are no longer used."
        # The Planner sees the Detector's report and effect estimates; facts are passed as data.
        planner_prompt = next(p for s, p in model.prompts if s is PLANNER_SCHEMA)
        assert "detector_report" in planner_prompt and "action_catalog_with_effect_estimates" in planner_prompt

    def test_guardrails_only_make_the_detector_more_careful(self, tmp_path):
        b = Building()
        stub_detectors(b, QUIET)
        decision = make_team(b, tmp_path, llm=FakeModel(DETECTED, PLAN)).run(b.alert())
        report = decision.team_log[2]
        assert report["guardrail"].startswith("re-running the detectors flagged no reading")
        assert decision.actions == [] and report["to"] == "executor"

        cold = Building()
        stub_detectors(cold, {**CONFIRMING, "history_hours": 3.0})
        decision = make_team(cold, tmp_path, llm=FakeModel(DETECTED, PLAN)).run(cold.alert())
        assert "cold start" in decision.team_log[2]["guardrail"] and decision.actions == []
        assert "cold start" in decision.recommendations[0]

    def test_model_failure_falls_back_to_the_rule_based_roles(self, tmp_path):
        b = Building()
        stub_detectors(b, CONFIRMING)
        decision = make_team(b, tmp_path, llm=FakeModel(fail=True)).run(b.alert())
        assert decision.llm_provider == "ollama -> offline (fallback)"
        assert any(e.startswith("Detector: ") for e in decision.errors)
        assert {a["action_type"] for a in decision.actions} == {"isolate_sensor", "clear_overrides"}
        assert all(m.get("fallback") for m in decision.team_log if m.get("provider") == "offline")


def test_team_decisions_and_outcomes_in_postgres(db, tmp_path):
    from services.dashboard_data import DashboardData

    b = Building()
    stub_detectors(b, CONFIRMING)
    store = PostgresOutcomeStore(db)
    tracker = OutcomeTracker(b.data, store, b.isolation, settle_s=0, window_s=1800)
    team = IncidentTeam(llm=FakeModel(DETECTED, PLAN), toolbox=b.toolbox, data=b.data, isolation=b.isolation,
                        validator=b.validator, gateway=SimulatorGateway(b.simulator, b.isolation),
                        recorder=CompositeRecorder(PostgresRecorder(db)), outcomes=tracker)
    decision = team.run(b.alert())
    view = DashboardData(db).team()
    [incident] = view["incidents"]
    assert incident["decision_id"] == str(decision.decision_id) and len(incident["team_log"]) == 7
    assert incident["outcome_report"]["status"] == "pending"
    assert view["stats"]["confirmed"] == 1 and view["stats"]["agents"]["detector"]["model_answers"] == 1
    b.tick(0.5)
    [outcome] = tracker.check()
    assert store.due(b.data.now()) == []
    report = DashboardData(db).team()["incidents"][0]["outcome_report"]
    assert report["status"] == "evaluated" and report["summary"] == "Done as planned."
    assert report["summarized_by"] == "mistral:7b (ollama)" and "kpis" in report["improvement"]


def test_compare_judges_lower_is_better():
    result = compare({"suspicious_readings_used_per_hour": 10, "alerts_per_hour": 10, "mean_power_kw": 5.0,
                      "mean_occupancy": 10, "mean_outdoor_c": 5.0},
                     {"suspicious_readings_used_per_hour": 0, "alerts_per_hour": 12, "mean_power_kw": 5.5,
                      "mean_occupancy": 11, "mean_outdoor_c": 5.5})
    assert result["kpis"]["suspicious_readings_used_per_hour"]["better"] is True
    assert result["kpis"]["alerts_per_hour"]["better"] is None          # attack activity: context only
    assert result["kpis"]["mean_power_kw"]["better"] is False and result["verdict"] == "mixed"
    # Power is not judged when occupancy changed a lot (e.g. people arrived).
    busy = compare({"mean_power_kw": 3.0, "mean_occupancy": 2}, {"mean_power_kw": 6.0, "mean_occupancy": 20})
    assert busy["kpis"]["mean_power_kw"]["better"] is None and "not judged" in busy["kpis"]["mean_power_kw"]["note"]
    assert busy["verdict"] == "no_change"


def test_quarantine_stops_suspicious_readings_being_used(tmp_path):
    from agent.outcomes import zone_kpis

    b = Building()
    alert = b.alert(classification="temperature_spoofing")
    end = b.data.now()
    start = end - timedelta(hours=1)
    assert zone_kpis(b.data, "Z1", start, end)["suspicious_readings_used_per_hour"] == 1.0
    covered = zone_kpis(b.data, "Z1", start, end, quarantined={"temperature"})
    assert covered["suspicious_readings_used_per_hour"] == 0.0 and covered["alerts_per_hour"] == 1.0
    assert alert["zone_id"] == "Z1"


def test_settings_default_to_ollama_mistral():
    settings = AgentSettings()
    assert settings.resolved_provider == "ollama" and settings.uses_team and settings.ollama_model == "mistral:7b"
    assert not AgentSettings(llm_provider="anthropic").uses_team
    assert SLMSettings().enabled and SLMSettings().model == "mistral:7b"


# --------------------------------------------------------------------------- Ollama JSON client
class JsonOllama(BaseHTTPRequestHandler):
    replies: list = []
    requests: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        JsonOllama.requests.append(body)
        content = JsonOllama.replies.pop(0) if JsonOllama.replies else "{}"
        data = json.dumps({"message": {"role": "assistant", "content": content}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def json_ollama():
    JsonOllama.replies, JsonOllama.requests = [], []
    server = HTTPServer(("127.0.0.1", 0), JsonOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


class TestOllamaJson:
    def test_schema_is_sent_and_invalid_json_is_retried(self, json_ollama):
        slm = OllamaSLM(SLMSettings(provider="ollama", base_url=json_ollama, model="mistral:7b", timeout_s=5))
        JsonOllama.replies = ["not json", '```json\n{"summary": "ok"}\n```']
        assert slm.generate_json("s", "p", {"type": "object", "required": ["summary"]}) == {"summary": "ok"}
        first, second = JsonOllama.requests
        assert first["format"]["required"] == ["summary"] and first["model"] == "mistral:7b"
        assert second["messages"][-1]["role"] == "user" and "JSON only" in second["messages"][-1]["content"]

    def test_gives_up_after_two_invalid_answers(self, json_ollama):
        slm = OllamaSLM(SLMSettings(provider="ollama", base_url=json_ollama, timeout_s=5))
        JsonOllama.replies = ["[]", '{"other": 1}']
        with pytest.raises(SLMError, match="no valid JSON"):
            slm.generate_json("s", "p", {"type": "object", "required": ["summary"]})

    def test_missing_model_says_how_to_fix_it(self):
        class Missing(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers["Content-Length"]))
                data = json.dumps({"error": "model 'mistral:7b' not found"}).encode()
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Missing)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            slm = OllamaSLM(SLMSettings(provider="ollama", base_url=f"http://127.0.0.1:{server.server_port}",
                                        model="mistral:7b", timeout_s=5))
            with pytest.raises(SLMError, match="ollama pull mistral:7b"):
                slm.generate("s", "p")
        finally:
            server.shutdown()

    def test_connection_failure_backs_off(self):
        slm = OllamaSLM(SLMSettings(provider="ollama", base_url="http://127.0.0.1:9", timeout_s=1))
        with pytest.raises(SLMError, match="not reachable at"):
            slm.generate("s", "p")
        with pytest.raises(SLMError, match="retrying in"):
            slm.generate("s", "p")                     # no new connection attempt during the back-off


# --------------------------------------------------------------------------- chat agent
class FakeData:
    def live_readings(self):
        return [{"zone_id": "Z1", "total_power_kw": 4.0}, {"zone_id": "Z5", "total_power_kw": 6.0}]

    def status(self):
        return {"counts": {"open_alerts": 2, "simulated_attacks": 1}}

    def alerts(self, limit=5):
        return [{"zone_id": "Z1", "alert_type": "attack", "classification": "replay", "severity": "high"}]


class ChatModel:
    name = "mistral:7b (Ollama)"

    def __init__(self, fail: bool = False) -> None:
        self.fail, self.calls, self.routes = fail, [], []

    def chat(self, messages, *, max_tokens=300, temperature=0.2, schema=None):
        if self.fail:
            raise SLMError("down")
        self.calls.append(messages)
        return "The building uses 10 kW; Z5 uses the most."

    def generate_json(self, system, prompt, schema, *, max_tokens=700):
        self.routes.append(prompt)
        return {"topics": ["power", "not-a-topic"]}


class TestChatAgent:
    def test_model_writes_the_answer_from_facts_and_history(self):
        model = ChatModel()
        chat = ChatAssistant(FakeData(), model)
        history = [{"role": "user", "text": "hi"}, {"role": "assistant", "text": "Hello!"},
                   {"role": "system", "text": "ignored"}]
        r = chat.answer("How much power is used and are there alerts?", history=history)
        assert r["source"] == "mistral:7b (Ollama)" and r["topics"] == ["security", "power"]
        messages = model.calls[0]
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert '"total_kw": 10.0' in messages[-1]["content"]

    def test_model_routes_questions_no_keyword_matches(self):
        model = ChatModel()
        r = ChatAssistant(FakeData(), model).answer("Which room is hungriest right now?")
        assert r["topics"] == ["power"] and r["routed_by"] == "mistral:7b (Ollama)" and model.routes

    def test_built_in_answer_when_the_model_fails(self):
        r = ChatAssistant(FakeData(), ChatModel(fail=True)).answer("How much power is the building using now?")
        assert r["source"] == "built-in answers" and r["answer"].startswith("The building uses 10.0 kW")


# --------------------------------------------------------------------------- alert queue and containment
def test_incident_queue_keeps_the_newest_alert_per_zone_and_serves_zones_in_turn():
    from workers.agent_service import IncidentQueue

    def alert(zone, n, kind="temperature_spoofing"):
        return {"alert_id": f"{zone}-{n}", "zone_id": zone, "details": {"classification": kind}}

    queue = IncidentQueue()
    for n in range(5):
        queue.put(alert("Z1", n))                    # a burst of Z1 alerts while the agents are busy
    queue.put(alert("Z4", 0))
    queue.put(alert("Z1", 5, "replay"))
    assert len(queue) == 3 and queue.replaced == 4
    order = [queue.get(timeout=0.1)["alert_id"] for _ in range(3)]
    assert order == ["Z1-4", "Z4-0", "Z1-5"]           # Z4 waits for one Z1 incident, not five
    assert queue.get(timeout=0.01) is None


def test_alerts_on_already_quarantined_sensors_are_contained():
    from agent.dispatch import IncidentDispatcher
    from agent.isolation import SensorIsolationRegistry

    isolation = SensorIsolationRegistry()
    dispatcher = IncidentDispatcher(AgentSettings(), isolation)
    b = Building()
    alert = b.alert("Z1", "temperature_spoofing")
    isolation.isolate("Z1", "temperature", since=b.data.now(), reason="earlier incident")
    investigate, why = dispatcher.should_investigate(alert)
    assert not investigate and "already quarantined" in why
    assert dispatcher.should_investigate(b.alert("Z4", "temperature_spoofing"))[0]     # other zones still handled
    assert dispatcher.should_investigate(b.alert("Z1", "abnormal_power"))[0]            # power meter is trusted


def test_stale_alerts_are_not_investigated():
    from agent.dispatch import IncidentDispatcher

    b = Building()
    dispatcher = IncidentDispatcher(AgentSettings(max_alert_age_s=86400))
    now = b.data.now()
    old = {**b.alert(), "detected_at": (now - timedelta(hours=30)).isoformat()}
    assert dispatcher.is_stale(old, now).startswith("stale: raised 30 simulated h")
    assert dispatcher.is_stale(b.alert(), now) is None


def test_detector_sees_the_rule_based_cross_check(tmp_path):
    b = Building()
    stub_detectors(b, CONFIRMING)
    model = FakeModel(DETECTED, PLAN)
    make_team(b, tmp_path, llm=model).run(b.alert())
    prompt = next(p for s, p in model.prompts if s is DETECTOR_SCHEMA)
    facts = json.loads(prompt.split("Facts (JSON):\n", 1)[1])
    assert facts["rule_based_check"]["confirmed"] is True
    assert facts["rule_based_check"]["evidence"].startswith("9 re-run readings of this type")


# --------------------------------------------------------------------------- workload
def test_agent_workload_from_the_conversation_and_the_service_status(db, tmp_path):
    from services.dashboard_data import DashboardData
    from workers.agent_service import AgentHandler, IncidentQueue, StatusWriter

    b = Building()
    stub_detectors(b, CONFIRMING)
    team = IncidentTeam(llm=FakeModel(DETECTED, PLAN), toolbox=b.toolbox, data=b.data, isolation=b.isolation,
                        validator=b.validator, gateway=SimulatorGateway(b.simulator, b.isolation),
                        recorder=CompositeRecorder(PostgresRecorder(db)))
    team.run(b.alert())
    team.run(b.alert("Z4"))
    queue = IncidentQueue()
    queue.put({"alert_id": "a", "zone_id": "Z3", "detected_at": "2026-01-12T10:00:00+00:00",
               "details": {"classification": "replay"}})
    handler = AgentHandler(team, None, None, queue=queue)
    StatusWriter(db, handler, None).write()

    w = DashboardData(db).agent_workload(60)
    assert w["incidents"] == 2 and w["incidents_per_hour"] == 2.0
    detector = w["agents"]["detector"]
    assert detector["messages"] == 4 and detector["model_answers"] == 2 and detector["per_hour"] == 4.0
    assert detector["mean_s"] is not None and 0 <= detector["busy_pct"] < 100
    assert w["mean_incident_s"] is not None and w["alerts_per_hour"] >= 0
    assert w["service"]["online"] and w["service"]["waiting"][0]["zone_id"] == "Z3"


class WorkloadData(FakeData):
    def agent_workload(self, minutes=60):
        return {"incidents": 3, "incidents_per_hour": 3.0, "alerts_per_hour": 40.0, "mean_incident_s": 90.0,
                "capacity_per_hour": 40.0, "utilisation_pct": 7.5,
                "agents": {"detector": {"messages": 6, "per_hour": 6.0, "mean_s": 40.0, "slowest_s": 61.0,
                                        "busy_pct": 3.3, "model_answers": 3, "fallbacks": 0}},
                "service": {"online": True, "current": {"zone_id": "Z4", "classification": "temperature_spoofing"},
                            "waiting": [{"zone_id": "Z1"}], "counts": {}}}


def test_chat_answers_workload_questions():
    r = ChatAssistant(WorkloadData(), None).answer("How busy are the agents? Is there a bottleneck?")
    assert r["topic"] == "workload"
    assert "Detector: 6 messages (6.0/h), 40.0 s per answer" in r["answer"]
    assert "1 alert(s) are waiting (Z1)" in r["answer"] and "working on Z4 temperature spoofing" in r["answer"]

"""Measure the three-agent team (Detector, Planner, Executor) on a labelled attack week.

    python -m experiments.agent_team_experiment                          # rule-based roles (reproducible)
    python -m experiments.agent_team_experiment --provider ollama --days 2   # Mistral 7B via Ollama (slow)

A simulated week with scheduled attacks (``experiments.cyberattack_experiment``
schedules; ground truth from the schedule, never shown to the agents) is
streamed through the trained security detectors. Every alert that passes the
dispatcher (severity, cooldown, containment) is handled by the agent team on
the simulated building, as in ``workers.agent_service``; quarantined sensors
are restored by the recovery policy and every executed action is measured
before vs after (``agent.outcomes``). The simulation waits for the agents, so
the decision metrics do not depend on how fast the model is; the timings give
each agent's work rate and the team's capacity.

Reported (Markdown + JSON in ``--out``):

* per agent: messages, model answers, rule-based fallbacks, guardrail
  overrides, average / 95th-percentile / slowest time;
* Detector decisions vs ground truth per incident (an incident is a real attack
  if its zone was under attack at the alert time, up to 2 h after the attack for
  slow drift), and attacks confirmed at least once;
* Planner actions, safety-validator verdicts, Executor executions, recoveries;
* measured outcomes (before vs after) and the team's time per incident and capacity.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent.data import InMemoryDataSource
from agent.dispatch import IncidentDispatcher
from agent.executor import SimulatorGateway
from agent.isolation import SensorIsolationRegistry
from agent.outcomes import MemoryOutcomeStore, OutcomeTracker
from agent.recovery import RecoveryPolicy
from agent.safety import SafetyValidator
from agent.slm import OllamaSLM
from agent.team import IncidentTeam
from agent.tools import AgentToolbox
from config import SimulatorSettings, SLMSettings, get_config
from experiments.cyberattack_experiment import WEEKS, week_scenarios
from optimization.hvac_optimizer import building_models
from optimization.optimizer import ZoneOptimizer
from security.train import load_configured_models
from simulator.attack_simulator import AttackInjector
from simulator.engine import BuildingSimulator
from utils.logging_config import configure_logging

AGENTS = ("detector", "planner", "safety", "executor")
DRIFT_GRACE = timedelta(hours=2)          # slow-drift alerts can follow the end of the attack
ONSET_GRACE = timedelta(minutes=5)
NOT_ATTACK_FINDINGS = ("data_drift", "false_alarm", "normal_operation")


class ListRecorder:
    def __init__(self) -> None:
        self.decisions = []

    def record(self, decision, actions) -> None:
        self.decisions.append(decision)

    def record_actions(self, actions) -> None:
        pass


def _ground_truth(alert: dict[str, Any], scenarios) -> Any:
    """The scheduled attack behind an alert, or None (time window per attack, any type)."""
    when = datetime.fromisoformat(str(alert["detected_at"]))
    for s in scenarios:
        if s.zone_id == alert.get("zone_id") and s.start - ONSET_GRACE <= when <= s.end + DRIFT_GRACE:
            return s
    return None


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def run(week: str, days: float, provider: str, warmup_hours: float) -> dict[str, Any]:
    config = get_config()
    settings = dataclasses.replace(config.AGENT, llm_provider=provider)
    start, seed = WEEKS[week]
    scenarios = [s for s in week_scenarios(start, week) if s.end <= start + timedelta(days=days)]
    simulator = BuildingSimulator(SimulatorSettings(interval_seconds=1, speed_factor=300, random_seed=seed,
                                                    start_time=start - timedelta(hours=warmup_hours)))
    injector = AttackInjector(scenarios)
    models = load_configured_models(config)
    from security.monitor import SecurityMonitor

    monitor = SecurityMonitor(models)
    data = InMemoryDataSource(max_events_per_zone=int((warmup_hours + 24 * days) * 12) + 100)
    isolation = SensorIsolationRegistry()
    zone_models = building_models()
    validator = SafetyValidator(settings, config.OPTIMIZATION, zone_models, isolation,
                                restore_quiet_s=config.SYSTEM.recovery_quiet_s)
    gateway = SimulatorGateway(simulator, isolation)
    toolbox = AgentToolbox(data, isolation, validator, ZoneOptimizer(config.OPTIMIZATION, zone_models), models)
    recorder = ListRecorder()
    outcomes = OutcomeTracker(data, MemoryOutcomeStore(), isolation, settle_s=settings.outcome_settle_s,
                              window_s=settings.outcome_window_s)
    llm = None
    if provider == "ollama":
        llm = OllamaSLM(SLMSettings(provider="ollama", base_url=settings.ollama_url, model=settings.ollama_model,
                                    timeout_s=settings.ollama_timeout_s))
    team = IncidentTeam(llm=llm, toolbox=toolbox, data=data, isolation=isolation, validator=validator,
                        gateway=gateway, recorder=recorder, outcomes=outcomes)
    recovery = RecoveryPolicy(data, isolation, validator, gateway, quiet_s=config.SYSTEM.recovery_quiet_s)
    dispatcher = IncidentDispatcher(settings, isolation)

    incidents, alerts, skipped = [], 0, Counter()
    ticks = int((warmup_hours + 24 * days) * 3600 / simulator.settings.simulated_seconds_per_tick)
    for _ in range(ticks):
        for event in simulator.tick():
            event = injector.apply(event)
            data.add_event(event)
            for alert in monitor.process(event).alerts:
                data.add_alert(alert)
                alerts += 1
                if not alert.get("zone_id"):
                    skipped["building-wide"] += 1
                    continue
                stale = dispatcher.is_stale(alert, data.now())
                investigate, why = (False, stale) if stale else dispatcher.should_investigate(alert)
                if not investigate:
                    skipped[why.split(":")[0].split(" (")[0]] += 1
                    continue
                started = time.perf_counter()
                decision = team.run(alert)
                dispatcher.remember(alert, decision)
                truth = _ground_truth(alert, scenarios)
                incidents.append({"decision": decision, "alert": alert, "truth": truth,
                                  "wall_s": time.perf_counter() - started})
        now = data.now()
        recovery.check(now)
        outcomes.check(now)
    return summarise(week, days, provider, settings, scenarios, incidents, alerts, skipped, recovery, outcomes)


def summarise(week, days, provider, settings, scenarios, incidents, alerts, skipped, recovery, outcomes) -> dict:
    agents: dict[str, dict[str, Any]] = {a: {"messages": 0, "model_answers": 0, "fallbacks": 0, "guardrails": 0,
                                             "times": []} for a in AGENTS}
    confusion = Counter()
    confirmed_attacks, actions, verdicts, executed = set(), Counter(), Counter(), Counter()
    per_attack: dict[str, dict[str, Any]] = {}
    drift_findings = 0
    by_type: dict[str, Counter] = {}
    for item in incidents:
        d, truth = item["decision"], item["truth"]
        for m in d.team_log:
            a = agents.get(m.get("agent"))
            if a is None:
                continue
            a["messages"] += 1
            a["model_answers"] += m.get("provider") == "ollama"
            a["fallbacks"] += bool(m.get("fallback"))
            a["guardrails"] += bool(m.get("guardrail"))
            if m.get("duration_ms") is not None and m.get("provider") in ("ollama", "offline", "tools"):
                a["times"].append(m["duration_ms"] / 1000)
        report = next((m["data"] for m in d.team_log if m.get("agent") == "detector" and m.get("kind") == "report"),
                      {})
        # Only an attack type counts as "confirmed": data drift is a real finding but not an attack.
        confirmed = bool(report.get("issue_detected")) and report.get("issue_type") not in NOT_ATTACK_FINDINGS
        if report.get("issue_detected") and report.get("issue_type") == "data_drift":
            drift_findings += 1
        confusion[("attack" if truth else "no attack", "confirmed" if confirmed else "not confirmed")] += 1
        kind = str((item["alert"].get("details") or {}).get("classification") or item["alert"].get("alert_type"))
        cell = ("TP" if confirmed else "FN") if truth else ("FP" if confirmed else "TN")
        by_type.setdefault(kind, Counter())[cell] += 1
        if truth is not None:
            key = f"{truth.attack_type} {truth.zone_id} {truth.start:%a %H:%M}"
            entry = per_attack.setdefault(key, {"incidents": 0, "confirmed": 0, "executed": 0})
            entry["incidents"] += 1
            entry["confirmed"] += confirmed
            if confirmed:
                confirmed_attacks.add(key)
        for action in d.actions:
            actions[action["action_type"]] += 1
            verdicts["approved" if action["status"] in ("approved", "executed", "failed") else action["status"]] += 1
            executed[action["status"]] += 1
            if truth is not None and action["status"] == "executed":
                per_attack[f"{truth.attack_type} {truth.zone_id} {truth.start:%a %H:%M}"]["executed"] += 1
    for a in agents.values():
        t = a.pop("times")
        a["mean_s"] = round(statistics.fmean(t), 2) if t else None
        a["p95_s"] = round(_pct(t, 0.95), 2) if t else None
        a["max_s"] = round(max(t), 2) if t else None
        a["total_s"] = round(sum(t), 1)
    tp, fp = confusion[("attack", "confirmed")], confusion[("no attack", "confirmed")]
    fn, tn = confusion[("attack", "not confirmed")], confusion[("no attack", "not confirmed")]
    wall = [i["wall_s"] for i in incidents]
    evaluated = [r for r in outcomes.store.records.values() if r.status == "evaluated"]
    suspicious = [(r.before.get("suspicious_readings_used_per_hour"), r.after.get("suspicious_readings_used_per_hour"))
                  for r in evaluated if r.before.get("suspicious_readings_used_per_hour") is not None
                  and r.after.get("suspicious_readings_used_per_hour") is not None]
    mean_incident = statistics.fmean(wall) if wall else None
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "setup": {"week": week, "days": days, "provider": provider,
                  "model": settings.ollama_model if provider == "ollama" else "rule-based-team-v1",
                  "attacks_scheduled": len(scenarios), "alerts": alerts, "incidents": len(incidents),
                  "alerts_not_investigated": dict(skipped)},
        "agents": agents,
        "detector_vs_ground_truth": {
            "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "attacks_confirmed": len(confirmed_attacks), "attacks_with_incident": len(per_attack),
            "attacks_without_incident": [f"{s.attack_type} {s.zone_id} {s.start:%a %H:%M}" for s in scenarios
                                         if f"{s.attack_type} {s.zone_id} {s.start:%a %H:%M}" not in per_attack],
            "data_drift_findings": drift_findings, "per_attack": per_attack,
            "by_alert_type": {k: dict(v) for k, v in sorted(by_type.items())}},
        "actions": {"proposed_by_type": dict(actions), "safety_verdicts": dict(verdicts),
                    "final_status": dict(executed),
                    "recoveries_executed": sum(a.status == "executed" for a in recovery.actions)},
        "outcomes": {"evaluated": len(evaluated),
                     "verdicts": dict(Counter(r.improvement.get("verdict") for r in evaluated)),
                     "suspicious_readings_used_per_hour_before": round(statistics.fmean(b for b, _ in suspicious), 2)
                     if suspicious else None,
                     "suspicious_readings_used_per_hour_after": round(statistics.fmean(a for _, a in suspicious), 2)
                     if suspicious else None},
        "team": {"mean_incident_s": round(mean_incident, 2) if mean_incident else None,
                 "p95_incident_s": round(_pct(wall, 0.95), 2) if wall else None,
                 "capacity_per_hour": round(3600 / mean_incident, 1) if mean_incident else None},
    }


def render(r: dict[str, Any]) -> str:
    s, a, g, act, o, t = r["setup"], r["agents"], r["detector_vs_ground_truth"], r["actions"], r["outcomes"], r["team"]
    lines = [f"# Agent team metrics ({s['week']} week, {s['days']:g} days, {s['provider']})", "",
             f"Generated by `python -m experiments.agent_team_experiment --week {s['week']} --days {s['days']:g} "
             f"--provider {s['provider']}` at {r['generated_at']}. All values are computed from this run.", "",
             f"* Model: {s['model']}. Attacks scheduled: {s['attacks_scheduled']}. Alerts raised: {s['alerts']}; "
             f"investigated by the team: {s['incidents']}; not investigated: {s['alerts_not_investigated']}.", "",
             "## Per agent", "",
             "| Agent | Messages | Model answers | Fallbacks | Guardrail overrides | Mean (s) | p95 (s) | Max (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for name in AGENTS:
        x = a[name]
        lines.append(f"| {name} | {x['messages']} | {x['model_answers']} | {x['fallbacks']} | {x['guardrails']} | "
                     f"{x['mean_s'] if x['mean_s'] is not None else '-'} | {x['p95_s'] if x['p95_s'] is not None else '-'} | "
                     f"{x['max_s'] if x['max_s'] is not None else '-'} |")
    lines += ["", "## Detector decisions vs ground truth (per incident)", "",
              "| | Confirmed | Not confirmed |", "|---|---|---|",
              f"| Real attack | {g['true_positive']} | {g['false_negative']} |",
              f"| No attack | {g['false_positive']} | {g['true_negative']} |", "",
              f"Precision {g['precision']}, recall {g['recall']}. Attacks with at least one incident: "
              f"{g['attacks_with_incident']} of {s['attacks_scheduled']}; confirmed at least once: "
              f"{g['attacks_confirmed']}. No incident: {', '.join(g['attacks_without_incident']) or 'none'}. "
              f"Data-drift findings (real, not attacks; not counted above): {g['data_drift_findings']}.", "",
              "| Alert type | Confirmed attack (TP) | Missed attack (FN) | Confirmed, no attack (FP) | Rejected, no attack (TN) |",
              "|---|---|---|---|---|"] + [
              f"| {k} | {v.get('TP', 0)} | {v.get('FN', 0)} | {v.get('FP', 0)} | {v.get('TN', 0)} |"
              for k, v in g["by_alert_type"].items()] + ["",
              "## Actions and outcomes", "",
              f"* Proposed by the Planner: {act['proposed_by_type']}",
              f"* Safety validator: {act['safety_verdicts']}; final status: {act['final_status']}",
              f"* Sensors restored by the recovery policy: {act['recoveries_executed']}",
              f"* Outcomes measured: {o['evaluated']} ({o['verdicts']}); suspicious readings still used per hour: "
              f"{o['suspicious_readings_used_per_hour_before']} before -> {o['suspicious_readings_used_per_hour_after']} "
              "after", "",
              "## Team throughput", "",
              f"Mean time per incident {t['mean_incident_s']} s (p95 {t['p95_incident_s']} s): capacity about "
              f"{t['capacity_per_hour']} incidents per hour.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.agent_team_experiment",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--week", choices=sorted(WEEKS), default="test2")
    parser.add_argument("--days", type=float, default=6.0)
    parser.add_argument("--provider", choices=["offline", "ollama"], default="offline")
    parser.add_argument("--warmup-hours", type=float, default=26.0)
    parser.add_argument("--out", type=Path, default=Path("docs/results/agent_team"))
    args = parser.parse_args(argv)
    configure_logging(get_config().LOGGING, "agent_team_experiment", stream=sys.stderr)
    result = run(args.week, args.days, args.provider, args.warmup_hours)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"agent_team_{args.week}_{args.provider}"
    (args.out / f"{stem}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    report = render(result)
    (args.out / f"{stem}.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())

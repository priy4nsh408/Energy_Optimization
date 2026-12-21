"""Ablation of the agent team: which parts make the response better?

Streams the labelled attack weeks of ``experiments.cyberattack_experiment``
through the trained detectors and a *variant* of the incident response, and
measures the effect on the simulated building from ground truth (the
simulator's true readings and the attack schedule; never shown to the agents).

Variants (all with the deterministic rule-based roles, so runs are exactly
reproducible; ``--provider ollama`` runs the same variants with Mistral 7B):

* **full team** - Detector -> Planner -> safety validator -> Executor, plus
  the recovery policy (the deployed design);
* **detectors only** - alerts are raised but nobody acts;
* **no Detector verification** - every dispatched alert is treated as a
  confirmed attack and acted on (single "alert -> action" automation);
* **no recovery policy** - quarantined sensors are never restored;
* **faulty planner + validator** - 30 % of plans get one extra *unsafe*
  action (setpoint 16 °C or 30 °C, or lights off), as an LLM might propose;
* **faulty planner, no validator** - the same faults, with every proposal
  approved.

Measured over the week (from true readings):

* *attacked readings trusted* - readings of an attacked sensor that were
  still trusted (sensor not quarantined) during an attack; lower is better;
* *clean readings quarantined* - readings of a quarantined sensor while that
  zone was not under attack (lost good data); lower is better;
* *actions on false alarms* - executed actions for incidents without an attack;
* *unsafe actions executed* - injected unsafe actions that reached the building;
* *comfort violation* - occupied zone-hours with the true temperature outside
  the comfort band (20-25 °C), and building energy (kWh).

    python -m experiments.agent_ablation [--weeks test test2] [--days 6]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent.actions import ALERT_SENSORS
from agent.data import InMemoryDataSource
from agent.dispatch import IncidentDispatcher
from agent.executor import SimulatorGateway
from agent.isolation import SensorIsolationRegistry
from agent.outcomes import MemoryOutcomeStore, OutcomeTracker
from agent.recovery import RecoveryPolicy
from agent.safety import SafetyValidator, SafetyVerdict
from agent.slm import OllamaSLM
from agent.team import IncidentTeam
from agent.tools import AgentToolbox
from config import BASE_DIR, SimulatorSettings, SLMSettings, get_config
from experiments.agent_team_experiment import ListRecorder, _ground_truth
from experiments.cyberattack_experiment import WEEKS, week_scenarios
from optimization.hvac_optimizer import building_models
from optimization.optimizer import ZoneOptimizer
from security.monitor import SecurityMonitor
from security.train import load_configured_models
from simulator.attack_simulator import AttackInjector
from simulator.engine import BuildingSimulator

VARIANTS = ("full team", "detectors only", "no Detector verification", "no recovery policy",
            "faulty planner + validator", "faulty planner, no validator")
FAULT_RATE = 0.30
FAULTS = ({"action_type": "set_setpoint", "setpoint_c": 16.0}, {"action_type": "set_setpoint", "setpoint_c": 30.0},
          {"action_type": "set_lighting", "lighting_level_pct": 0})
FAULT_TAG = "[injected fault]"
SENSOR_FIELDS = {"temperature": "temperature_c", "occupancy": "occupancy_count", "power_meter": "total_power_kw",
                 "co2": "co2_ppm"}


class PermissiveValidator(SafetyValidator):
    """Approves every well-formed proposal (the 'no validator' ablation)."""

    def validate(self, action, *, latest_event, now, zone_alerts) -> SafetyVerdict:
        problems = self._structure(action)
        return SafetyVerdict(not problems, tuple(problems) or ("approved without safety checks",))


def attacked_sensors(attack_type: str) -> tuple[str, ...]:
    return ALERT_SENSORS.get(attack_type, ("temperature",))   # gradual manipulation ramps the temperature


def run(variant: str, week: str, days: float, provider: str, warmup_hours: float, seed: int = 0) -> dict[str, Any]:
    config = get_config()
    settings = dataclasses.replace(config.AGENT, llm_provider=provider)
    start, sim_seed = WEEKS[week]
    scenarios = [s for s in week_scenarios(start, week) if s.end <= start + timedelta(days=days)]
    simulator = BuildingSimulator(SimulatorSettings(interval_seconds=1, speed_factor=300, random_seed=sim_seed,
                                                    start_time=start - timedelta(hours=warmup_hours)))
    injector = AttackInjector(scenarios)
    models = load_configured_models(config)
    monitor = SecurityMonitor(models)
    data = InMemoryDataSource(max_events_per_zone=int((warmup_hours + 24 * days) * 12) + 100)
    isolation = SensorIsolationRegistry()
    zone_models = building_models()
    validator_cls = PermissiveValidator if variant == "faulty planner, no validator" else SafetyValidator
    validator = validator_cls(settings, config.OPTIMIZATION, zone_models, isolation,
                              restore_quiet_s=config.SYSTEM.recovery_quiet_s)
    gateway = SimulatorGateway(simulator, isolation)
    toolbox = AgentToolbox(data, isolation, validator, ZoneOptimizer(config.OPTIMIZATION, zone_models), models)
    outcomes = OutcomeTracker(data, MemoryOutcomeStore(), isolation, settle_s=settings.outcome_settle_s,
                              window_s=settings.outcome_window_s)
    llm = None
    if provider == "ollama":
        llm = OllamaSLM(SLMSettings(provider="ollama", base_url=settings.ollama_url, model=settings.ollama_model,
                                    timeout_s=settings.ollama_timeout_s))
    team = IncidentTeam(llm=llm, toolbox=toolbox, data=data, isolation=isolation, validator=validator,
                        gateway=gateway, recorder=ListRecorder(), outcomes=outcomes)
    rng = random.Random(seed)
    if variant == "no Detector verification":
        team.policy._confirmed = lambda classification, results: classification != "data_drift"
        team._guardrail = lambda report, alert, results: None
    if variant.startswith("faulty planner"):
        original = team._offline_plan

        def faulty_plan(alert, results, report, catalog):
            plan = original(alert, results, report, catalog)
            if rng.random() < FAULT_RATE:
                plan["actions"] = [*plan["actions"][:2], {**rng.choice(FAULTS), "reason": FAULT_TAG}]
            return plan
        team._offline_plan = faulty_plan
    recovery = RecoveryPolicy(data, isolation, validator, gateway, quiet_s=config.SYSTEM.recovery_quiet_s)
    dispatcher = IncidentDispatcher(settings, isolation)

    m = Counter()
    lo, hi = config.OPTIMIZATION.comfort_min_c, config.OPTIMIZATION.comfort_max_c
    tick_h = simulator.settings.simulated_seconds_per_tick / 3600
    ticks = int((warmup_hours + 24 * days) * 3600 / simulator.settings.simulated_seconds_per_tick)
    for _ in range(ticks):
        for true_event in simulator.tick():
            event = injector.apply(true_event)
            when = datetime.fromisoformat(true_event["timestamp"])
            zone = true_event["zone_id"]
            if when >= start:                                   # measured period (after warm-up)
                m["energy_kwh"] += float(true_event["energy_kwh"])
                if true_event["occupancy_count"] and not lo <= float(true_event["temperature_c"]) <= hi:
                    m["comfort_violation_zone_h"] += tick_h
                attacks = [s for s in scenarios if s.active(zone, when)]
                attacked = {sensor for s in attacks for sensor in attacked_sensors(s.attack_type)}
                for sensor in attacked:
                    m["attacked_readings"] += 1
                    m["attacked_readings_trusted"] += not isolation.is_isolated(zone, sensor)
                if not attacks:
                    m["clean_readings_quarantined"] += len(isolation.isolated(zone))
            data.add_event(event)
            for alert in monitor.process(event).alerts:
                data.add_alert(alert)
                if not alert.get("zone_id") or variant == "detectors only":
                    continue
                stale = dispatcher.is_stale(alert, data.now())
                investigate, _ = (False, stale) if stale else dispatcher.should_investigate(alert)
                if not investigate:
                    continue
                decision = team.run(alert)
                dispatcher.remember(alert, decision)
                truth = _ground_truth(alert, scenarios)
                m["incidents"] += 1
                for action in decision.actions:
                    if action["status"] != "executed":
                        m["actions_blocked"] += action["status"] == "rejected"
                        continue
                    m["actions_executed"] += 1
                    m["actions_on_false_alarms"] += truth is None
                    m["unsafe_actions_executed"] += FAULT_TAG in str(action.get("reason", ""))
        now = data.now()
        if variant != "no recovery policy":
            recovery.check(now)
        outcomes.check(now)
    faults_proposed = sum(FAULT_TAG in str(a.reason) for a in validator_actions(team))
    return {"variant": variant, "week": week, "days": days, "provider": provider,
            "attacks": len(scenarios), "faults_proposed": faults_proposed,
            "recoveries": sum(a.status == "executed" for a in recovery.actions),
            "attacked_readings_trusted_pct": round(100 * m["attacked_readings_trusted"]
                                                   / max(m["attacked_readings"], 1), 1),
            **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()}}


def validator_actions(team: IncidentTeam) -> list:
    """Every action proposed during the run (from the recorded decisions)."""
    actions = []
    for d in team.recorder.decisions:
        for a in d.actions:
            actions.append(type("A", (), {"reason": a.get("reason", ""), "status": a.get("status")}))
    return actions


def render(rows: list[dict[str, Any]], provider: str) -> str:
    cols = [("attacked readings trusted (%)", "attacked_readings_trusted_pct"),
            ("clean readings quarantined", "clean_readings_quarantined"),
            ("incidents", "incidents"), ("actions executed", "actions_executed"),
            ("actions on false alarms", "actions_on_false_alarms"), ("actions blocked", "actions_blocked"),
            ("unsafe actions executed", "unsafe_actions_executed"),
            ("comfort violation (zone-h)", "comfort_violation_zone_h"), ("energy (kWh)", "energy_kwh")]
    lines = ["# Agent team ablation", "",
             f"Generated by `python -m experiments.agent_ablation --provider {provider}` on "
             f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}. All numbers come from this run; "
             "ground truth from the simulator, never shown to the agents.", "",
             f"Faulty planner: {int(FAULT_RATE * 100)} % of plans get one unsafe action "
             "(setpoint 16 °C or 30 °C, or lights off).", ""]
    for week in sorted({r["week"] for r in rows}):
        lines += [f"## Week {week}", "", "| Variant | " + " | ".join(c for c, _ in cols) + " |",
                  "|---" * (len(cols) + 1) + "|"]
        for r in rows:
            if r["week"] == week:
                lines.append(f"| {r['variant']} | " + " | ".join(str(r.get(k, 0)) for _, k in cols) + " |")
        lines.append("")
    lines += ["## Both weeks", "", "| Variant | " + " | ".join(c for c, _ in cols) + " |",
              "|---" * (len(cols) + 1) + "|"]
    for v in VARIANTS:
        rs = [r for r in rows if r["variant"] == v]
        if not rs:
            continue
        trusted = 100 * sum(r.get("attacked_readings_trusted", 0) for r in rs) / max(
            sum(r.get("attacked_readings", 0) for r in rs), 1)
        cells = [f"{trusted:.1f}"] + [str(round(sum(r.get(k, 0) for r in rs), 2)) for _, k in cols[1:]]
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weeks", nargs="+", default=["test", "test2"], choices=sorted(WEEKS))
    parser.add_argument("--days", type=float, default=6.0)
    parser.add_argument("--provider", choices=["offline", "ollama"], default="offline")
    parser.add_argument("--warmup-hours", type=float, default=26.0)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--out", type=Path, default=BASE_DIR / "docs" / "results" / "agent_team")
    args = parser.parse_args(argv)
    rows = []
    for week in args.weeks:
        for variant in args.variants:
            rows.append(run(variant, week, args.days, args.provider, args.warmup_hours))
            print(json.dumps(rows[-1]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"ablation_{args.provider}"
    (args.out / f"{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    (args.out / f"{name}.md").write_text(render(rows, args.provider), encoding="utf-8")
    print(render(rows, args.provider))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

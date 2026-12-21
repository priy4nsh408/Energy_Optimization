"""Metrics and report of the LLM agent evaluation runner (no Ollama needed)."""

from experiments import llm_agent_eval as e


def _result(provider: str, answers: int, fallbacks: int) -> dict:
    agent = {"messages": answers + fallbacks, "model_answers": answers, "fallbacks": fallbacks, "guardrails": 1}
    return {"setup": {"provider": provider, "incidents": 10, "attacks_scheduled": 4},
            "agents": {"detector": dict(agent), "planner": dict(agent)},
            "detector_vs_ground_truth": {"precision": 0.6, "recall": 0.75, "attacks_confirmed": 3},
            "actions": {"safety_verdicts": {"approved": 6, "rejected": 2}, "final_status": {"executed": 5}},
            "team": {"mean_incident_s": 4.2}}


def test_metrics_llm_and_rules():
    m = e.metrics(_result("ollama", answers=9, fallbacks=1))
    assert m["model_answer_rate"] == 0.9
    assert m["fallbacks"] == 2
    assert m["validator_rejected"] == 2 and m["rejected_rate"] == 0.25
    assert m["guardrail_overrides"] == 2
    rules = e.metrics(_result("offline", answers=0, fallbacks=0))
    assert rules["model_answer_rate"] is None and rules["fallbacks"] is None


def test_render_groups_runs():
    runs = [{"config": "mistral:7b", "week": w, "repeat": r, "metrics": e.metrics(_result("ollama", 8, 2))}
            for w in ("test", "test2") for r in (1, 2)]
    report = e.render(runs)
    assert "| mistral:7b | 4 |" in report
    assert report.count("| mistral:7b | test") == 4

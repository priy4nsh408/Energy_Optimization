# Roadmap: from conference paper to Q1 journal

## Where the paper stands

Strong: real data at scale (227 BDG2 buildings, rolling-origin, significance tests), an honest
negative-result culture (what did *not* help), a reproducible open system, and an ablation that
shows the safety validator matters.

Gaps a Q1 reviewer will raise, in order of severity:

1. **The LLM agents are never evaluated** — all agent results use rule-based roles.
2. **Closed-loop control is simulation-only**, with a simple simulator and synthetic carbon.
3. **Attacks are non-adaptive**, and there is no comparison with published detectors.
4. **No state-of-the-art forecasting baseline** (foundation models / transformers).
5. **Novelty is spread over many parts**; a journal paper needs one clear central claim.

Proposed central claim for the journal: *"A deterministic safety layer makes LLM-agent building
operation safe under both cyber-attacks and model failures — measured on real data and a
physics-based building model."*

## Target journals

| Journal | Why |
|---|---|
| Applied Energy (Q1) | Building energy + ML + control; values real-data rigour |
| Energy and Buildings (Q1) | Core building-energy venue; less CS-heavy |
| IEEE Transactions on Smart Grid (Q1) | Cyber-security of energy systems; strict on attack models |
| Building and Environment / Sustainable Cities and Society (Q1) | Broader smart-building scope |

Typical length 10–14 journal pages (8–10k words), plus a response letter on revision.
Allow 3–6 months for review. A journal version must add **substantially new content
(≈30 %+)** over the conference paper and cite it; check the journal's policy.

## Steps (one at a time, each with a result and an inference)

| # | Step | Closes gap | Who / where | Effort |
|---|---|---|---|---|
| 1 | **Evaluate Mistral 7B agents** on the labelled weeks and in the ablation (diagnosis precision/recall, invalid/unsafe proposals, latency), 3+ runs for variance; compare with rule roles | 1 | Script in repo, **run on your Windows PC with Ollama** | 1 week |
| 2 | **Second LLM** (e.g. Llama 3.1 8B, Qwen 2.5 7B) and a prompt-injection test (adversarial text in alert fields) | 1 | Same | 1 week |
| 3 | **Adaptive attacker** on BDG2: attacker who knows the detectors and keeps residuals under the CUSUM threshold; report the energy an undetected attacker can steal | 3 | Container | 3–4 days |
| 4 | **Published detection baselines**: autoencoder + one-class SVM ensemble (Haque et al. 2021), LSTM-AE | 3 | Container | 3–4 days |
| 5 | **Season-aware calibration** of detectors to reduce false alarms (0.88 → target < 0.3 per building-week) | 3 | Container | 2–3 days |
| 6 | **Foundation-model forecaster** (Chronos/TimesFM) on BDG2 | 4 | Needs huggingface.co allowed (or run locally) | 3–4 days |
| 7 | **Physics-based building** (EnergyPlus reference office via a co-simulation such as BOPTEST) for the closed loop and attacks | 2 | Local or container with Docker | 2–3 weeks |
| 8 | **Real carbon intensity** (e.g. historical grid data) and real tariffs for cost results | 2 | Container | 2 days |
| 9 | **Real-building data** if the college can provide BMS/meter data (even one month) — strongest single addition | 2 | Guides / campus facilities | depends |
| 10 | **Rewrite as a journal paper**: one central claim, full related-work table, threats to validity, all new results; cite the conference paper | 5 | — | 2 weeks |

Recommended order: 1 → 3 → 4 → 5 → 6 → 2 → 8 → 7 → 9 → 10. Steps 1–5 can be done before the
SmartGridComm deadline, and step 1 is worth putting into the conference paper itself.

## Step 1 — how to run it on your PC

Ollama must be running with the model pulled. From the repository root (activate the venv first):

```bash
ollama pull mistral:7b
python -m experiments.llm_agent_eval --check
python -m experiments.llm_agent_eval --repeats 3
python -m experiments.agent_ablation --provider ollama --variants "full team" "faulty planner + validator" "faulty planner, no validator"
```

The first evaluation command runs the rule-based roles once and Mistral 3 times on each of the two
labelled weeks (expect several hours: every incident is several model calls). Each finished run is
saved in `docs/results/agent_team/llm_eval/runs/`; if the PC sleeps or you stop it, start the same
command again and it continues. Commit and push `docs/results/agent_team/` afterwards and I will
analyse the results and write them into the paper. Step 2 is the same command with
`--model llama3.1:8b` (after `ollama pull llama3.1:8b`).

## Timeline (suggested)

- **Jan–Feb 2027:** steps 1, 3, 4, 5 → update the conference paper.
- **Mar–Apr 2027:** submit to SmartGridComm (or ISGT Asia by 31 Mar); steps 6, 2, 8.
- **May–Jul 2027:** step 7 (and 9 if data is available).
- **Aug–Sep 2027:** step 10, submit the journal paper (after the conference decision, citing it).

/* Agent team page: replays how the Detector, Planner and Executor agents handled each incident. */
"use strict";

(() => {
  const {api, escapeHtml, fmt} = App;
  const W = 1200, H = 440;
  // Nodes in the 1200 x 440 drawing (centre positions; width as a share of the drawing).
  const NODES = {
    monitor: {x: 95, y: 205, w: 0.11, icon: "shield-exclamation", color: "#64748b", name: "Security monitor",
              role: "detectors raise alerts", small: true},
    tools: {x: 300, y: 58, w: 0.11, icon: "tools", color: "#94a3b8", name: "Investigation tools",
            role: "data + re-run detectors", small: true},
    detector: {x: 300, y: 205, w: 0.135, icon: "search", color: "#2563eb", name: "Detector agent",
               role: "finds and describes the problem", ai: true},
    planner: {x: 520, y: 205, w: 0.135, icon: "lightbulb", color: "#7c3aed", name: "Planner agent",
              role: "proposes the fix and its effect", ai: true},
    safety: {x: 738, y: 205, w: 0.12, icon: "shield-check", color: "#0f766e", name: "Safety validator",
             role: "fixed rules, not AI", small: true},
    executor: {x: 955, y: 205, w: 0.135, icon: "gear-wide-connected", color: "#ea580c", name: "Executor agent",
               role: "acts and measures the result", ai: true},
    building: {x: 1128, y: 205, w: 0.11, icon: "building", color: "#475569", name: "Simulated building",
               role: "zones, sensors, HVAC", small: true},
    operator: {x: 955, y: 385, w: 0.13, icon: "person-badge", color: "#334155", name: "Operator",
               role: "reads the reports", small: true},
  };
  const HALF_H = {small: 52, big: 62};
  const KIND_ICON = {alert: "bell", investigation: "tools", report: "file-earmark-text", plan: "clipboard-check",
                     verdict: "shield-check", execution: "play-circle", measure: "rulers", performance: "graph-up-arrow"};
  let incidents = [], selected = null, timer = null, speed = 1, cursor = 0, steps = [], playing = false;
  let run = 0;           // replay generation: a replay stops drawing as soon as a newer one (or stop) begins

  // -- geometry ---------------------------------------------------------------------
  const halfW = (n) => n.w * W / 2;
  const halfH = (n) => (n.small ? HALF_H.small : HALF_H.big);
  function edgePath(from, to, kind) {
    const a = NODES[from], b = NODES[to];
    if (!a || !b) return null;
    if (from === "detector" && to === "executor") {           // nothing to fix: skip the planner
      return `M ${a.x + 40} ${a.y - halfH(a)} C ${a.x + 200} ${a.y - 175}, ${b.x - 200} ${b.y - 175}, ${b.x - 40} ${b.y - halfH(b)}`;
    }
    if (kind === "measure") {                                // executor watches the building's KPIs
      return `M ${a.x + 50} ${a.y + halfH(a)} C ${a.x + 80} ${a.y + 135}, ${b.x - 10} ${b.y + 135}, ${b.x} ${b.y + halfH(b)}`;
    }
    if (a.x === b.x) {                                       // vertical
      const down = b.y > a.y;
      return `M ${a.x} ${a.y + (down ? halfH(a) : -halfH(a))} L ${b.x} ${b.y + (down ? -halfH(b) : halfH(b))}`;
    }
    return `M ${a.x + halfW(a)} ${a.y} L ${b.x - halfW(b)} ${b.y}`;
  }
  const EDGES = [["monitor", "detector", "alert", "alert"], ["detector", "tools", "investigation", "tools"],
                 ["detector", "planner", "report", "report"], ["detector", "executor", "report", "nothing to fix"],
                 ["planner", "safety", "plan", "fix"], ["safety", "executor", "verdict", "approved"],
                 ["executor", "building", "execution", "acts"], ["executor", "building", "measure", "measures KPIs"],
                 ["executor", "operator", "performance", "performance report"]];
  const edgeId = (from, to, kind) => `edge-${from}-${to}${kind === "measure" ? "-m" : ""}`;

  function drawDiagram() {
    const flow = document.getElementById("team-flow");
    const svg = document.getElementById("team-edges");
    svg.innerHTML = '<defs><marker id="team-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#94a3b8"/></marker></defs>';
    EDGES.forEach(([from, to, kind, label]) => {
      const d = edgePath(from, to, kind);
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", d);
      path.setAttribute("id", edgeId(from, to, kind));
      path.setAttribute("class", `edge${(from === "detector" && to === "executor") || kind === "measure" ? " alt" : ""}`);
      path.setAttribute("marker-end", "url(#team-arrow)");
      path.style.setProperty("--edge", NODES[from].color);
      svg.appendChild(path);
      const mid = path.getPointAtLength(path.getTotalLength() / 2);
      const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
      text.setAttribute("class", "edge-label");
      const vertical = NODES[from].x === NODES[to].x && kind !== "measure";
      text.setAttribute("x", mid.x + (vertical ? 8 : 0));
      text.setAttribute("y", mid.y + (vertical ? 4 : kind === "measure" ? 18 : -10));
      text.setAttribute("text-anchor", vertical ? "start" : "middle");
      text.textContent = label;
      svg.appendChild(text);
    });
    flow.querySelectorAll(".tnode").forEach((n) => n.remove());
    Object.entries(NODES).forEach(([id, n]) => {
      const div = document.createElement("div");
      div.className = `tnode${n.small ? " small" : ""}${n.ai ? " ai" : ""}`;
      div.id = `tnode-${id}`;
      div.style.cssText = `left:${100 * n.x / W}%;top:${100 * n.y / H}%;width:${100 * n.w}%;--node:${n.color}`;
      div.innerHTML = `<div class="avatar"><i class="bi bi-${n.icon}"></i></div><div class="tname">${n.name}</div>
        <div class="trole">${n.role}</div>${n.ai ? `<span class="tbadge" id="tbadge-${id}">${n.ai ? "AI agent" : ""}</span>` : ""}`;
      flow.appendChild(div);
    });
  }

  // -- replay -----------------------------------------------------------------------
  function stepsOf(d) {
    const list = (d.team_log || []).map((m) => ({...m}));
    const o = d.outcome_report;
    if (o && o.status === "evaluated") {
      list.push({agent: "executor", to: "operator", kind: "performance", title: "Performance report",
                 text: o.summary, data: o, provider: (o.summarized_by || "").includes("(ollama)") ? "ollama" : "offline",
                 model: o.summarized_by});
    }
    return list;
  }

  function resetDiagram() {
    document.querySelectorAll(".tnode").forEach((n) => n.classList.remove("active", "done", "thinking"));
    document.querySelectorAll(".team-edges .edge").forEach((e) => e.classList.remove("active", "used"));
    document.querySelectorAll(".team-edges .packet").forEach((p) => p.remove());
  }

  function animatePacket(path, color, label, duration) {
    return new Promise((resolve) => {
      const svg = document.getElementById("team-edges");
      const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
      g.setAttribute("class", "packet");
      g.innerHTML = `<circle r="15" fill="${color}"></circle><text>${label}</text>`;
      svg.appendChild(g);
      const length = path.getTotalLength();
      const start = performance.now();
      function frame(now) {
        const t = Math.min(1, (now - start) / duration);
        const eased = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
        const p = path.getPointAtLength(eased * length);
        g.setAttribute("transform", `translate(${p.x} ${p.y})`);
        if (t < 1) requestAnimationFrame(frame); else { g.remove(); resolve(); }
      }
      requestAnimationFrame(frame);
    });
  }

  function who(m) {
    const n = NODES[m.agent];
    return n ? n.name : m.agent;
  }

  function caption(m, index) {
    const to = NODES[m.to] ? NODES[m.to].name : m.to;
    document.getElementById("team-caption").innerHTML =
      `<span class="text-muted">Step ${index + 1} of ${steps.length}:</span> <strong>${escapeHtml(who(m))} → ${escapeHtml(to)}</strong> · ` +
      `${escapeHtml(m.title || "")}${m.text ? ` — ${escapeHtml(String(m.text).slice(0, 220))}${String(m.text).length > 220 ? "…" : ""}` : ""}`;
  }

  async function playStep(index, animate = true, token = run) {
    const m = steps[index];
    if (!m || token !== run) return;
    const from = document.getElementById(`tnode-${m.agent}`), to = document.getElementById(`tnode-${m.to}`);
    document.querySelectorAll(".tnode.active").forEach((n) => n.classList.remove("active"));
    document.querySelectorAll(".team-edges .edge.active").forEach((e) => { e.classList.remove("active"); e.classList.add("used"); });
    caption(m, index);
    if (from) from.classList.add("active", m.provider === "ollama" ? "thinking" : "done");
    const path = document.getElementById(edgeId(m.agent, m.to, m.kind));
    if (path) {
      path.classList.add("active");
      if (animate) await animatePacket(path, (NODES[m.agent] || {}).color || "#2563eb", index + 1, 1300 / speed);
    }
    if (token !== run) return;                       // a newer replay started while this packet was moving
    if (from) { from.classList.remove("thinking"); from.classList.add("done"); }
    if (to) to.classList.add("active", "done");
    appendMessage(m, index);
  }

  async function play() {
    if (!selected) return;
    stop();
    const token = run;
    playing = true;
    resetDiagram();
    document.getElementById("team-transcript").innerHTML = "";
    // A local index: an older replay finishing its animation must not move this replay's position.
    for (let i = 0; i < steps.length && token === run; i += 1) {
      cursor = i;
      await playStep(i, true, token);
      if (token === run) await new Promise((r) => { timer = setTimeout(r, 650 / speed); });
    }
    if (token === run) cursor = steps.length;
    if (token === run) playing = false;
  }

  function stop() { run += 1; playing = false; clearTimeout(timer); }

  function stepOnce() {
    if (!selected) return;
    stop();
    if (cursor >= steps.length || cursor === 0) {
      resetDiagram();
      document.getElementById("team-transcript").innerHTML = "";
      cursor = 0;
    }
    playStep(cursor);
    cursor += 1;
  }

  // -- transcript -------------------------------------------------------------------
  function provenance(m) {
    if (m.provider === "ollama") return `answered by ${escapeHtml(m.model || "the model")}`;
    if (m.provider === "rules") return escapeHtml(m.model || "deterministic rules");
    if (m.provider === "offline") return "rule-based role (no model)";
    return "";
  }

  function details(m) {
    const d = m.data || {};
    if (m.kind === "report" && d.issue_type) {
      return `<details><summary>Detector's findings</summary><ul class="mb-0">
        <li>Issue: <strong>${escapeHtml(Glossary.classification(d.issue_type).label || d.issue_type)}</strong>
          · confidence ${escapeHtml(d.confidence)} · severity ${escapeHtml(d.severity)}</li>
        <li>Sensors not trusted: ${escapeHtml((d.affected_sensors || []).map(Glossary.sensor).join(", ") || "none")}</li>
        ${(d.evidence || []).map((e) => `<li>${escapeHtml(Glossary.humanize(e))}</li>`).join("")}</ul></details>`;
    }
    if (m.kind === "plan" && d.actions) {
      const rows = d.actions.map((a, i) => {
        const pre = (d.proposals || [])[i] || {};
        return `<tr><td>${escapeHtml(Glossary.action(a.action_type === "clear_overrides" ? "clear_overrides" : a.action_type,
          {sensor: a.sensor, setpoint_c: a.setpoint_c, lighting_level: (a.lighting_level_pct ?? 0) / 100}))}</td>
          <td>${escapeHtml(a.expected_effect || "")}</td><td>${escapeHtml(pre.pre_check || pre.error || "")}</td></tr>`;
      }).join("");
      return `<details open><summary>Proposed actions and expected effect</summary>
        <table class="table table-sm"><thead><tr><th>Action</th><th>Expected effect on the readings</th><th>Pre-check</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="3" class="text-muted">none</td></tr>'}</tbody></table>
        ${d.expected_effect_on_energy ? `<div><strong>Energy:</strong> ${escapeHtml(d.expected_effect_on_energy)}</div>` : ""}</details>`;
    }
    if (m.kind === "verdict" && d.verdicts) {
      return `<details open><summary>Safety verdicts</summary><ul class="mb-0">${d.verdicts.map((v) =>
        `<li><span class="pill ${escapeHtml(v.status)}">${escapeHtml(v.status)}</span>
          ${escapeHtml(Glossary.action(v.action_type, v.parameters || {}))}${v.status === "rejected" ? ` — ${escapeHtml(v.reason || "")}` : ""}</li>`).join("")}</ul></details>`;
    }
    if (m.kind === "execution" && d.results) {
      return `<details><summary>What was carried out</summary><ul class="mb-0">${d.results.map((r) =>
        `<li><span class="pill ${escapeHtml(r.status)}">${escapeHtml(r.status)}</span> ${escapeHtml(Glossary.action(r.action_type, r.parameters || {}))}: ${escapeHtml(r.result || "")}</li>`).join("")}</ul></details>`;
    }
    if (m.kind === "investigation" && d.tools) {
      return `<details><summary>Tools used</summary><div>${d.tools.map((t) => `<code>${escapeHtml(t)}</code>`).join(" · ")}</div></details>`;
    }
    return "";
  }

  function appendMessage(m, index) {
    const n = NODES[m.agent] || {icon: "chat", color: "#64748b"};
    const to = NODES[m.to] ? NODES[m.to].name : m.to;
    const box = document.getElementById("team-transcript");
    const div = document.createElement("div");
    div.className = "tmsg";
    div.style.setProperty("--node", n.color);
    div.innerHTML = `<div class="ico"><i class="bi bi-${KIND_ICON[m.kind] || n.icon}"></i></div><div class="bubble">
      <div class="head"><span><strong>${escapeHtml(who(m))}</strong> → ${escapeHtml(to)} · ${escapeHtml(m.title || "")}</span>
        <span>step ${index + 1}${m.duration_ms != null ? ` · ${(m.duration_ms / 1000).toFixed(1)} s` : ""}</span></div>
      <div>${escapeHtml(Glossary.humanize(m.text || ""))}</div>
      ${details(m)}
      <div class="meta">${provenance(m)}${m.fallback ? ` · <span class="warn"><i class="bi bi-exclamation-triangle"></i> ${escapeHtml(m.fallback)}</span>` : ""}
        ${m.guardrail ? ` · <span class="warn"><i class="bi bi-shield-lock"></i> guardrail: ${escapeHtml(m.guardrail)}</span>` : ""}</div></div>`;
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
  }

  // -- outcome ----------------------------------------------------------------------
  function renderOutcome(d) {
    const o = d.outcome_report;
    const text = document.getElementById("team-outcome-text");
    const box = document.getElementById("chart-team-outcome");
    const badge = document.getElementById("team-verdict");
    box.innerHTML = "";
    badge.innerHTML = "";
    if (!o) {
      text.textContent = (d.actions || []).some((a) => ["executed", "approved"].includes(a.status))
        ? "Measurement not recorded for this incident." : "No action was carried out for this incident, so there is nothing to measure.";
      return;
    }
    if (o.status !== "evaluated") {
      badge.innerHTML = '<span class="verdict pending">measuring…</span>';
      text.innerHTML = `The Executor recorded the zone's performance before its actions and will measure again at simulated time
        <strong>${escapeHtml(fmt.time(o.due_at))}</strong> (after a 15-minute settling period and a one-hour window).`;
      return;
    }
    const verdict = (o.improvement || {}).verdict || "no_change";
    badge.innerHTML = `<span class="verdict ${escapeHtml(verdict)}">${escapeHtml(verdict.replace("_", " "))}</span>`;
    text.innerHTML = `${escapeHtml(o.summary || "")}<div class="text-muted mt-1">Report by ${escapeHtml(o.summarized_by || "")} ·
      Planner expected: ${escapeHtml(o.expected || "—")}</div>`;
    // Judged measures first; context (attack activity, occupancy, weather) after.
    const kpis = Object.values((o.improvement || {}).kpis || {}).sort((x, y) => (x.better == null) - (y.better == null));
    box.innerHTML = kpis.length ? `<table class="table table-sm align-middle mb-0"><thead><tr><th>Measure</th>
      <th class="text-end">Before</th><th class="text-end">After</th><th>Change</th></tr></thead><tbody>${kpis.map((k) => {
        const max = Math.max(Math.abs(k.before), Math.abs(k.after), 1e-9);
        const tone = k.better == null ? "#94a3b8" : k.better ? "#16a34a" : "#dc2626";
        return `<tr><td>${escapeHtml(k.label)}</td><td class="text-end">${fmt.num(k.before, 2)}</td><td class="text-end">${fmt.num(k.after, 2)}</td>
          <td style="min-width:180px"><div class="d-flex align-items-center gap-2">
            <div class="flex-grow-1"><div style="height:6px;background:#cbd5e1;border-radius:3px;width:${(100 * Math.abs(k.before) / max).toFixed(0)}%"></div>
              <div style="height:6px;background:${tone};border-radius:3px;margin-top:2px;width:${(100 * Math.abs(k.after) / max).toFixed(0)}%"></div></div>
            <span style="color:${tone};font-weight:600">${k.change > 0 ? "+" : ""}${fmt.num(k.change, 2)}${k.change_pct != null ? ` (${k.change_pct > 0 ? "+" : ""}${fmt.num(k.change_pct, 0)} %)` : ""}</span></div></td></tr>`;
      }).join("")}</tbody></table><div class="small text-muted mt-1">Grey bar = before, coloured bar = after (green better, red worse, grey not judged).</div>`
      : '<p class="text-muted mb-0">No comparable measurements.</p>';
  }

  // -- incident list, stats ---------------------------------------------------------
  function verdictOf(d) {
    const o = d.outcome_report;
    if (o && o.status === "evaluated") return (o.improvement || {}).verdict || "no_change";
    if (o) return "pending";
    return null;
  }

  function renderList() {
    const box = document.getElementById("team-incidents");
    if (!incidents.length) {
      box.innerHTML = '<div class="list-group-item text-muted">No incident handled by the agent team yet. Launch a simulated attack on the Security page.</div>';
      return;
    }
    box.innerHTML = incidents.map((d) => {
      const agents = new Set((d.team_log || []).map((m) => m.agent));
      const v = verdictOf(d);
      const c = Glossary.classification(d.classification);
      return `<button type="button" class="list-group-item list-group-item-action ${selected && selected.decision_id === d.decision_id ? "active" : ""}"
          data-id="${escapeHtml(d.decision_id)}">
        <div class="d-flex justify-content-between gap-2"><strong>${escapeHtml(d.zone_id || "building")} · ${escapeHtml(c.label)}</strong>
          <span class="text-muted text-nowrap">${escapeHtml(fmt.time(d.finished_at).slice(5))}</span></div>
        <div class="text-muted">${escapeHtml(d.outcome || "")}${v ? ` · <span class="verdict ${escapeHtml(v)}">${escapeHtml(v.replace("_", " "))}</span>` : ""}</div>
        <div class="flow">${["detector", "planner", "safety", "executor"].map((a) =>
          `<span class="${agents.has(a) ? "on" : ""}" style="--c:${NODES[a].color}" title="${NODES[a].name}"></span>`).join("")}
          <small class="text-muted ms-1">${escapeHtml(d.llm_provider || "")}</small></div></button>`;
    }).join("");
    box.querySelectorAll("[data-id]").forEach((b) => b.addEventListener("click", () => select(b.dataset.id, true)));
  }

  function renderStats(stats, provider, model) {
    const s = stats || {};
    const evaluated = (s.outcomes || {}).evaluated || 0;
    const improved = (s.verdicts || {}).improved || 0;
    const tile = (icon, grad, label, value, sub) => `<div class="col-6 col-lg-3"><div class="card kpi h-100"><div class="card-body">
      <div class="kpi-icon ${grad}"><i class="bi bi-${icon}"></i></div><div><div class="kpi-label">${label}</div>
      <div class="kpi-value">${value}</div><div class="kpi-sub">${sub}</div></div></div></div></div>`;
    document.getElementById("team-kpis").innerHTML =
      tile("inboxes", "bg-grad-blue", "Incidents handled", s.incidents ?? 0, "by the three agents") +
      tile("search", "bg-grad-red", "Problems confirmed", s.confirmed ?? 0, "the rest were false alarms") +
      tile("play-circle", "bg-grad-teal", "Actions carried out", s.actions_executed ?? 0, "after the safety check") +
      tile("graph-up-arrow", "bg-grad-green", "Measured improvements", `${improved} / ${evaluated}`,
           `${(s.outcomes || {}).pending || 0} still being measured`);
    document.getElementById("team-model").innerHTML = provider === "ollama"
      ? `<i class="bi bi-cpu"></i> ${escapeHtml(model || "")} via Ollama`
      : provider === "offline" ? '<i class="bi bi-diagram-3"></i> rule-based roles (no model)'
      : `<i class="bi bi-robot"></i> single agent: ${escapeHtml(provider || "")}`;
    ["detector", "planner", "executor"].forEach((a) => {
      const badge = document.getElementById(`tbadge-${a}`);
      if (badge) badge.textContent = provider === "ollama" ? `AI agent · ${model}` : "rule-based role";
    });
    const roles = {monitor: "raises alerts", detector: "investigates, confirms, describes", planner: "chooses the fix, predicts the effect",
                   safety: "approves or rejects (rules)", executor: "carries out, measures"};
    const agents = s.agents || {};
    document.getElementById("team-stats").innerHTML = Object.keys(roles).map((a) => {
      const x = agents[a] || {};
      return `<tr><td><i class="bi bi-${NODES[a].icon}" style="color:${NODES[a].color}"></i> ${NODES[a].name}</td><td class="text-muted">${roles[a]}</td>
        <td class="text-end">${x.messages ?? 0}</td><td class="text-end">${x.model_answers ?? 0}</td><td class="text-end">${x.fallbacks ?? 0}</td>
        <td class="text-end">${x.guardrails ?? 0}</td><td class="text-end">${x.mean_ms != null ? `${(x.mean_ms / 1000).toFixed(1)} s` : "—"}</td></tr>`;
    }).join("");
  }

  function select(id, autoplay) {
    selected = incidents.find((d) => d.decision_id === id) || null;
    renderList();
    if (!selected) return;
    steps = stepsOf(selected);
    cursor = 0;
    document.getElementById("team-incident-label").textContent =
      `(${selected.zone_id || "building"}, ${fmt.time(selected.finished_at)})`;
    renderOutcome(selected);
    if (autoplay) play();
    else {
      stop();
      resetDiagram();
      document.getElementById("team-transcript").innerHTML = "";
      steps.forEach((m, i) => appendMessage(m, i));
    }
  }

  // -- workload ---------------------------------------------------------------------
  async function loadWorkload() {
    const w = await api("/api/agent/workload?minutes=60");
    const s = w.service || {};
    const waiting = s.waiting || [];
    const pct = w.utilisation_pct;
    const tone = pct == null ? "text-muted" : pct >= 100 ? "text-danger" : pct >= 70 ? "text-warning" : "text-success";
    const box = (label, value, sub, cls = "") => `<div class="col-6 col-lg-3"><div class="border rounded-3 p-2 h-100">
      <div class="small text-muted">${label}</div><div class="fs-5 fw-bold ${cls}">${value}</div><div class="small text-muted">${sub}</div></div></div>`;
    document.getElementById("workload-summary").innerHTML =
      box("Incidents handled", `${w.incidents_per_hour}/h`, `${w.incidents} in the window; ${w.alerts_per_hour} alerts/h arrived`) +
      box("Time per incident", w.mean_incident_s != null ? `${w.mean_incident_s} s` : "—",
          w.capacity_per_hour ? `capacity about ${w.capacity_per_hour} incidents/h` : "no incident yet") +
      box("Capacity used", pct != null ? `${pct} %` : "—", pct >= 100 ? "the agents cannot keep up" : "share of what the team can do", tone) +
      box("Waiting now", s.online ? waiting.length : "—",
          !s.online ? "agent service not reporting" : s.current
            ? `working on ${escapeHtml(s.current.zone_id || "building")} ${escapeHtml(Glossary.classification(s.current.classification).label)}`
            : "idle" + (waiting.length ? ` · next: ${escapeHtml(waiting.map((x) => x.zone_id || "building").join(", "))}` : ""));
    const rows = ["detector", "planner", "safety", "executor"].map((key) => {
      const a = (w.agents || {})[key] || {messages: 0, per_hour: 0, busy_pct: 0, fallbacks: 0};
      const n = NODES[key];
      return `<tr><td><i class="bi bi-${n.icon}" style="color:${n.color}"></i> ${n.name}</td>
        <td class="text-end">${a.messages}</td><td class="text-end">${a.per_hour}/h</td>
        <td class="text-end">${a.mean_s != null ? `${a.mean_s} s` : "—"}</td><td class="text-end">${a.slowest_s != null ? `${a.slowest_s} s` : "—"}</td>
        <td><div class="d-flex align-items-center gap-2"><div class="flex-grow-1" style="height:8px;background:#eef2f7;border-radius:4px">
          <div style="height:8px;width:${Math.min(100, a.busy_pct)}%;background:${n.color};border-radius:4px"></div></div>
          <span class="small">${a.busy_pct} %</span></div></td>
        <td class="text-end">${a.fallbacks}</td></tr>`;
    }).join("");
    document.getElementById("workload-agents").innerHTML = rows;
    document.getElementById("workload-updated").textContent = s.online ? "agent service live" : "agent service not reporting";
  }

  async function load(autoplayNew = false) {
    const r = await api("/api/agent/team?limit=25");
    const newest = r.incidents[0];
    const isNew = newest && (!incidents.length || incidents[0].decision_id !== newest.decision_id);
    incidents = r.incidents;
    renderStats(r.stats, r.provider, r.model);
    document.getElementById("team-updated").textContent = newest ? `latest ${fmt.time(newest.finished_at)}` : "—";
    if (!selected && newest) select(newest.decision_id, true);
    else if (selected) {
      const fresh = incidents.find((d) => d.decision_id === selected.decision_id);
      if (fresh) { selected = fresh; steps = stepsOf(fresh); renderOutcome(fresh); }
      renderList();
      if (autoplayNew && isNew && !playing) select(newest.decision_id, true);
    } else renderList();
  }

  document.addEventListener("DOMContentLoaded", () => {
    drawDiagram();
    document.getElementById("team-play").addEventListener("click", play);
    document.getElementById("team-step").addEventListener("click", stepOnce);
    document.getElementById("team-speed").addEventListener("click", (e) => {
      speed = speed === 1 ? 2 : speed === 2 ? 0.5 : 1;
      e.currentTarget.textContent = `${speed}×`;
    });
    load().catch((e) => { document.getElementById("team-incidents").innerHTML =
      `<div class="list-group-item text-danger">${escapeHtml(e.message)}</div>`; });
    App.on("decisions", () => load(true).catch(() => {}));
    setInterval(() => load().catch(() => {}), 30000);     // outcomes are measured in the background
    loadWorkload().catch(() => {});
    setInterval(() => loadWorkload().catch(() => {}), 10000);
  });
})();

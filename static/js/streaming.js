/* Shared helpers: JSON API, escaping, formatting, Socket.IO live updates, status bar, simulation controls.
   All text coming from the database (alert descriptions, LLM explanations) is escaped before insertion. */
"use strict";

const App = (() => {
  const handlers = {};

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {headers: {"Accept": "application/json"}, ...options});
    let body = null;
    try { body = await response.json(); } catch (e) { body = null; }
    if (!response.ok) {
      const message = (body && (body.error || body.detail)) || `HTTP ${response.status}`;
      if (response.status === 503) banner(`Data unavailable: ${message}. Start PostgreSQL and the workers.`);
      throw new Error(message + (body && body.details ? ": " + body.details.join("; ") : ""));
    }
    banner(null);
    return body;
  }

  function postJson(path, payload) {
    return api(path, {method: "POST", headers: {"Content-Type": "application/json", "Accept": "application/json"},
                      body: JSON.stringify(payload || {})});
  }

  function banner(text) {
    const el = document.getElementById("banner");
    if (!el) return;
    el.textContent = text || "";
    el.classList.toggle("d-none", !text);
  }

  function toast(text, kind = "secondary") {
    const container = document.getElementById("toasts");
    const el = document.createElement("div");
    el.className = `toast align-items-center text-bg-${kind} border-0`;
    el.setAttribute("role", "status");
    el.innerHTML = `<div class="d-flex"><div class="toast-body">${escapeHtml(text)}</div>
      <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button></div>`;
    container.appendChild(el);
    new bootstrap.Toast(el, {delay: 5000}).show();
    el.addEventListener("hidden.bs.toast", () => el.remove());
  }

  const fmt = {
    num: (v, d = 1) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(d),
    time: (v) => v ? String(v).replace("T", " ").slice(0, 16) : "—",
    pct: (v, d = 1) => (v === null || v === undefined) ? "—" : `${Number(v).toFixed(d)} %`,
    label: (v) => String(v ?? "").replaceAll("_", " "),
    /** Simulated clock with the weekday, e.g. "Sat 2026-11-14 11:15 (weekend)": the simulation runs much
        faster than real time, so its day and hour rarely match the real clock. */
    simTime: (v) => {
      if (!v) return "—";
      const text = String(v).replace("T", " ").slice(0, 16);
      const [y, m, d] = text.slice(0, 10).split("-").map(Number);
      const day = new Date(Date.UTC(y, m - 1, d)).getUTCDay();
      if (Number.isNaN(day)) return text;
      return `${["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][day]} ${text}${day === 0 || day === 6 ? " (weekend)" : ""}`;
    },
  };

  function severityBadge(severity) {
    return `<span class="sev-${escapeHtml(severity)}">${escapeHtml(severity)}</span>`;
  }

  function statusBadge(status) {
    return `<span class="status-${escapeHtml(status)}">${escapeHtml(status)}</span>`;
  }

  function on(event, handler) {
    (handlers[event] = handlers[event] || []).push(handler);
  }

  function emitLocal(event, payload) {
    (handlers[event] || []).forEach((h) => { try { h(payload); } catch (e) { console.error(e); } });
  }

  let lastWaiting = -1;                      // -1: first status, no toast for actions already waiting

  function updateStatus(status) {
    if (!status || status.error) {
      banner(status && status.error ? "Data unavailable: database unavailable." : null);
      return;
    }
    const sim = status.simulation;
    const state = sim ? sim.state : "not started";
    const el = document.getElementById("sim-state");
    el.textContent = state;
    el.title = `Simulation: ${state}`;
    el.className = "badge " + ({running: "text-bg-success", paused: "text-bg-warning"}[state] || "text-bg-secondary");
    document.getElementById("sim-time").textContent = fmt.simTime(status.latest_reading);
    const waiting = Number((status.counts || {}).awaiting_approval || 0);
    const badge = document.getElementById("approval-badge");
    if (badge) {
      badge.classList.toggle("d-none", !waiting);
      badge.querySelector("span").textContent = waiting;
      if (waiting > lastWaiting && lastWaiting >= 0) toast(`${waiting} action(s) are waiting for your approval (AI Agent page)`, "warning");
      lastWaiting = waiting;
    }
    const detail = document.getElementById("sim-detail");
    if (detail) {
      // The manager writes a heartbeat every 3 s; an old one means it is not running any more.
      const stale = sim && sim.age_s != null && sim.age_s > 30;
      detail.textContent = !sim ? "start workers.simulation_manager to control the simulation"
        : stale ? `simulation manager not responding (last heartbeat ${Math.round(sim.age_s)} s ago): restart start.ps1 ` +
                  "and check logs/stack/simulation_manager.log"
        : `${sim.ticks} ticks · ${sim.message || ""}`;
      detail.classList.toggle("text-danger", Boolean(stale));
    }
    emitLocal("status", status);
  }

  function connect() {
    if (typeof io === "undefined") { banner("Socket.IO client not loaded (no internet for the CDN?)"); return; }
    const socket = io({transports: ["websocket", "polling"]});
    const dot = document.getElementById("live-indicator");
    socket.on("connect", () => { dot.className = "live-dot online"; });
    socket.on("disconnect", () => { dot.className = "live-dot offline"; });
    socket.on("status", updateStatus);
    ["readings", "alerts", "decisions", "actions"].forEach((name) => socket.on(name, (rows) => emitLocal(name, rows)));
    on("alerts", (rows) => rows.filter((a) => ["high", "critical"].includes(a.severity)).slice(0, 3)
      .forEach((a) => toast(`${a.zone_id || "building"}: ${fmt.label(a.classification || a.alert_type)} (${a.severity})`, "danger")));
    on("decisions", (rows) => rows.slice(0, 2).forEach((d) => toast(`Agent: ${d.zone_id || ""} ${d.likely_cause} — ${d.outcome}`, "primary")));
  }

  // -- simulation controls ---------------------------------------------------------------
  const PARAM_LABELS = {offset_c: "fake offset (°C)", rate_c_per_h: "drift speed (°C per hour)",
                        max_offset_c: "maximum offset (°C)", count: "fake people count", factor: "power multiplier",
                        lag: "replay delay (readings)"};
  function renderParams() {
    const type = document.getElementById("attack-type").value;
    const params = (window.DASHBOARD.attackParameters || {})[type] || {};
    const defaults = {offset_c: 4, rate_c_per_h: 0.5, max_offset_c: 6, count: 25, factor: 3, lag: 288};
    const container = document.getElementById("attack-params");
    container.innerHTML = "";
    const help = document.getElementById("attack-help");
    if (help && typeof Glossary !== "undefined") help.textContent = Glossary.classification(type).plain;
    Object.entries(params).forEach(([name, rule]) => {
      const col = document.createElement("div");
      col.className = "col-6 col-sm-4";
      const id = `param-${name}`;
      let input;
      if (typeof rule[0] === "string") {
        input = `<select class="form-select form-select-sm" id="${id}" data-param="${name}">` +
          rule.map((o) => `<option>${escapeHtml(o)}</option>`).join("") + "</select>";
      } else {
        const step = Number.isInteger(rule[0]) && Number.isInteger(rule[1]) && name !== "factor" ? 1 : 0.05;
        input = `<input class="form-control form-control-sm" type="number" id="${id}" data-param="${name}"
                  min="${rule[0]}" max="${rule[1]}" step="${step}" value="${defaults[name] ?? rule[0]}">`;
      }
      const label = PARAM_LABELS[name] || fmt.label(name);
      col.innerHTML = `<label class="form-label small mb-0" for="${id}">${escapeHtml(label)}</label>${input}`;
      container.appendChild(col);
    });
  }

  function initControls() {
    if (!window.DASHBOARD.controlsEnabled || !document.getElementById("btn-start")) return;
    const send = async (path, payload, label) => {
      try {
        await postJson(path, payload);
        toast(`${label} sent to the simulation manager`, "success");
      } catch (e) { toast(`${label} failed: ${e.message}`, "danger"); }
    };
    document.getElementById("btn-start").addEventListener("click", async () => {
      await send("/api/simulation/start", {}, "Start");
      // Tell the user when the command did not take effect, instead of silently staying paused.
      setTimeout(async () => {
        try {
          const status = await api("/api/status");
          const sim = status.simulation;
          if (sim && sim.state === "running") return;
          const why = !sim ? "the simulation manager is not running"
            : sim.age_s > 30 ? `the simulation manager stopped responding ${Math.round(sim.age_s)} s ago`
            : "the simulation manager did not receive the command (is Kafka running?)";
          toast(`The simulation did not start: ${why}. Check the start.ps1 window and ` +
                "logs/stack/simulation_manager.log, then press Start again.", "danger");
        } catch (e) { /* status unavailable: the banner already says so */ }
      }, 12000);
    });
    document.getElementById("btn-stop").addEventListener("click", () => send("/api/simulation/stop", {}, "Stop"));
    document.getElementById("attack-type").addEventListener("change", renderParams);
    renderParams();
    document.getElementById("attack-form").addEventListener("submit", (event) => {
      event.preventDefault();
      const params = {};
      document.querySelectorAll("#attack-params [data-param]").forEach((el) => {
        params[el.dataset.param] = el.tagName === "SELECT" ? el.value : Number(el.value);
      });
      send("/api/simulation/attack", {
        attack_type: document.getElementById("attack-type").value,
        zone_id: document.getElementById("attack-zone").value,
        duration_min: Number(document.getElementById("attack-duration").value),
        params,
      }, "Attack");
    });
  }

  async function refreshStatus() {
    try { updateStatus(await api("/api/status")); } catch (e) { /* banner already shown */ }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initControls();
    refreshStatus();
    connect();
  });

  return {api, postJson, escapeHtml, fmt, on, toast, severityBadge, statusBadge, banner};
})();

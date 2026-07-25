const API = "";
let accuracyChart, clientSizeChart, epsilonChart;
let currentSessionId = null;
let allSessions = [];

function fmtTime(ts) { return ts ? new Date(ts * 1000).toLocaleString() : "—"; }

function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

async function fetchJSON(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `request failed (${res.status})`);
  return data;
}

// ---------------------------------------------------------------- overview
async function loadOverview() {
  const data = await fetchJSON(`${API}/api/dashboard/overview`);
  const t = data.totals;

  document.getElementById("metric-grid").innerHTML = [
    { label: "training sessions", value: t.sessions, sub: "all time" },
    { label: "total rounds run", value: t.rounds, sub: "across all sessions" },
    { label: "sessions with DP", value: t.dp_sessions, sub: "differential privacy enabled" },
    { label: "latest session", value: data.latest_session ? data.latest_session.dataset : "—", sub: data.latest_session ? `${data.latest_session.num_clients} clients` : "none yet" },
  ].map(c => `<div class="metric-card"><div class="label">${c.label}</div><div class="value">${c.value}</div><div class="sub">${c.sub}</div></div>`).join("");

  const rounds = data.latest_rounds || [];
  const ctx1 = document.getElementById("accuracyChart");
  if (accuracyChart) accuracyChart.destroy();
  accuracyChart = new Chart(ctx1, {
    type: "line",
    data: {
      labels: rounds.map(r => `round ${r.round_num}`),
      datasets: [{ data: rounds.map(r => r.global_accuracy), borderColor: "#0e7c86", backgroundColor: "rgba(14,124,134,0.08)", fill: true, tension: 0.3, pointRadius: 3, borderWidth: 2 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#869295" }, grid: { display: false } },
        y: { min: 0, max: 1, ticks: { color: "#869295", callback: v => `${(v * 100).toFixed(0)}%` }, grid: { color: "rgba(15,23,25,0.05)" } },
      },
    },
  });

  const live = data.latest_session_live;
  const ctx2 = document.getElementById("clientSizeChart");
  if (clientSizeChart) clientSizeChart.destroy();
  clientSizeChart = new Chart(ctx2, {
    type: "bar",
    data: {
      labels: live ? live.client_sizes.map((_, i) => `client ${i + 1}`) : [],
      datasets: [{ data: live ? live.client_sizes : [], backgroundColor: "#6552d0", borderRadius: 4 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#869295" }, grid: { display: false } },
        y: { ticks: { color: "#869295" }, grid: { color: "rgba(15,23,25,0.05)" }, beginAtZero: true },
      },
    },
  });

  const lastRound = rounds[rounds.length - 1];
  document.querySelector("#client-report-table tbody").innerHTML = lastRound ? lastRound.client_reports.map(c => `
    <tr>
      <td>${c.client_id}</td>
      <td>${c.local_samples}</td>
      <td>${(c.local_accuracy * 100).toFixed(1)}%</td>
    </tr>`).join("") : `<tr><td colspan="3" class="muted-note">No rounds run yet.</td></tr>`;
}

// ---------------------------------------------------------------- setup tab
document.getElementById("dp-enabled").addEventListener("change", (e) => {
  document.getElementById("dp-epsilon-row").style.display = e.target.checked ? "block" : "none";
});

async function createSession() {
  const dataset = document.getElementById("dataset-select").value;
  const num_clients = parseInt(document.getElementById("num-clients").value, 10);
  const non_iid = document.getElementById("non-iid").checked;
  const secure_agg_enabled = document.getElementById("secure-agg").checked;
  const dp_enabled = document.getElementById("dp-enabled").checked;
  const dp_epsilon_per_round = parseFloat(document.getElementById("dp-epsilon").value) || 5.0;

  const card = document.getElementById("session-created-card");
  const content = document.getElementById("session-created-content");
  card.style.display = "block";
  content.innerHTML = `<div class="muted-note">Creating session and partitioning data across ${num_clients} clients…</div>`;

  try {
    const result = await fetchJSON(`${API}/api/sessions`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset, num_clients, non_iid, dp_enabled, dp_epsilon_per_round, secure_agg_enabled }),
    });
    content.innerHTML = `
      <div class="badge ok">session created</div>
      <p style="font-size:13px; margin-top:10px;">
        <strong>${result.num_clients}</strong> clients, local dataset sizes: ${result.client_sizes.join(", ")}<br>
        held-out test set: ${result.test_set_size} samples · ${result.n_features} features
      </p>
      <p class="muted-note">Go to the "training &amp; topology" tab to select this session and run rounds.</p>
    `;
    loadSessions();
  } catch (e) {
    content.innerHTML = `<div class="badge warn">Error: ${e.message}</div>`;
  }
}

// ---------------------------------------------------------------- training tab
function renderTopology(numClients, secureAgg, dpEnabled) {
  const width = 640, height = 260;
  const centerX = width / 2, centerY = 60;
  const clientY = 200;
  const spacing = Math.min(90, (width - 80) / Math.max(numClients - 1, 1));
  const startX = centerX - (spacing * (numClients - 1)) / 2;

  let clientNodes = "", lines = "";
  for (let i = 0; i < numClients; i++) {
    const x = startX + i * spacing;
    const lineColor = secureAgg ? "#6552d0" : "#0e7c86";
    lines += `<line x1="${x}" y1="${clientY - 22}" x2="${centerX}" y2="${centerY + 24}" stroke="${lineColor}" stroke-width="1.5" stroke-dasharray="${secureAgg ? "4,3" : "0"}" opacity="0.55"/>`;
    clientNodes += `
      <g>
        <circle cx="${x}" cy="${clientY}" r="20" fill="#eef1f2" stroke="#0e7c86" stroke-width="1.5"/>
        <text x="${x}" y="${clientY + 4}" text-anchor="middle" font-size="10" fill="#10181a" font-family="sans-serif">C${i + 1}</text>
        <text x="${x}" y="${clientY + 36}" text-anchor="middle" font-size="9" fill="#869295" font-family="sans-serif">local data</text>
      </g>`;
  }

  return `
    <svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Diagram of client devices connected to a central coordinator">
      ${lines}
      <circle cx="${centerX}" cy="${centerY}" r="30" fill="#0e7c86" opacity="0.12" stroke="#0e7c86" stroke-width="1.5"/>
      <text x="${centerX}" y="${centerY - 2}" text-anchor="middle" font-size="11" fill="#0e7c86" font-family="sans-serif" font-weight="600">Coordinator</text>
      <text x="${centerX}" y="${centerY + 12}" text-anchor="middle" font-size="9" fill="#0e7c86" font-family="sans-serif">FedAvg</text>
      ${clientNodes}
      <text x="${centerX}" y="${height - 8}" text-anchor="middle" font-size="10" fill="#869295" font-family="sans-serif">
        ${secureAgg ? "dashed lines = masked updates only (secure aggregation)" : "solid lines = model updates (no raw data ever transmitted)"}
        ${dpEnabled ? " · noise added before transmission (differential privacy)" : ""}
      </text>
    </svg>
  `;
}

async function loadSessions() {
  const sessions = await fetchJSON(`${API}/api/sessions`);
  allSessions = sessions;
  const selector = document.getElementById("session-selector");
  selector.innerHTML = `<option value="">— select a session —</option>` +
    sessions.map(s => `<option value="${s.id}">${s.dataset} · ${s.num_clients} clients · ${fmtTime(s.created_at)}</option>`).join("");
}

async function selectSession(sessionId) {
  currentSessionId = sessionId;
  const trainContent = document.getElementById("train-content");
  if (!sessionId) { trainContent.style.display = "none"; return; }
  trainContent.style.display = "block";

  try {
    const detail = await fetchJSON(`${API}/api/sessions/${sessionId}`);
    document.getElementById("topology-svg-wrap").innerHTML = renderTopology(detail.num_clients, detail.secure_agg_enabled, detail.dp_enabled);

    if (detail.dp_enabled) {
      document.getElementById("epsilon-card").style.display = "block";
      const history = await fetchJSON(`${API}/api/sessions/${sessionId}/history`);
      const ctx = document.getElementById("epsilonChart");
      if (epsilonChart) epsilonChart.destroy();
      epsilonChart = new Chart(ctx, {
        type: "line",
        data: {
          labels: history.map(h => `round ${h.round_num}`),
          datasets: [{ data: history.map(h => h.cumulative_epsilon), borderColor: "#b7791a", backgroundColor: "rgba(183,121,26,0.08)", fill: true, tension: 0.2, pointRadius: 3, borderWidth: 2 }],
        },
        options: {
          responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } },
          scales: {
            x: { ticks: { color: "#869295" }, grid: { display: false } },
            y: { ticks: { color: "#869295" }, grid: { color: "rgba(15,23,25,0.05)" }, beginAtZero: true },
          },
        },
      });
    } else {
      document.getElementById("epsilon-card").style.display = "none";
    }
  } catch (e) {
    document.getElementById("topology-svg-wrap").innerHTML = `<div class="badge warn">${e.message}</div>`;
  }
}

async function runRounds() {
  if (!currentSessionId) { alert("Select a session first."); return; }
  const numRounds = parseInt(document.getElementById("num-rounds").value, 10) || 1;
  const resultDiv = document.getElementById("round-result");
  resultDiv.innerHTML = `<div class="muted-note">Running ${numRounds} training round(s) across all clients…</div>`;

  try {
    const result = await fetchJSON(`${API}/api/sessions/${currentSessionId}/run-rounds`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ num_rounds: numRounds }),
    });
    const last = result.results[result.results.length - 1];
    resultDiv.innerHTML = `
      <div class="badge ok">completed ${result.rounds_run} round(s)</div>
      <p style="font-size:13px; margin-top:8px;">
        Global accuracy now: <strong>${(last.global_accuracy * 100).toFixed(1)}%</strong> (round ${last.round_num})
        ${last.cumulative_epsilon !== null ? ` · privacy budget spent: <strong>ε=${last.cumulative_epsilon}</strong>` : ""}
      </p>
    `;
    loadOverview();
    selectSession(currentSessionId);
  } catch (e) {
    resultDiv.innerHTML = `<div class="badge warn">Error: ${e.message}</div>`;
  }
}

// ---------------------------------------------------------------- health + wiring
async function checkHealth() {
  const pill = document.getElementById("live-status");
  try {
    await fetchJSON(`${API}/`);
    pill.className = "status-pill up";
    pill.innerHTML = `<i class="ti ti-circle-filled"></i> coordinator live`;
  } catch {
    pill.className = "status-pill down";
    pill.innerHTML = `<i class="ti ti-circle-filled"></i> backend unreachable`;
  }
}

async function refreshAll() {
  await checkHealth();
  await loadOverview();
  await loadSessions();
}

document.getElementById("refresh-btn").addEventListener("click", refreshAll);
document.getElementById("create-session-btn").addEventListener("click", createSession);
document.getElementById("session-selector").addEventListener("change", (e) => selectSession(e.target.value));
document.getElementById("run-rounds-btn").addEventListener("click", runRounds);

initTabs();
refreshAll();
setInterval(loadOverview, 10000);

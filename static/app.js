const STEPS = [
  ["gather", "Gather data", "Prices, financials, news"],
  ["validate", "Validate data", "Completeness checks"],
  ["kpis", "Extract KPIs", "Ratios and margin trend"],
  ["benchmark", "Benchmark peers", "Compare competitors"],
  ["sentiment", "Analyse sentiment", "News scored by LLM"],
  ["risk", "Trend and risk", "Indicators and projection"],
  ["report", "Write report", "Recommendation by LLM"],
];
const $ = id => document.getElementById(id);
const charts = {};
const fmt = (v, d = 2) => v == null ? "n/a" : Math.abs(v) >= 1e9 ? (v / 1e9).toFixed(1) + "B" : Number(v).toLocaleString(undefined, {maximumFractionDigits: d});
const cls = v => v == null ? "" : v >= 0 ? "pos" : "neg";

function drawSteps(state = {}) {
  $("steps").innerHTML = STEPS.map(([k, t, s]) => `<li class="${state[k] || ""}">${t}<small>${s}</small></li>`).join("");
}
function chart(id, cfg) { charts[id]?.destroy(); charts[id] = new Chart($(id), cfg); }
function fail(msg) { $("alert").textContent = msg; $("alert").classList.remove("d-none"); }

async function call(name, body) {
  const r = await fetch(`/api/step/${name}`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const d = await r.json();
  if (!r.ok) throw new Error(d.error || "Request failed");
  return d;
}

$("form").addEventListener("submit", async e => {
  e.preventDefault();
  $("alert").classList.add("d-none"); $("dash").classList.add("d-none"); $("empty").classList.add("d-none");
  $("go").disabled = true;
  const state = {}, R = {}; let run_id;
  drawSteps(state);
  try {
    for (const [k] of STEPS) {
      state[k] = "run"; drawSteps(state);
      try {
        R[k] = await call(k, k === "gather" ? {ticker: $("ticker").value, peers: $("peers").value} : {run_id});
      } catch (err) { state[k] = "fail"; drawSteps(state); throw err; }
      run_id = R[k].run_id; state[k] = "done"; drawSteps(state);
    }
    render(R);
  } catch (err) { fail(err.message); }
  $("go").disabled = false;
});

function render(R) {
  const g = R.gather, rep = R.report, rk = R.risk, k = R.kpis.kpis;
  $("dash").classList.remove("d-none");
  $("rec").className = "rec mb-4 " + rep.recommendation;
  $("rec").innerHTML = `<div class="text-secondary small">${g.name} (${g.sector})</div>
    <div class="verdict">${rep.recommendation} <span class="fs-6 text-secondary">confidence ${rep.confidence}%</span></div>
    <p class="fw-semibold mb-2">${rep.headline}</p><p>${rep.summary}</p>
    <div class="row"><div class="col-md-6"><strong>Strengths</strong><ul>${(rep.strengths || []).map(x => `<li>${x}</li>`).join("")}</ul></div>
    <div class="col-md-6"><strong>Risks</strong><ul>${(rep.risks || []).map(x => `<li>${x}</li>`).join("")}</ul></div></div>
    <strong>Suggested actions</strong><ul>${(rep.actions || []).map(x => `<li>${x}</li>`).join("")}</ul>
    <p class="mb-0"><strong>Outlook.</strong> ${rep.outlook}</p>`;
  $("model").textContent = rep.model;
  const tiles = [["Price", `${fmt(g.price)} ${g.currency}`], ["30-day projection", `<span class="${cls(rk.forecast_30d_pct)}">${fmt(rk.forecast_30d_pct)}%</span>`],
    ["Trend", rk.trend], ["Margin trend", R.kpis.margin_trend], ["Data quality", R.validate.quality + "%"]];
  $("tiles").innerHTML = tiles.map(([l, v]) => `<div class="col-6 col-md"><div class="tile"><b>${v}</b><span>${l}</span></div></div>`).join("");

  const dates = rk.dates.concat(rk.fdates), pad = n => Array(n).fill(null);
  chart("priceChart", {type: "line", data: {labels: dates, datasets: [
    {label: "Close", data: rk.close.concat(pad(30)), borderColor: "#14213d", pointRadius: 0, borderWidth: 1.5},
    {label: "50-day average", data: rk.sma50_series.concat(pad(30)), borderColor: "#b7791f", pointRadius: 0, borderWidth: 1},
    {label: "Projection", data: pad(rk.close.length).concat(rk.forecast), borderColor: "#0f766e", borderDash: [5, 4], pointRadius: 0},
    {label: "Range high", data: pad(rk.close.length).concat(rk.f_high), borderColor: "#9bd3cc", pointRadius: 0, borderWidth: 1},
    {label: "Range low", data: pad(rk.close.length).concat(rk.f_low), borderColor: "#9bd3cc", pointRadius: 0, borderWidth: 1}]},
    options: {interaction: {mode: "index", intersect: false}, scales: {x: {ticks: {maxTicksLimit: 8}}}}});

  const m = R.kpis.margins;
  chart("marginChart", {type: "line", data: {labels: m.map(x => x.q), datasets: [
    {label: "Operating %", data: m.map(x => x.operating), borderColor: "#14213d", tension: .2},
    {label: "Gross %", data: m.map(x => x.gross), borderColor: "#0f766e", tension: .2}]}});

  const rows = R.benchmark.rows;
  chart("peerChart", {type: "bar", data: {labels: rows.map(r => r.ticker), datasets: [
    {label: "Operating margin %", data: rows.map(r => r.op_margin), backgroundColor: "#14213d"},
    {label: "ROE %", data: rows.map(r => r.roe), backgroundColor: "#0f766e"},
    {label: "1-year return %", data: rows.map(r => r.ret_1y), backgroundColor: "#b7791f"}]}});

  $("risk").innerHTML = `<div class="small">Risk score ${rk.risk_score} of 100</div><div class="gauge"><i style="left:calc(${rk.risk_score}% - 2px)"></i></div>
    <p class="small mb-2">Volatility ${fmt(rk.volatility)}% &nbsp; Max drawdown ${fmt(rk.max_drawdown)}% &nbsp; RSI ${fmt(rk.rsi, 0)}</p>
    ${rk.flags.length ? rk.flags.map(f => `<span class="flag">${f}</span>`).join("") : '<span class="flag ok">No major risk flags</span>'}`;

  const s = R.sentiment;
  $("sent").innerHTML = `<p><strong>${s.label}</strong> (${s.score}) ${(s.themes || []).map(t => `<span class="flag ok">${t}</span>`).join("")}</p>
    <ul class="list-unstyled small mb-0">${s.items.map(i => `<li class="mb-1"><span class="${cls(i.score)} fw-semibold">${i.score > 0 ? "+" : ""}${i.score}</span> ${i.title} <span class="text-secondary">${i.publisher}</span></li>`).join("") || "No headlines found."}</ul>`;

  const med = R.benchmark.peer_median;
  $("kpiTable").innerHTML = "<thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>" +
    Object.entries(k).map(([a, b]) => `<tr><td>${a}</td><td>${fmt(b)}</td></tr>`).join("") +
    `<tr class="table-light"><td>Peer median: P/E, op. margin %, ROE %, growth %</td><td>${["pe", "op_margin", "roe", "rev_growth"].map(x => fmt(med[x])).join(" / ")}</td></tr></tbody>`;
  $("checks").innerHTML = R.validate.checks.map(c => `<span class="flag ${c.ok ? "ok" : ""}">${c.ok ? "Pass" : "Missing"}: ${c.check}</span>`).join("");
}
drawSteps();

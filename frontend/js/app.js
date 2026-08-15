/**
 * Simple prediction page.
 * Why: a non-specialist enters assets, debts, sales and profit.
 * The API converts those into ratios and scores the saved model.
 */
function apiBase() {
  const port = window.location.port;
  if (window.location.protocol === "file:" || (port && port !== "8000")) {
    return "http://127.0.0.1:8000";
  }
  return "";
}

const API = apiBase();
const form = document.getElementById("form");
const factorsEl = document.getElementById("factors");
const resultEl = document.getElementById("result");
const statusEl = document.getElementById("status");
const errorEl = document.getElementById("error");

let fieldNames = [];
let samples = {};

function fieldHtml(field) {
  return `
    <label>
      <strong>${field.label}</strong>
      <span>${field.hint}</span>
      <span class="where">${field.where}</span>
      <input type="number" step="any" name="${field.name}" placeholder="Leave blank if unknown" />
    </label>`;
}

async function boot() {
  const spec = await (await fetch(`${API}/statement-fields`)).json();
  const fields = spec.fields;
  fieldNames = fields.map((item) => item.name);
  document.getElementById("core-fields").innerHTML = fields
    .filter((item) => item.group === "core")
    .map(fieldHtml)
    .join("");
  document.getElementById("extra-fields").innerHTML = fields
    .filter((item) => item.group === "extra")
    .map(fieldHtml)
    .join("");

  try {
    samples = await (await fetch(`${API}/samples`)).json();
  } catch (err) {
    document.getElementById("example-note").textContent =
      "Examples appear after the model has been trained.";
  }
}

function fill(values) {
  fieldNames.forEach((name) => {
    const input = form.elements[name];
    if (!input) return;
    const value = values ? values[name] : null;
    input.value = value === null || value === undefined ? "" : value;
  });
}

function readForm() {
  const payload = {};
  fieldNames.forEach((name) => {
    const raw = form.elements[name] ? form.elements[name].value : "";
    payload[name] = raw === "" ? null : Number(raw);
  });
  return payload;
}

function renderResult(data) {
  resultEl.hidden = false;
  statusEl.textContent = data.note || "Estimate ready.";
  const pct = Math.round(data.probability * 1000) / 10;
  document.getElementById("prob").textContent = `${pct}%`;
  document.getElementById("gauge-bar").style.width = `${Math.min(pct, 100)}%`;
  const pill = document.getElementById("risk-pill");
  pill.textContent = data.risk_level === "High" ? "HIGHER RISK" : "LOWER RISK";
  pill.className = "risk-pill " + (data.risk_level === "High" ? "high" : "low");
  document.getElementById("compute-note").textContent = data.note || "";

  factorsEl.innerHTML = data.top_factors
    .map((item) => {
      const cls = item.direction === "increases_risk" ? "up" : "down";
      const verb =
        item.direction === "increases_risk"
          ? "This made the risk look higher"
          : "This made the risk look lower";
      const title = item.summary || item.plain || item.formula;
      return `<div class="factor">
        <div>
          <strong>${title}</strong>
          <div class="muted">${item.plain || item.formula}</div>
        </div>
        <div class="${cls}">${verb}</div>
      </div>`;
    })
    .join("");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorEl.textContent = "";
  const btn = document.getElementById("predict-btn");
  btn.disabled = true;
  statusEl.textContent = "Checking…";
  try {
    const response = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readForm()),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail ? JSON.stringify(data.detail) : response.statusText);
    }
    renderResult(data);
  } catch (err) {
    resultEl.hidden = true;
    errorEl.textContent = String(err.message || err);
    statusEl.textContent = "Check failed.";
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("load-low").addEventListener("click", () => {
  if (samples.low_risk_example && samples.low_risk_example.statement) {
    fill(samples.low_risk_example.statement);
    document.getElementById("example-note").textContent =
      "Example rebuilt from a real healthier company in the test set.";
  }
});
document.getElementById("load-high").addEventListener("click", () => {
  if (samples.high_risk_example && samples.high_risk_example.statement) {
    fill(samples.high_risk_example.statement);
    document.getElementById("example-note").textContent =
      "Example rebuilt from a real weaker company in the test set.";
  }
});
document.getElementById("clear").addEventListener("click", () => {
  fill({});
  document.getElementById("example-note").textContent =
    "Use the same currency in every box.";
});

boot().catch((err) => {
  errorEl.textContent = "Could not load the form. Is the API running?\n" + err;
});

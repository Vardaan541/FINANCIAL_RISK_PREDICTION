/** Performance page: read metrics JSON produced by training (no invented numbers). */
function apiBase() {
  const port = window.location.port;
  if (window.location.protocol === "file:" || (port && port !== "8000")) {
    return "http://127.0.0.1:8000";
  }
  return "";
}

const API = apiBase();

function fmt(value) {
  return Number(value).toFixed(3);
}

function metricCard(label, value) {
  return `<div class="metric"><div class="k">${label}</div><div class="v">${value}</div></div>`;
}

async function boot() {
  const payload = await (await fetch(`${API}/metrics`)).json();
  const winner = payload.selected_model;
  const test = payload.test[winner];
  document.getElementById("test-metrics").innerHTML = [
    metricCard("Final model", winner),
    metricCard("Accuracy", fmt(test.accuracy)),
    metricCard("Precision", fmt(test.precision)),
    metricCard("Recall", fmt(test.recall)),
    metricCard("F1", fmt(test.f1)),
    metricCard("ROC-AUC", fmt(test.roc_auc)),
    metricCard("PR-AUC", fmt(test.pr_auc)),
    metricCard("Threshold", fmt(test.threshold)),
  ].join("");

  const names = Object.keys(payload.validation);
  const header = `<tr><th>Model</th><th>Split</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>PR-AUC</th></tr>`;
  const valRows = names.map((name) => {
    const m = payload.validation[name];
    const mark = name === winner ? " (selected)" : "";
    return `<tr>
      <td>${name}${mark}</td><td>validation</td>
      <td>${fmt(m.accuracy)}</td><td>${fmt(m.precision)}</td><td>${fmt(m.recall)}</td>
      <td>${fmt(m.f1)}</td><td>${fmt(m.roc_auc)}</td><td>${fmt(m.pr_auc)}</td>
    </tr>`;
  });
  const testRow = `<tr>
    <td>${winner}</td><td>test</td>
    <td>${fmt(test.accuracy)}</td><td>${fmt(test.precision)}</td><td>${fmt(test.recall)}</td>
    <td>${fmt(test.f1)}</td><td>${fmt(test.roc_auc)}</td><td>${fmt(test.pr_auc)}</td>
  </tr>`;
  document.getElementById("comparison").innerHTML = header + valRows.join("") + testRow;

  const shap = await (await fetch(`${API}/shap-global`)).json();
  const top = shap.features.slice(0, 15);
  document.getElementById("shap-table").innerHTML =
    `<tr><th>Feature</th><th>Formula</th><th>Mean |SHAP|</th></tr>` +
    top
      .map(
        (item) =>
          `<tr><td>${item.feature}</td><td>${item.formula}</td><td>${item.mean_abs_shap.toFixed(4)}</td></tr>`
      )
      .join("");
}

boot().catch((err) => {
  document.getElementById("test-metrics").innerHTML =
    `<p class="error">Could not load metrics. Train first with python -m src.train, then start the API.\n${err}</p>`;
});

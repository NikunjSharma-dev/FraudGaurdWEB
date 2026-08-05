/* FraudGuard browser bootstrap: static assets -> Pyodide FS -> direct Python calls. */
let pyodide;
let pendingTransactionId = null;
const serverLines = [];

const $ = (selector) => document.querySelector(selector);
const currency = new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 0 });

function setLoading(stage, percent) {
  $("#loading-stage").textContent = stage;
  $("#loading-progress").style.width = `${percent}%`;
}

function showFatal(error) {
  const message = error?.stack || error?.message || String(error);
  $("#loading-stage").textContent = "FraudGuard could not start";
  $("#loading-error").textContent = message;
  $("#loading-error").classList.remove("hidden");
  $("#loading-progress").style.background = "var(--red)";
}

function toast(message, error = false) {
  const node = $("#toast");
  node.textContent = message;
  node.className = `toast show${error ? " error" : ""}`;
  window.clearTimeout(toast.timer);
  toast.timer = window.setTimeout(() => { node.className = "toast"; }, 3500);
}

async function fetchAsset(path, binary = false) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Failed to fetch ${path}: HTTP ${response.status}`);
  return binary ? new Uint8Array(await response.arrayBuffer()) : response.text();
}

async function stageFiles() {
  pyodide.FS.mkdirTree("/py");
  pyodide.FS.mkdirTree("/models");
  pyodide.FS.mkdirTree("/data");

  const pythonFiles = ["memory_store.py", "predict.py", "fraud_service.py", "ledger.py", "api.py"];
  const modelFiles = ["scaler.pkl", "isolation_forest.pkl", "xgboost_classifier.pkl", "feature_columns.pkl"];

  const pythonSources = await Promise.all(pythonFiles.map((name) => fetchAsset(`py/${name}`)));
  pythonFiles.forEach((name, index) => pyodide.FS.writeFile(`/py/${name}`, pythonSources[index]));
  setLoading("Python services staged", 63);

  const modelBuffers = await Promise.all(modelFiles.map((name) => fetchAsset(`models/${name}`, true)));
  modelFiles.forEach((name, index) => pyodide.FS.writeFile(`/models/${name}`, modelBuffers[index]));
  setLoading("Model artifacts staged", 76);

  const csv = await fetchAsset("data/engineered_data.csv", true);
  pyodide.FS.writeFile("/data/engineered_data.csv", csv);
  setLoading("Retraining fallback data staged", 82);
}

let apiChain = Promise.resolve();

function callApi(functionName, args = {}) {
  // Serialized: overlapping calls would clobber the shared payload global.
  const task = async () => {
    pyodide.globals.set("_fraudguard_payload", JSON.stringify(args));
    try {
      const result = await pyodide.runPythonAsync(`
import json, api
json.dumps(await api.${functionName}(**json.loads(_fraudguard_payload)))
`);
      return JSON.parse(result);
    } finally {
      pyodide.globals.delete("_fraudguard_payload");
    }
  };
  const p = apiChain.then(task, task);
  apiChain = p.then(() => {}, () => {});
  return p;
}

function appendServerLog(lines) {
  if (!lines?.length) return;
  const timestamp = new Date().toLocaleTimeString([], { hour12: false });
  lines.forEach((line) => serverLines.unshift(`[${timestamp}] ${line}`));
  serverLines.splice(40);
  $("#server-log").textContent = serverLines.join("\n");
}

function statusSlug(status = "neutral") {
  return status.toLowerCase().replaceAll(" ", "-");
}

function riskColor(risk) {
  if (risk < .6) return "var(--green)";
  if (risk <= .85) return "var(--amber)";
  return "var(--red)";
}

function riskMeter(risk, extraClass = "") {
  const score = Math.max(0, Math.min(Number(risk) || 0, 1));
  return `<span class="risk-display ${extraClass}" style="--risk-color:${riskColor(score)}">
    <span class="risk-track" aria-hidden="true"><span class="risk-fill" style="width:${score * 100}%"></span></span>
    <span>${score.toFixed(4)}</span>
  </span>`;
}

function featureLabel(name) {
  const labels = {
    amount: "Transaction amount",
    geo_velocity: "Geo velocity",
    tx_count_10m: "Recent transaction count",
    hour_of_day: "Time of day",
    is_weekend: "Weekend activity",
    amount_z_score: "Amount deviation",
    time_since_last_tx: "Time since last transaction",
  };
  return labels[name] || String(name).replaceAll("_", " ").replace(/\b\w/g, (char) => char.toUpperCase());
}

function renderDecision(result) {
  $("#result-empty").classList.add("hidden");
  $("#result-content").classList.remove("hidden");
  const status = result.status || "Error";
  const chip = $("#decision-status");
  chip.textContent = status;
  chip.className = `status-pill ${statusSlug(status)}`;
  $("#decision-message").textContent = result.message || "Decision complete.";

  const risk = Number(result.risk_score || 0);
  $("#result-risk").innerHTML = riskMeter(risk);
  $("#result-xgb").textContent = result.xgb_probability == null ? "—" : Number(result.xgb_probability).toFixed(4);
  $("#result-iso").textContent = result.iso_anomaly == null ? "—" : (result.iso_anomaly === -1 ? "−1 anomaly" : "+1 normal");

  const entries = Object.entries(result.explanation || {})
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 5);
  const max = Math.max(...entries.map(([, value]) => Math.abs(value)), .00001);
  $("#shap-bars").innerHTML = entries.length ? entries.map(([name, value]) => `
    <div class="shap-row">
      <span class="shap-name" title="${escapeHtml(featureLabel(name))}">${escapeHtml(featureLabel(name))}</span>
      <div class="shap-track"><div class="shap-fill ${value >= 0 ? "up" : "down"}" style="width:${Math.max(3, Math.abs(value) / max * 100)}%"></div></div>
      <span class="shap-value">${value >= 0 ? "+" : ""}${Number(value).toFixed(4)}</span>
    </div>`).join("") : '<p class="empty-state">No model signals for this ledger decision.</p>';

  if (status === "Awaiting Verification") {
    pendingTransactionId = result.transaction_id;
    $("#otp-form").classList.remove("hidden");
    $("#otp-transaction").textContent = `TX ${result.transaction_id.slice(0, 8)}`;
  } else {
    pendingTransactionId = null;
    $("#otp-form").classList.add("hidden");
  }
  appendServerLog(result.server_log);
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>'"]/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;"
  })[char]);
}

function renderSummary(summary) {
  $("#metric-total").textContent = summary.total_transactions;
  $("#metric-approved").textContent = summary.approved;
  $("#metric-declined").textContent = summary.declined;
  $("#metric-awaiting").textContent = summary.awaiting;
  $("#metric-fraud-rate").textContent = `${Number(summary.fraud_rate).toFixed(2)}%`;
  $("#metric-volume").textContent = currency.format(summary.total_volume);
  $("#metric-awaiting").classList.toggle("alert-amber", Number(summary.awaiting) > 0);
  $("#metric-fraud-rate").classList.toggle("alert-red", Number(summary.fraud_rate) > 0);

  const rows = summary.transactions || [];
  $("#transactions-body").innerHTML = rows.length ? rows.map((tx) => `
    <tr>
      <td>${new Date(tx.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</td>
      <td><span class="mono">${escapeHtml(tx.id.slice(0, 8))}</span></td>
      <td>${escapeHtml(tx.account_id)}</td>
      <td class="amount-cell">${currency.format(tx.amount)}</td>
      <td>${riskMeter(tx.risk_score, "table-risk")}</td>
      <td><span class="status-pill ${statusSlug(tx.status)}">${escapeHtml(tx.status)}</span></td>
    </tr>`).join("") : '<tr><td colspan="6" class="empty-cell">No transactions yet</td></tr>';
}

function renderAudit(rows) {
  $("#audit-log").innerHTML = rows.length ? rows.map((event) => `
    <div class="audit-item">
      <strong>${escapeHtml(event.event_type)}</strong>
      <p><span class="audit-reference">${escapeHtml(event.transaction_id.slice(0, 8))}</span> · ${escapeHtml(event.notes || `${event.old_status || "—"} → ${event.new_status || "—"}`)}</p>
      <time>${new Date(event.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</time>
    </div>`).join("") : '<p class="empty-state">No audit events yet.</p>';
}

function renderAccounts(accounts, selectedId = null) {
  const selector = $("#account");
  const previous = selectedId || selector.value;
  selector.innerHTML = accounts.map((account) => `
    <option value="${escapeHtml(account.account_id)}">
      ${escapeHtml(account.full_name || account.owner_name)} · ${escapeHtml(account.status)} · ${currency.format(account.daily_limit)} limit
    </option>`).join("");
  if (accounts.some((account) => account.account_id === previous)) selector.value = previous;
  else if (accounts.some((account) => account.account_id === "ACC10294")) selector.value = "ACC10294";
}

async function refreshDashboard() {
  const summary = await callApi("ledger_summary");
  renderSummary(summary);
  const audit = await callApi("get_audit_log", { limit: 50 });
  renderAudit(audit);
}

function coordinates() {
  const choice = $("#location").value;
  if (choice === "custom") return [Number($("#latitude").value), Number($("#longitude").value)];
  return choice.split(",").map(Number);
}

function setBusy(button, busy, label) {
  if (!button.dataset.label) button.dataset.label = button.innerHTML;
  button.disabled = busy;
  button.innerHTML = busy ? label : button.dataset.label;
}

function wireUi() {
  $("#location").addEventListener("change", (event) => {
    $("#custom-coordinates").classList.toggle("hidden", event.target.value !== "custom");
  });

  $("#transaction-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = $("#submit-button");
    setBusy(button, true, "Scoring…");
    try {
      const [lat, lon] = coordinates();
      const result = await callApi("submit_transaction", {
        account_id: $("#account").value,
        amount: Number($("#amount").value), lat, lon,
      });
      renderDecision(result);
      await refreshDashboard();
    } catch (error) {
      toast(error.message || String(error), true);
    } finally {
      setBusy(button, false);
    }
  });

  $("#otp-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.submitter;
    setBusy(button, true, "Verifying…");
    try {
      const result = await callApi("verify_otp", {
        transaction_id: pendingTransactionId, otp: $("#otp-input").value,
      });
      renderDecision(result);
      $("#otp-input").value = "";
      await refreshDashboard();
    } catch (error) { toast(error.message || String(error), true); }
    finally { setBusy(button, false); }
  });

  $("#resend-button").addEventListener("click", async () => {
    const button = $("#resend-button");
    setBusy(button, true, "Sending…");
    try {
      const result = await callApi("resend_otp", { transaction_id: pendingTransactionId });
      appendServerLog(result.server_log);
      toast(result.message, result.status !== "Success");
    } catch (error) { toast(error.message || String(error), true); }
    finally { setBusy(button, false); }
  });

  $("#refresh-button").addEventListener("click", () => refreshDashboard().catch((error) => toast(error.message, true)));

  $("#account-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.submitter;
    setBusy(button, true, "Provisioning…");
    try {
      const result = await callApi("create_account", {
        full_name: $("#new-name").value, email: $("#new-email").value,
        phone: $("#new-phone").value, kyc_document: $("#new-kyc").value,
      });
      $("#account-message").textContent = result.message;
      if (result.status === "Success") {
        renderAccounts(await callApi("list_accounts"), result.account_id);
        event.target.reset();
      }
    } catch (error) { toast(error.message || String(error), true); }
    finally { setBusy(button, false); }
  });

  $("#burst-button").addEventListener("click", async () => {
    const button = $("#burst-button");
    setBusy(button, true, "Running real transactions…");
    const burst = [
      [2000, 19.0760, 72.8777],
      [80000, 51.5074, -0.1278],
      [140000, 35.6762, 139.6503],
      [190000, -33.8688, 151.2093],
      [240000, 40.7128, -74.0060],
    ];
    try {
      let last;
      for (const [amount, lat, lon] of burst) {
        last = await callApi("submit_transaction", { account_id: "ACC40772", amount, lat, lon });
        if (last.status === "Awaiting Verification") break;
      }
      renderDecision(last);
      await refreshDashboard();
      toast("Fraud burst passed through the real feature and model pipeline.");
    } catch (error) { toast(error.message || String(error), true); }
    finally { setBusy(button, false); }
  });
}

async function bootstrap() {
  try {
    setLoading("Loading Pyodide 0.26.2", 8);
    pyodide = await loadPyodide({ indexURL: "https://cdn.jsdelivr.net/pyodide/v0.26.2/full/" });
    setLoading("Python runtime ready", 24);

    setLoading("Loading NumPy, pandas, scikit-learn, XGBoost, and joblib", 34);
    await pyodide.loadPackage(["numpy", "pandas", "scikit-learn", "xgboost", "joblib", "sqlite3"]);
    setLoading("Scientific packages ready", 56);

    await stageFiles();
    pyodide.runPython("import sys\nsys.path.insert(0, '/py')");
    setLoading("Loading fraud ensemble (or retraining fallback)", 88);
    const raw = await pyodide.runPythonAsync("import json, api\njson.dumps(api.initialize())");
    const initialized = JSON.parse(raw);

    $("#engine-state").classList.add("ready");
    $("#engine-state span:last-child").textContent = "Engine ready";
    $("#model-badge").textContent = initialized.model_source === "loaded"
      ? "models: loaded from artifacts"
      : "models: retrained in-browser";
    if (initialized.load_error) appendServerLog([`Artifact load failed; retrained in-browser: ${initialized.load_error}`]);
    else appendServerLog(["Model artifacts loaded; risk engine ready."]);
    renderAccounts(initialized.accounts);
    wireUi();
    await refreshDashboard();

    setLoading("FraudGuard ready", 100);
    window.setTimeout(() => $("#loading-screen").classList.add("done"), 350);
  } catch (error) {
    console.error(error);
    showFatal(error);
  }
}

window.addEventListener("DOMContentLoaded", bootstrap);

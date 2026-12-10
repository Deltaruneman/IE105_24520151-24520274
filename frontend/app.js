const state = {
  metrics: null,
  presets: [],
  charts: { metrics: null, time: null },
};

const STATUS_LABELS = {
  pending: { text: "Chờ rà soát", cls: "badge-warn" },
  confirmed_fraud: { text: "Xác nhận bất thường", cls: "badge-danger" },
  false_positive: { text: "Cảnh báo giả", cls: "badge-ok" },
  escalated_str: { text: "Chuyển báo cáo STR", cls: "badge-info" },
};

function fmtNum(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function fmtMoney(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toLocaleString("vi-VN");
}

function triStateBadge(val, trueLabel = "Có dấu hiệu", falseLabel = "Không") {
  if (val === null || val === undefined) {
    return `<span class="badge badge-na">Thiếu dữ liệu (NA)</span>`;
  }
  return val
    ? `<span class="badge badge-danger">${trueLabel}</span>`
    : `<span class="badge badge-ok">${falseLabel}</span>`;
}

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) detail = err.detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabId);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("hidden", panel.id !== `tab-${tabId}`);
  });
  if (tabId === "queue") {
    loadQueue();
  }
}

async function refreshHealth() {
  try {
    const h = await apiFetch("/api/health");
    const hb = document.getElementById("health-badge");
    const missingAlert = document.getElementById("missing-model-alert");
    if (h.model_ready) {
      hb.className = "badge badge-ok";
      hb.textContent = `Model sẵn sàng: ${h.selected_model}`;
      missingAlert.classList.add("hidden");
    } else {
      hb.className = "badge badge-danger";
      hb.textContent = "Chưa có models.joblib";
      missingAlert.classList.remove("hidden");
    }
    document.getElementById("legal-badge").textContent = `Quy tắc: ${h.legal_as_of || "2026-11-24"}`;
    updateStorageStats(h.storage_stats);
  } catch (err) {
    const hb = document.getElementById("health-badge");
    hb.className = "badge badge-danger";
    hb.textContent = "Mất kết nối API";
  }
}

function updateStorageStats(stats) {
  if (!stats) return;
  document.getElementById("state-badge").textContent =
    `State: ${stats.tx_events} tx (${stats.tracked_accounts} TK) · Queue: ${stats.queue_pending}/${stats.queue_total}`;
  document.getElementById("queue-tab-count").textContent = stats.queue_pending;
}

async function loadMetrics() {
  try {
    const m = await apiFetch("/api/metrics");
    state.metrics = m;
    renderOverview(m);
  } catch (_) {
    // Missing metrics handled by health banner
  }
}

function renderOverview(m) {
  document.getElementById("kpi-best-model").textContent = m.model;
  document.getElementById("kpi-best-threshold").textContent = `Ngưỡng Val F2: ${fmtNum(m.threshold, 5)}`;
  document.getElementById("kpi-test-ap").textContent = fmtNum(m.test_average_precision, 4);
  document.getElementById("kpi-test-prevalence").textContent =
    `Tỷ lệ fraud test: ${(m.test_prevalence * 100).toFixed(3)}% (${m.test_rows.toLocaleString("vi-VN")} dòng)`;
  document.getElementById("kpi-test-f2").textContent = fmtNum(m.test_f2, 4);
  document.getElementById("kpi-test-recall").textContent =
    `Precision ${fmtNum(m.test_precision, 3)} · Recall ${fmtNum(m.test_recall, 3)}`;
  document.getElementById("kpi-anomaly-model").textContent = m.anomaly_model;
  document.getElementById("kpi-combined-rate").textContent =
    `Hàng đợi tổng hợp test: ${(m.combined_test_alert_rate * 100).toFixed(2)}%`;
  document.getElementById("dataset-desc").textContent = m.dataset || "";

  const rows = m.comparison || [];
  const tbody = document.getElementById("comparison-tbody");
  tbody.innerHTML = rows
    .map((r) => {
      const isSelected = r.name === m.model || r.name === m.anomaly_model;
      return `
      <tr class="${isSelected ? "bg-blue-50/50 font-medium" : "hover:bg-slate-50"}">
        <td class="py-2 px-2.5 text-slate-900">
          ${escapeHtml(r.name)}
          ${r.name === m.model ? '<span class="ml-1 badge badge-info">Supervised</span>' : ""}
          ${r.name === m.anomaly_model ? '<span class="ml-1 badge badge-warn">Anomaly</span>' : ""}
        </td>
        <td class="py-2 px-2.5">${escapeHtml(r.group)}</td>
        <td class="py-2 px-2.5">${fmtNum(r.validation_ap, 4)}</td>
        <td class="py-2 px-2.5">${fmtNum(r.validation_f2, 4)}</td>
        <td class="py-2 px-2.5 font-semibold text-blue-700">${fmtNum(r.test_average_precision, 4)}</td>
        <td class="py-2 px-2.5">${fmtNum(r.test_roc_auc, 4)}</td>
        <td class="py-2 px-2.5">${fmtNum(r.test_precision, 4)}</td>
        <td class="py-2 px-2.5">${fmtNum(r.test_recall, 4)}</td>
        <td class="py-2 px-2.5">${fmtNum(r.test_f2, 4)}</td>
        <td class="py-2 px-2.5">${(r.test_alert_rate * 100).toFixed(2)}%</td>
        <td class="py-2 px-2.5">${r.tp} / ${r.fp} / ${r.fn}</td>
        <td class="py-2 px-2.5">${fmtNum(r.fit_seconds, 2)}s</td>
      </tr>`;
    })
    .join("");

  renderCharts(rows);
}

function renderCharts(rows) {
  if (!window.Chart || !rows.length) return;
  const labels = rows.map((r) => r.name);

  if (state.charts.metrics) state.charts.metrics.destroy();
  state.charts.metrics = new Chart(document.getElementById("chart-metrics"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "Test AP", data: rows.map((r) => r.test_average_precision), backgroundColor: "#2563eb" },
        { label: "Test F2", data: rows.map((r) => r.test_f2), backgroundColor: "#16a34a" },
        { label: "Recall", data: rows.map((r) => r.test_recall), backgroundColor: "#f59e0b" },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { beginAtZero: true, max: 1 } },
    },
  });

  if (state.charts.time) state.charts.time.destroy();
  state.charts.time = new Chart(document.getElementById("chart-time"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Fit (giây)",
          data: rows.map((r) => r.fit_seconds),
          backgroundColor: rows.map((r) => (r.group === "supervised" ? "#2563eb" : "#ea580c")),
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
    },
  });
}

async function loadPresets() {
  try {
    const data = await apiFetch("/api/presets");
    state.presets = data.presets || [];
    const wrap = document.getElementById("preset-buttons");
    wrap.innerHTML = state.presets
      .map(
        (p) => `
      <button type="button" data-preset="${escapeHtml(p.id)}"
        title="${escapeHtml(p.description)}"
        class="px-3 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-xs font-medium text-slate-700 transition">
        ${escapeHtml(p.label)}
      </button>`
      )
      .join("");
    wrap.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
    });
  } catch (_) {}
}

function applyPreset(presetId) {
  const preset = state.presets.find((p) => p.id === presetId);
  if (!preset) return;
  const form = document.getElementById("single-tx-form");
  const p = preset.payload;
  for (const [key, val] of Object.entries(p)) {
    const el = form.elements.namedItem(key);
    if (!el) continue;
    if (val === null || val === undefined) {
      el.value = "";
    } else if (typeof val === "boolean") {
      el.value = val ? "true" : "false";
    } else {
      el.value = String(val);
    }
  }
}

function readSingleFormPayload() {
  const form = document.getElementById("single-tx-form");
  const fd = new FormData(form);

  const optStr = (k) => {
    const v = (fd.get(k) || "").toString().trim();
    return v === "" ? null : v;
  };
  const optNum = (k) => {
    const v = (fd.get(k) || "").toString().trim();
    return v === "" ? null : Number(v);
  };
  const optBool = (k) => {
    const v = (fd.get(k) || "").toString().trim();
    if (v === "true") return true;
    if (v === "false") return false;
    return null;
  };

  return {
    step: Number(fd.get("step")),
    type: String(fd.get("type")),
    amount: Number(fd.get("amount")),
    nameOrig: String(fd.get("nameOrig")).trim(),
    nameDest: String(fd.get("nameDest")).trim(),
    oldbalanceOrig: Number(fd.get("oldbalanceOrig")),
    oldbalanceDest: Number(fd.get("oldbalanceDest")),
    customer_id: optStr("customer_id"),
    timestamp: optStr("timestamp"),
    amount_vnd: optNum("amount_vnd"),
    amount_usd: optNum("amount_usd"),
    cash_eligible: optBool("cash_eligible"),
    wire_scope: optStr("wire_scope"),
    fi_role: optStr("fi_role"),
    wire_exempt: optBool("wire_exempt"),
    verified_list_match: optBool("verified_list_match"),
    kyc_inconsistent: optBool("kyc_inconsistent"),
    geography_risk_verified: optBool("geography_risk_verified"),
    commit_state: form.elements.namedItem("commit_state").checked,
    run_all_models: form.elements.namedItem("run_all_models").checked,
  };
}

function renderSingleResult(res) {
  const box = document.getElementById("single-result");
  box.classList.remove("hidden");

  const banner = document.getElementById("single-summary-banner");
  if (res.needs_review) {
    banner.className = "rounded-xl p-4 border border-red-200 bg-red-50 text-red-900";
    banner.innerHTML = `
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span class="font-bold text-sm">CẦN RÀ SOÁT (NEEDS REVIEW)</span>
          <span class="text-xs ml-2">Lý do: <code>${escapeHtml(res.review_reasons.join(", "))}</code></span>
        </div>
        ${res.queue_id ? `<span class="badge badge-danger">Đã lưu vào hàng đợi #${res.queue_id}</span>` : ""}
      </div>`;
  } else {
    banner.className = "rounded-xl p-4 border border-emerald-200 bg-emerald-50 text-emerald-900";
    banner.innerHTML = `
      <div class="font-bold text-sm">KHÔNG PHÁT HIỆN CỜ CẢNH BÁO</div>
      <div class="text-xs mt-0.5">Các trường thiếu dữ liệu (nếu có) vẫn được giữ trạng thái NA, không tự suy đoán.</div>`;
  }

  const rep = res.reporting_candidates;
  document.getElementById("out-reporting").innerHTML = `
    <div class="flex justify-between items-center"><span>Tiền mặt ngày >= 400tr VND</span>${triStateBadge(rep.cash_daily_report_candidate, "Ứng viên báo cáo", "Dưới ngưỡng")}</div>
    <div class="flex justify-between items-center"><span>Chuyển tiền điện tử (TT27)</span>${triStateBadge(rep.wire_report_candidate, "Ứng viên báo cáo", "Dưới ngưỡng / Miễn")}</div>
    <div class="text-xs text-slate-500 pt-1 border-t border-slate-100">
      Tổng tiền mặt trong ngày: <strong>${rep.daily_cash_sum_vnd !== null ? fmtMoney(rep.daily_cash_sum_vnd) + " VND" : "NA"}</strong>
    </div>
    ${rep.legal_warning ? `<div class="text-xs text-amber-800 bg-amber-50 rounded p-2">${escapeHtml(rep.legal_warning)}</div>` : ""}
  `;

  const aml = res.aml_flags;
  document.getElementById("out-aml").innerHTML = `
    <div class="flex justify-between items-center"><span>Trung chuyển (Passthrough)</span>${triStateBadge(aml.passthrough_review, "Cảnh báo", "Không")}</div>
    <div class="flex justify-between items-center"><span>Chia nhỏ tiền mặt (Structuring)</span>${triStateBadge(aml.structuring_review, "Cảnh báo", "Không")}</div>
    <div class="flex justify-between items-center"><span>Sát ngưỡng >= 80%</span>${triStateBadge(aml.near_threshold_review, "Cảnh báo", "Không")}</div>
    <div class="flex justify-between items-center"><span>Danh sách xác minh</span>${triStateBadge(aml.verified_list_review, "Trùng", "Không")}</div>
    <div class="flex justify-between items-center"><span>KYC bất nhất</span>${triStateBadge(aml.kyc_review, "Bất nhất", "Không")}</div>
    <div class="flex justify-between items-center"><span>Địa lý rủi ro</span>${triStateBadge(aml.geography_review, "Rủi ro", "Không")}</div>
  `;

  const ml = res.model_scoring;
  document.getElementById("out-ml").innerHTML = `
    <div class="flex justify-between items-center">
      <span>${escapeHtml(ml.selected_model)}</span>
      ${triStateBadge(ml.model_review, `Vượt ngưỡng (${fmtNum(ml.fraud_score, 4)})`, `Bình thường (${fmtNum(ml.fraud_score, 4)})`)}
    </div>
    <div class="text-xs text-slate-500">Ngưỡng supervised: ${fmtNum(ml.model_threshold, 5)}</div>
    <div class="flex justify-between items-center pt-1">
      <span>${escapeHtml(ml.anomaly_model)}</span>
      ${triStateBadge(ml.anomaly_review, `Bất thường (${fmtNum(ml.anomaly_score, 4)})`, `Bình thường (${fmtNum(ml.anomaly_score, 4)})`)}
    </div>
    <div class="text-xs text-slate-500">Ngưỡng anomaly: ${fmtNum(ml.anomaly_threshold, 5)}</div>
  `;

  const modelsTbody = document.getElementById("single-models-tbody");
  modelsTbody.innerHTML = Object.entries(ml.all_models || {})
    .map(
      ([name, info]) => `
    <tr class="${info.flagged ? "bg-red-50/50" : ""}">
      <td class="py-1.5 px-2 font-medium">${escapeHtml(name)}</td>
      <td class="py-1.5 px-2">${escapeHtml(info.group)}</td>
      <td class="py-1.5 px-2 font-mono">${fmtNum(info.score, 5)}</td>
      <td class="py-1.5 px-2 font-mono">${fmtNum(info.threshold, 5)}</td>
      <td class="py-1.5 px-2">${triStateBadge(info.flagged, "Cảnh báo", "Bình thường")}</td>
    </tr>`
    )
    .join("");

  const signalsBox = document.getElementById("single-signals");
  if ((res.top_signals || []).length) {
    signalsBox.innerHTML =
      `<div class="text-xs font-semibold text-slate-700">Dấu hiệu kỹ thuật nổi bật:</div>` +
      res.top_signals
        .map((s) => `<div class="text-xs bg-slate-100 text-slate-800 rounded px-2.5 py-1.5">• ${escapeHtml(s)}</div>`)
        .join("");
  } else {
    signalsBox.innerHTML = `<div class="text-xs text-slate-500">Không có tín hiệu hành vi nổi bật từ lịch sử nhân quả.</div>`;
  }
  document.getElementById("single-features-json").textContent = JSON.stringify(res.feature_snapshot, null, 2);
}

async function handleSingleSubmit(e) {
  e.preventDefault();
  try {
    const payload = readSingleFormPayload();
    const res = await apiFetch("/api/predict/single", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderSingleResult(res);
    updateStorageStats(res.storage_stats);
  } catch (err) {
    alert(`Lỗi khi phân tích giao dịch: ${err.message}`);
  }
}

async function handleResetState() {
  if (!confirm("Xóa toàn bộ state lịch sử 24h đang lưu trong SQLite?")) return;
  try {
    const res = await apiFetch("/api/state/reset?clear_queue=false", { method: "POST" });
    updateStorageStats(res.storage_stats);
    alert("Đã làm mới state lịch sử 24h.");
  } catch (err) {
    alert(`Lỗi: ${err.message}`);
  }
}

async function handleBatchSubmit(e) {
  e.preventDefault();
  const fileInput = document.getElementById("batch-file");
  if (!fileInput.files.length) return;

  const statusEl = document.getElementById("batch-status");
  statusEl.classList.remove("hidden");
  statusEl.textContent = "Đang tính đặc trưng nhân quả, quy tắc VN và chấm điểm...";

  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("run_all_models", document.getElementById("batch-all-models").checked ? "true" : "false");
  fd.append("enqueue_flagged", document.getElementById("batch-enqueue").checked ? "true" : "false");

  try {
    const res = await apiFetch("/api/predict/batch", { method: "POST", body: fd });
    statusEl.textContent = `Hoàn tất file "${res.filename}" · Đã đẩy ${res.enqueued_count} hồ sơ vào hàng đợi.`;
    renderBatchResult(res);
    refreshHealth();
  } catch (err) {
    statusEl.textContent = `Lỗi: ${err.message}`;
  }
}

function renderBatchResult(res) {
  document.getElementById("batch-result").classList.remove("hidden");
  const s = res.summary;
  const kpis = [
    { label: "Tổng giao dịch", val: s.total_rows.toLocaleString("vi-VN") },
    { label: "Cần rà soát", val: `${s.needs_review_count} (${(s.needs_review_rate * 100).toFixed(2)}%)` },
    { label: `Cờ ${s.selected_model}`, val: s.model_review_count },
    { label: "Cờ Anomaly / Passthrough", val: `${s.anomaly_review_count} / ${s.passthrough_review_count}` },
    { label: "Ứng viên Tiền mặt / Wire", val: `${s.cash_candidate_count} / ${s.wire_candidate_count}` },
  ];
  document.getElementById("batch-kpis").innerHTML = kpis
    .map(
      (k) => `
    <div class="bg-white rounded-xl border border-slate-200 p-3 shadow-sm">
      <div class="text-[11px] text-slate-500">${escapeHtml(k.label)}</div>
      <div class="text-base font-bold text-slate-900 mt-0.5">${escapeHtml(k.val)}</div>
    </div>`
    )
    .join("");

  document.getElementById("batch-download-link").href = res.download_url;

  const rows = res.preview_rows || [];
  const thead = document.getElementById("batch-thead");
  const tbody = document.getElementById("batch-tbody");
  if (!rows.length) {
    thead.innerHTML = "";
    tbody.innerHTML = `<tr><td class="p-3 text-slate-500">Không có dòng nào.</td></tr>`;
    return;
  }

  const cols = Object.keys(rows[0]);
  thead.innerHTML = `<tr>${cols.map((c) => `<th class="py-2 px-2 whitespace-nowrap">${escapeHtml(c)}</th>`).join("")}</tr>`;
  tbody.innerHTML = rows
    .map(
      (r) => `
    <tr class="${r.needs_review ? "bg-red-50/40" : ""}">
      ${cols
        .map((c) => {
          const v = r[c];
          if (typeof v === "number" && (c.includes("score") || c === "amount")) {
            return `<td class="py-1.5 px-2 font-mono">${c === "amount" ? fmtMoney(v) : fmtNum(v, 4)}</td>`;
          }
          if (typeof v === "boolean") {
            return `<td class="py-1.5 px-2">${triStateBadge(v, "True", "False")}</td>`;
          }
          return `<td class="py-1.5 px-2 whitespace-nowrap">${v === null ? '<span class="text-slate-400">NA</span>' : escapeHtml(v)}</td>`;
        })
        .join("")}
    </tr>`
    )
    .join("");
}

async function loadQueue() {
  const filter = document.getElementById("queue-filter").value;
  try {
    const data = await apiFetch(`/api/queue?status=${encodeURIComponent(filter)}&limit=100`);
    const counts = data.status_counts || {};
    document.getElementById("queue-status-pills").innerHTML = Object.entries(STATUS_LABELS)
      .map(([key, meta]) => `<span class="badge ${meta.cls}">${meta.text}: ${counts[key] || 0}</span>`)
      .join("");

    const tbody = document.getElementById("queue-tbody");
    if (!data.items.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="p-4 text-center text-slate-500">Hàng đợi trống.</td></tr>`;
      return;
    }

    tbody.innerHTML = data.items
      .map((item) => {
        const st = STATUS_LABELS[item.status] || { text: item.status, cls: "badge-na" };
        return `
        <tr class="hover:bg-slate-50 align-top">
          <td class="py-2 px-2 font-mono">#${item.id}</td>
          <td class="py-2 px-2">${escapeHtml(item.source)}</td>
          <td class="py-2 px-2">step ${item.step}<br/><span class="text-slate-500">${escapeHtml(item.tx_type)}</span></td>
          <td class="py-2 px-2 font-mono">${escapeHtml(item.name_orig)} → ${escapeHtml(item.name_dest)}</td>
          <td class="py-2 px-2 font-mono">${fmtMoney(item.amount)}</td>
          <td class="py-2 px-2 font-mono">${fmtNum(item.fraud_score, 4)} / ${fmtNum(item.anomaly_score, 4)}</td>
          <td class="py-2 px-2 max-w-[200px] break-words">${escapeHtml(item.review_reasons)}</td>
          <td class="py-2 px-2 min-w-[240px]">
            <div class="mb-1"><span class="badge ${st.cls}">${st.text}</span></div>
            <div class="flex flex-wrap gap-1">
              <select data-q-status="${item.id}" class="rounded border border-slate-300 px-1.5 py-1 text-[11px] bg-white">
                <option value="pending" ${item.status === "pending" ? "selected" : ""}>pending</option>
                <option value="confirmed_fraud" ${item.status === "confirmed_fraud" ? "selected" : ""}>confirmed_fraud</option>
                <option value="false_positive" ${item.status === "false_positive" ? "selected" : ""}>false_positive</option>
                <option value="escalated_str" ${item.status === "escalated_str" ? "selected" : ""}>escalated_str</option>
              </select>
              <input data-q-note="${item.id}" type="text" value="${escapeHtml(item.analyst_note)}" placeholder="Ghi chú..." class="flex-1 min-w-[90px] rounded border border-slate-300 px-1.5 py-1 text-[11px]" />
              <button type="button" data-q-save="${item.id}" class="px-2 py-1 rounded bg-slate-900 text-white text-[11px] hover:bg-slate-700">Lưu</button>
            </div>
          </td>
        </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-q-save]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.qSave;
        const statusVal = tbody.querySelector(`[data-q-status="${id}"]`).value;
        const noteVal = tbody.querySelector(`[data-q-note="${id}"]`).value;
        try {
          await apiFetch(`/api/queue/${id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ status: statusVal, analyst_note: noteVal }),
          });
          await loadQueue();
          await refreshHealth();
        } catch (err) {
          alert(`Không lưu được: ${err.message}`);
        }
      });
    });
  } catch (err) {
    document.getElementById("queue-tbody").innerHTML =
      `<tr><td colspan="8" class="p-4 text-center text-red-600">${escapeHtml(err.message)}</td></tr>`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.getElementById("single-tx-form").addEventListener("submit", handleSingleSubmit);
  document.getElementById("btn-reset-state").addEventListener("click", handleResetState);
  document.getElementById("batch-form").addEventListener("submit", handleBatchSubmit);
  document.getElementById("queue-filter").addEventListener("change", loadQueue);
  document.getElementById("btn-refresh-queue").addEventListener("click", loadQueue);

  refreshHealth();
  loadMetrics();
  loadPresets();
});

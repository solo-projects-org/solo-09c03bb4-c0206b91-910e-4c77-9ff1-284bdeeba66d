"use strict";

// --------------------------------------------------------------------------- //
// API 封装
// --------------------------------------------------------------------------- //

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  let payload = null;
  try {
    payload = await res.json();
  } catch (_) {
    throw new Error(`服务端返回了非 JSON（HTTP ${res.status}）`);
  }
  if (!res.ok) {
    const err = new Error(payload.message || `HTTP ${res.status}`);
    err.code = payload.error;
    err.status = res.status;
    throw err;
  }
  return payload;
}

const $ = (id) => document.getElementById(id);

function showMessage(elementId, kind, text) {
  const el = $(elementId);
  el.className = `message show ${kind}`;
  el.textContent = text;
}

function clearMessage(elementId) {
  const el = $(elementId);
  el.className = "message";
  el.textContent = "";
}

function fmt(value, digits = 6) {
  if (value === null || value === undefined) return "—";
  if (typeof value !== "number") return String(value);
  if (!Number.isFinite(value)) return value.toString();
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 1e-4 || abs >= 1e12)) {
    return value.toExponential(digits);
  }
  return Number(value.toFixed(digits)).toString();
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

// --------------------------------------------------------------------------- //
// 渲染
// --------------------------------------------------------------------------- //

let state = { versions: [], sessions: [], batches: [] };
let lastEvaluation = null;

async function refreshState() {
  state = await api("/api/state");
  renderVersions();
  renderSessions();
  renderBatches();
  renderSessionSelects();
}

function renderVersions() {
  const tbody = $("tb-versions");
  if (!state.versions.length) {
    tbody.innerHTML = '<tr><td colspan="3" class="muted">尚未发布</td></tr>';
    return;
  }
  tbody.innerHTML = state.versions.map((v) => `
    <tr>
      <td><span class="pill locked">${escapeHtml(v.version_id)}</span></td>
      <td class="mono wrap">[${v.weights.map((x) => fmt(x, 8)).join(", ")}]</td>
      <td class="num">${fmt(v.temperature, 8)}</td>
    </tr>`).join("");
}

function renderSessions() {
  const tbody = $("tb-sessions");
  if (!state.sessions.length) {
    tbody.innerHTML = '<tr><td colspan="4" class="muted">尚未创建</td></tr>';
    return;
  }
  tbody.innerHTML = state.sessions.map((s) => `
    <tr>
      <td><span class="pill">${escapeHtml(s.session_id)}</span></td>
      <td><span class="pill locked">${escapeHtml(s.version_id)}</span></td>
      <td class="num">${s.sample_quota}</td>
      <td class="num">${s.seed}</td>
    </tr>`).join("");
}

const COLLAPSE_SAMPLE_IDS = 8; // 超过该数量的样本号折叠显示，避免大批次卡死渲染。

function renderSampleIds(ids) {
  if (ids.length <= COLLAPSE_SAMPLE_IDS) {
    return ids.map(escapeHtml).join(", ");
  }
  const head = ids.slice(0, COLLAPSE_SAMPLE_IDS).map(escapeHtml).join(", ");
  return (
    `<details class="ids-collapse"><summary>${head} … 等 ${ids.length} 个</summary>` +
    `<div class="mono wrap">${ids.map(escapeHtml).join(", ")}</div></details>`
  );
}

function renderBatches() {
  const tbody = $("tb-batches");
  if (!state.batches.length) {
    tbody.innerHTML = '<tr><td colspan="4" class="muted">空库</td></tr>';
    return;
  }
  tbody.innerHTML = state.batches.map((b) => `
    <tr>
      <td><span class="pill">${escapeHtml(b.batch_id)}</span></td>
      <td class="num">${b.sample_count}</td>
      <td class="mono wrap">${renderSampleIds(b.sample_ids)}</td>
      <td>
        <button class="small danger" data-withdraw="${escapeHtml(b.batch_id)}">撤回</button>
      </td>
    </tr>`).join("");
}

function renderSessionSelects() {
  const options = state.sessions.length
    ? state.sessions.map((s) =>
        `<option value="${escapeHtml(s.session_id)}">` +
        `${escapeHtml(s.session_id)}（锁定 ${escapeHtml(s.version_id)}，` +
        `额 ${s.sample_quota}，种子 ${s.seed}）</option>`).join("")
    : '<option value="">（请先创建会话）</option>';
  $("s-version").innerHTML = state.versions.length
    ? state.versions.map((v) =>
        `<option value="${escapeHtml(v.version_id)}">${escapeHtml(v.version_id)}</option>`).join("")
    : '<option value="">（请先发布版号）</option>';
  $("e-session").innerHTML = options;
}

function renderEvaluation(result) {
  lastEvaluation = result;

  if (result.empty) {
    $("e-estimate").textContent = "空";
    $("e-estimate").className = "v placeholder";
    $("e-max-share").textContent = "空";
    $("e-max-share").className = "v placeholder";
    $("e-count").textContent = `0 / ${result.sample_quota}`;
    $("e-lock").textContent = `${result.version_id} · 种子 ${result.seed}`;
    $("tb-rounds").innerHTML =
      '<tr><td colspan="6"><div class="empty-note">空库：估值、占比与复审序均置空</div></td></tr>';
    $("tb-samples").innerHTML =
      '<tr><td colspan="6"><div class="empty-note">空库无样本</div></td></tr>';
    $("e-samples-note").textContent = "空库无明细";
    return;
  }

  $("e-estimate").textContent = fmt(result.estimate, 10);
  $("e-estimate").className = "v accent";
  $("e-max-share").textContent = fmt(result.max_share, 10);
  $("e-max-share").className = "v warn";
  $("e-count").textContent = `${result.library_size} / ${result.sample_quota}`;
  $("e-lock").textContent = `${result.version_id} · 种子 ${result.seed}`;

  $("tb-rounds").innerHTML = result.rounds.map((row) => {
    const pct = Math.max(0, Math.min(1, row.share)) * 100;
    return `
      <tr>
        <td class="num">${row.round}</td>
        <td><span class="pill">${escapeHtml(row.sample_id)}</span></td>
        <td class="num">${fmt(row.share, 10)}</td>
        <td class="num">${row.conditional_share === null ? "—" : fmt(row.conditional_share, 10)}</td>
        <td class="num">${fmt(row.reward, 6)}</td>
        <td><div class="bar"><span style="width:${pct.toFixed(3)}%"></span></div></td>
      </tr>`;
  }).join("");

  $("tb-samples").innerHTML = result.samples.map((s) => `
    <tr>
      <td><span class="pill">${escapeHtml(s.sample_id)}</span></td>
      <td class="mono wrap">[${s.features.map((x) => fmt(x, 6)).join(", ")}]</td>
      <td class="num">${fmt(s.old_log_prob, 6)}</td>
      <td class="num">${fmt(s.reward, 6)}</td>
      <td class="num">${fmt(s.log_weight, 10)}</td>
      <td class="num">${fmt(s.share, 10)}</td>
    </tr>`).join("");
  $("e-samples-note").textContent = result.limit === null || result.limit === undefined
    ? `明细共 ${result.samples.length} 条（全量）`
    : `明细显示前 ${result.samples.length} 条（limit=${result.limit}，在库 ${result.library_size} 条）`;
}

// --------------------------------------------------------------------------- //
// 事件
// --------------------------------------------------------------------------- //

$("btn-publish").addEventListener("click", async () => {
  clearMessage("msg-version");
  try {
    const weights = JSON.parse($("w-weights").value);
    const temperature = Number($("w-temp").value);
    const v = await api("/api/versions", {
      method: "POST",
      body: JSON.stringify({ weights, temperature }),
    });
    showMessage("msg-version", "ok", `已发布 ${v.version_id}（温度 ${fmt(v.temperature, 8)}）`);
    await refreshState();
  } catch (err) {
    showMessage("msg-version", "err", `发布被拒：${err.message}`);
  }
});

$("btn-session").addEventListener("click", async () => {
  clearMessage("msg-session");
  try {
    const body = {
      version_id: $("s-version").value,
      sample_quota: Number($("s-quota").value),
      seed: Number($("s-seed").value),
    };
    const s = await api("/api/sessions", { method: "POST", body: JSON.stringify(body) });
    showMessage(
      "msg-session", "ok",
      `会话 ${s.session_id} 已创建并锁定 ${s.version_id}；后续新版号不影响本会话。`
    );
    await refreshState();
    $("e-session").value = s.session_id;
  } catch (err) {
    showMessage("msg-session", "err", `创建被拒：${err.message}`);
  }
});

$("btn-ingest").addEventListener("click", async () => {
  clearMessage("msg-batch");
  try {
    const samples = JSON.parse($("b-samples").value || "[]");
    const body = { batch_id: $("b-id").value.trim(), samples };
    const r = await api("/api/batches", { method: "POST", body: JSON.stringify(body) });
    showMessage("msg-batch", "ok",
      `批次 ${r.batch_id} 合入 ${r.ingested} 条，在库共 ${r.library_size} 条。`);
    await refreshState();
  } catch (err) {
    const prefix = err.status === 409 ? "冲突拒收（原态保留）" : "数据有误，整批拒收（原态保留）";
    showMessage("msg-batch", "err", `${prefix}：${err.message}`);
  }
});

$("tb-batches").addEventListener("click", async (event) => {
  const button = event.target.closest("button[data-withdraw]");
  if (!button) return;
  const batchId = button.dataset.withdraw;
  clearMessage("msg-batch");
  try {
    const r = await api(`/api/batches/${encodeURIComponent(batchId)}`, { method: "DELETE" });
    showMessage("msg-batch", "info",
      `已撤回 ${r.batch_id}，释放 ${r.released} 个样本号，在库剩余 ${r.library_size} 条。`);
    await refreshState();
  } catch (err) {
    showMessage("msg-batch", "err", `撤回失败：${err.message}`);
  }
});

$("btn-evaluate").addEventListener("click", async () => {
  clearMessage("msg-eval");
  const sessionId = $("e-session").value;
  if (!sessionId) {
    showMessage("msg-eval", "err", "请先创建并选择会话。");
    return;
  }
  const rawLimit = $("e-limit").value.trim();
  if (!/^\d+$/.test(rawLimit)) {
    showMessage("msg-eval", "err", "limit 必须是非负整数。");
    return;
  }
  try {
    const result = await api(
      `/api/sessions/${encodeURIComponent(sessionId)}/evaluation` +
      `?limit=${encodeURIComponent(rawLimit)}`
    );
    renderEvaluation(result);
    if (result.empty) {
      showMessage("msg-eval", "info", "当前为空库，估值与占比已置空。");
    } else {
      showMessage("msg-eval", "ok",
        `评估完成：估值 ${fmt(result.estimate, 8)}，最大占比 ${fmt(result.max_share, 8)}，` +
        `明细 ${result.samples.length} 条。`);
    }
  } catch (err) {
    showMessage("msg-eval", "err", `评估失败：${err.message}`);
  }
});

$("btn-refresh").addEventListener("click", () =>
  refreshState().then(() => showMessage("msg-batch", "info", "已刷新在库状态。"))
);

$("btn-reset").addEventListener("click", async () => {
  if (!window.confirm("确认清空全部版号、会话、批次与样本？")) return;
  await api("/api/reset", { method: "POST", body: "{}" });
  await refreshState();
  showMessage("msg-batch", "info", "全部状态已清空。");
});

// --------------------------------------------------------------------------- //
// 一键样例
// --------------------------------------------------------------------------- //

const SPEC_SAMPLES = [
  { sample_id: "s1", features: [-1], old_log_prob: 200, reward: 1 },
  { sample_id: "s2", features: [-1], old_log_prob: 200, reward: 2 },
  { sample_id: "s3", features: [-1], old_log_prob: 201, reward: 5 },
];

const OVERFLOW_SAMPLES = [
  { sample_id: "e-hot-1", features: [1e300], old_log_prob: -1e308, reward: 1 },
  { sample_id: "e-hot-2", features: [1e300], old_log_prob: 1e308, reward: 2 },
  { sample_id: "e-mid-1", features: [1e300], old_log_prob: -1e300, reward: 3 },
  { sample_id: "e-mid-2", features: [1e300], old_log_prob: 1e300, reward: 4 },
  { sample_id: "e-cold", features: [0], old_log_prob: 0, reward: 5 },
];

$("btn-load-spec").addEventListener("click", () => {
  $("b-id").value = "spec-batch";
  $("b-samples").value = JSON.stringify(SPEC_SAMPLES, null, 2);
  $("w-weights").value = "[1]";
  $("w-temp").value = "0.001";
  showMessage("msg-batch", "info",
    "已填入题面样例：w=[1]、T=0.001、特征[-1]，旧对数概率 200/200/201，回报 1/2/5。期望估值 2.043768、最大占比 0.422319。");
});

$("btn-load-overflow").addEventListener("click", () => {
  $("b-id").value = "overflow-batch";
  $("b-samples").value = JSON.stringify(OVERFLOW_SAMPLES, null, 2);
  $("w-weights").value = "[1]";
  $("w-temp").value = "1e-9";
  showMessage("msg-batch", "info",
    "已填入溢出压力样例（T=1e-9、特征 1e300、旧对数概率 ±1e308）：朴素 exp 必上下溢，本页在对数域计算仍给出有限结果。");
});

// --------------------------------------------------------------------------- //
// 不变量自检：在当前评估结果基础上，构造等价版号/平移旧对数概率的独立库对照
// --------------------------------------------------------------------------- //

$("btn-invariance").addEventListener("click", async () => {
  clearMessage("msg-eval");
  if (!lastEvaluation || lastEvaluation.empty) {
    showMessage("msg-eval", "err", "请先对非空库完成一次评估，再执行不变量自检。");
    return;
  }
  try {
    const base = lastEvaluation;
    const baseSamples = base.samples.map((s) => ({
      sample_id: s.sample_id,
      features: s.features,
      old_log_prob: s.old_log_prob,
      reward: s.reward,
    }));

    // 三个独立场景：w,T 同乘 1000；旧对数概率 +1000；旧对数概率 -1000。
    const scenarios = [
      {
        name: "w,T ×1000",
        weights: base.weights.map((x) => x * 1000),
        temperature: base.temperature * 1000,
        shift: 0,
      },
      { name: "旧对数概率 +1000", weights: base.weights, temperature: base.temperature, shift: 1000 },
      { name: "旧对数概率 −1000", weights: base.weights, temperature: base.temperature, shift: -1000 },
    ];

    const lines = [];
    for (const sc of scenarios) {
      const tag = `inv-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      const v = await api("/api/versions", {
        method: "POST",
        body: JSON.stringify({ weights: sc.weights, temperature: sc.temperature }),
      });
      const s = await api("/api/sessions", {
        method: "POST",
        body: JSON.stringify({
          version_id: v.version_id,
          sample_quota: base.sample_quota,
          seed: base.seed,
        }),
      });
      const shiftedSamples = baseSamples.map((x) => ({
        ...x,
        old_log_prob: x.old_log_prob + sc.shift,
      }));
      await api("/api/batches", {
        method: "POST",
        body: JSON.stringify({ batch_id: tag, samples: shiftedSamples }),
      });
      const cmp = await api(`/api/sessions/${s.session_id}/evaluation`);

      const orderSame =
        JSON.stringify(base.rounds.map((r) => r.sample_id)) ===
        JSON.stringify(cmp.rounds.map((r) => r.sample_id));
      const dEst = Math.abs(base.estimate - cmp.estimate);
      const dMax = Math.abs(base.max_share - cmp.max_share);
      const ok = orderSame && dEst <= 1e-12 && dMax <= 1e-12;
      lines.push(
        `${ok ? "✓" : "✗"} ${sc.name}：复审序${orderSame ? "一致" : "变化"}，` +
        `|Δ估值|=${fmt(dEst, 3)}，|Δ最大占比|=${fmt(dMax, 3)}（阈值 1e-12）`
      );
      // 自检数据即刻撤回，不留垃圾。
      await api(`/api/batches/${tag}`, { method: "DELETE" });
    }
    showMessage("msg-eval", lines.every((l) => l.startsWith("✓")) ? "ok" : "err",
      lines.join("　"));
  } catch (err) {
    showMessage("msg-eval", "err", `自检失败：${err.message}`);
  }
});

// --------------------------------------------------------------------------- //
// 启动
// --------------------------------------------------------------------------- //

refreshState().catch((err) => showMessage("msg-batch", "err", `初始化失败：${err.message}`));

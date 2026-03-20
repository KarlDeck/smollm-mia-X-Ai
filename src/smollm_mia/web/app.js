const state = {
  bootstrap: null,
  selectedBaseModel: null,
  selectedDataset: null,
  selectedProfileId: null,
  corpora: [],
  trainedModels: [],
  activeJobId: null,
  activeAnalysisJobId: null,
  jobPollTimer: null,
  analysisPollTimer: null,
  lastAnalysis: null,
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function slugify(value) {
  return value.toLowerCase().trim().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "") || "corpus";
}

function prettyNumber(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "n/a";
  }
  return Number(value).toFixed(digits);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || "Request failed");
  }
  return payload;
}

function switchTab(tabName) {
  $$(".tab").forEach((tab) => {
    tab.classList.toggle("is-active", tab.dataset.tab === tabName);
  });
  $$(".tab-panel").forEach((panel) => {
    panel.classList.toggle("is-active", panel.id === `tab-${tabName}`);
  });
}

function renderBaseModels() {
  const select = $("#base-model-select");
  select.innerHTML = "";
  state.bootstrap.suggested_base_models.forEach((model) => {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = `${model.label} (${model.id})`;
    if (model.id === state.selectedBaseModel) {
      option.selected = true;
    }
    select.appendChild(option);
  });
  $("#base-model-pill").textContent = state.selectedBaseModel || "Select a model";
}

function renderModelSearchResults(results) {
  const container = $("#model-search-results");
  container.innerHTML = "";
  results.forEach((item) => {
    const card = document.createElement("div");
    card.className = "result-card";
    card.innerHTML = `
      <h4>${item.label || item.id}</h4>
      <p class="small-copy">${item.id}</p>
      <p>${item.description || ""}</p>
      <div class="result-actions">
        <button class="button secondary small">Use model</button>
      </div>
    `;
    card.querySelector("button").addEventListener("click", () => {
      state.selectedBaseModel = item.id;
      const exists = [...$("#base-model-select").options].some((option) => option.value === item.id);
      if (!exists) {
        const option = document.createElement("option");
        option.value = item.id;
        option.textContent = `${item.label || item.id.split("/").slice(-1)[0]} (${item.id})`;
        $("#base-model-select").appendChild(option);
      }
      $("#base-model-select").value = item.id;
      $("#base-model-pill").textContent = item.id;
    });
    container.appendChild(card);
  });
}

function renderSuggestedCorpora() {
  const container = $("#suggested-corpora");
  container.innerHTML = "";
  state.bootstrap.suggested_corpora.forEach((item) => {
    const card = document.createElement("div");
    card.className = "corpus-card";
    const caution = item.caution ? `<p class="small-copy"><strong>Note:</strong> ${item.caution}</p>` : "";
    card.innerHTML = `
      <h4>${item.label}</h4>
      <p>${item.description || ""}</p>
      ${caution}
      <div class="result-actions">
        <button class="button secondary small">Use dataset</button>
      </div>
    `;
    card.querySelector("button").addEventListener("click", async () => {
      await selectDataset({
        dataset_name: item.dataset_name,
        label: item.label,
        name: item.name,
        dataset_config: item.dataset_config,
        dataset_split: item.dataset_split,
        text_column: item.text_column,
        caution: item.caution,
      });
    });
    container.appendChild(card);
  });
}

function renderDatasetSearchResults(results) {
  const container = $("#dataset-search-results");
  container.innerHTML = "";
  results.forEach((item) => {
    const card = document.createElement("div");
    card.className = "result-card";
    card.innerHTML = `
      <h4>${item.label || item.dataset_name || item.id}</h4>
      <p class="small-copy">${item.dataset_name || item.id}</p>
      <p>${item.description || ""}</p>
      <div class="result-actions">
        <button class="button secondary small">Inspect dataset</button>
      </div>
    `;
    card.querySelector("button").addEventListener("click", async () => {
      await selectDataset({
        dataset_name: item.dataset_name || item.id,
        label: item.label || item.id,
      });
    });
    container.appendChild(card);
  });
}

async function selectDataset(dataset) {
  state.selectedDataset = {
    dataset_name: dataset.dataset_name,
    label: dataset.label || dataset.dataset_name,
    name: dataset.name || slugify(dataset.label || dataset.dataset_name.split("/").slice(-1)[0]),
    caution: dataset.caution || "",
  };
  const inspection = await api(`/api/datasets/inspect?dataset_name=${encodeURIComponent(dataset.dataset_name)}${dataset.dataset_config ? `&dataset_config=${encodeURIComponent(dataset.dataset_config)}` : ""}`);
  state.selectedDataset.inspection = inspection;
  $("#dataset-inspector-name").textContent = state.selectedDataset.label;
  $("#dataset-inspector-id").textContent = dataset.dataset_name;
  $("#corpus-name-input").value = dataset.name || slugify(dataset.label || dataset.dataset_name.split("/").slice(-1)[0]);
  populateSelect("#dataset-config-select", inspection.configs.length ? inspection.configs : [inspection.selected_config || ""], inspection.selected_config || "");
  populateSelect("#dataset-split-select", inspection.splits, dataset.dataset_split || inspection.splits[0]);
  populateSelect("#dataset-column-select", inspection.columns.length ? inspection.columns : [dataset.text_column || inspection.suggested_text_column], dataset.text_column || inspection.suggested_text_column);
}

function populateSelect(selector, values, selectedValue) {
  const element = $(selector);
  element.innerHTML = "";
  values.forEach((value) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value || "(default)";
    if (value === selectedValue) {
      option.selected = true;
    }
    element.appendChild(option);
  });
}

function renderQueue() {
  const container = $("#corpus-queue");
  container.innerHTML = "";
  if (!state.corpora.length) {
    container.className = "stack-list empty-state";
    container.innerHTML = "<p>Add at least one corpus to begin.</p>";
    return;
  }
  container.className = "stack-list";
  state.corpora.forEach((item, index) => {
    const card = document.createElement("div");
    card.className = "corpus-card";
    const caution = item.caution ? `<p class="small-copy"><strong>Note:</strong> ${item.caution}</p>` : "";
    card.innerHTML = `
      <h4>${item.name}</h4>
      <p class="small-copy">${item.dataset_name}${item.dataset_config ? ` / ${item.dataset_config}` : ""}</p>
      <p>Split: ${item.dataset_split} | Column: ${item.text_column}</p>
      ${caution}
      <div class="result-actions">
        <button class="button secondary small">Remove</button>
      </div>
    `;
    card.querySelector("button").addEventListener("click", () => {
      state.corpora.splice(index, 1);
      renderQueue();
    });
    container.appendChild(card);
  });
}

function renderProfiles() {
  const container = $("#profile-grid");
  container.innerHTML = "";
  state.bootstrap.training_profiles.forEach((profile) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "profile-card";
    card.style.textAlign = "left";
    if (profile.id === state.selectedProfileId) {
      card.style.borderColor = "rgba(13, 138, 106, 0.45)";
      card.style.background = "rgba(13, 138, 106, 0.08)";
    }
    card.innerHTML = `
      <h4>${profile.label}</h4>
      <p>${profile.description}</p>
    `;
    card.addEventListener("click", () => {
      state.selectedProfileId = profile.id;
      applyProfileSettings(profile.settings);
      renderProfiles();
    });
    container.appendChild(card);
  });
}

function applyProfileSettings(settings) {
  $("#epochs-input").value = settings.num_train_epochs;
  $("#max-texts-input").value = settings.max_texts ?? "";
  $("#block-size-input").value = settings.block_size;
  $("#batch-size-input").value = settings.per_device_train_batch_size;
  $("#grad-accum-input").value = settings.gradient_accumulation_steps;
  $("#learning-rate-input").value = settings.learning_rate;
  $("#early-stopping-input").checked = !!settings.early_stopping_enabled;
  $("#patience-input").value = settings.early_stopping_patience;
  $("#min-delta-input").value = settings.early_stopping_min_delta;
}

function collectTrainingSettings() {
  return {
    num_train_epochs: Number($("#epochs-input").value || 3),
    max_texts: $("#max-texts-input").value ? Number($("#max-texts-input").value) : null,
    block_size: Number($("#block-size-input").value || 128),
    per_device_train_batch_size: Number($("#batch-size-input").value || 2),
    gradient_accumulation_steps: Number($("#grad-accum-input").value || 4),
    learning_rate: Number($("#learning-rate-input").value || 0.0002),
    early_stopping_enabled: $("#early-stopping-input").checked,
    early_stopping_patience: Number($("#patience-input").value || 3),
    early_stopping_min_delta: Number($("#min-delta-input").value || 0.01),
  };
}

function renderTrainedModels() {
  const library = $("#model-library");
  const publishSelect = $("#publish-model-select");
  library.innerHTML = "";
  publishSelect.innerHTML = "";
  if (!state.trainedModels.length) {
    library.className = "card-grid empty-state";
    library.innerHTML = "<p>No trained adapters found yet.</p>";
    return;
  }
  library.className = "card-grid";
  state.trainedModels.forEach((item) => {
    const checked = item.selectedForAnalysis ? "checked" : "";
    const typeBadge = item.is_shared_demo ? "Shared demo" : "Local adapter";
    const sourceLine = item.repo_url || item.relative_path;
    const card = document.createElement("label");
    card.className = "library-card";
    card.innerHTML = `
      <div class="library-meta">
        <input type="checkbox" data-model-id="${item.id}" ${checked} />
        <span class="badge muted">${item.base_model.split("/").slice(-1)[0]}</span>
        <span class="badge muted">${typeBadge}</span>
      </div>
      <h4>${item.display_name}</h4>
      <p class="small-copy">${sourceLine}</p>
      <p>${item.description || ""}</p>
      <p>Train loss: ${prettyNumber(item.metrics.train_loss)} | Eval loss: ${prettyNumber(item.metrics.eval_loss)}</p>
      <p>Train samples: ${item.counts.train ?? "n/a"} | Holdout: ${item.counts.holdout ?? "n/a"}</p>
    `;
    card.querySelector("input").addEventListener("change", (event) => {
      item.selectedForAnalysis = event.target.checked;
    });
    library.appendChild(card);

    if (item.is_local) {
      const option = document.createElement("option");
      option.value = item.id;
      option.textContent = `${item.display_name} (${item.id})`;
      publishSelect.appendChild(option);
    }
  });
}

function renderJobReports(reports) {
  const container = $("#job-report-list");
  container.innerHTML = "";
  reports.forEach((report) => {
    const card = document.createElement("div");
    card.className = "report-card";
    card.innerHTML = `
      <h4>${report.display_name}</h4>
      <p class="small-copy">${report.output_dir}</p>
      <p>Train loss: ${prettyNumber(report.metrics.train_loss)} | Eval loss: ${prettyNumber(report.metrics.eval_loss)}</p>
    `;
    container.appendChild(card);
  });
}

function lossSeriesFromJob(job) {
  if (!job || !job.loss_history) {
    return [];
  }
  const corpusNames = Object.keys(job.loss_history);
  const series = [];
  corpusNames.forEach((name, index) => {
    const records = job.loss_history[name] || [];
    const trainPoints = records.filter((record) => record.loss !== undefined).map((record) => ({ x: record.step, y: record.loss }));
    const evalPoints = records.filter((record) => record.eval_loss !== undefined).map((record) => ({ x: record.step, y: record.eval_loss }));
    if (trainPoints.length) {
      series.push({ name: `${name} train`, color: ["#0d8a6a", "#db7d3f", "#4058d8", "#8f4dbd"][index % 4], points: trainPoints });
    }
    if (evalPoints.length) {
      series.push({ name: `${name} eval`, color: ["#0f6f59", "#b25f1b", "#273ca8", "#6a3694"][index % 4], points: evalPoints });
    }
  });
  return series;
}

function renderLossChart(series) {
  const svg = $("#loss-chart");
  const legend = $("#loss-legend");
  svg.innerHTML = "";
  legend.innerHTML = "";
  if (!series.length) {
    svg.innerHTML = '<text x="50%" y="50%" text-anchor="middle" fill="#665849" font-size="14">Loss points will appear here during or after training.</text>';
    return;
  }

  const allPoints = series.flatMap((line) => line.points);
  const maxX = Math.max(...allPoints.map((point) => point.x), 1);
  const minY = Math.min(...allPoints.map((point) => point.y));
  const maxY = Math.max(...allPoints.map((point) => point.y));
  const padX = 36;
  const padY = 18;
  const width = 520;
  const height = 220;
  const xScale = (value) => padX + ((value / maxX) * (width - padX * 2));
  const yScale = (value) => {
    if (maxY === minY) {
      return height / 2;
    }
    return height - padY - (((value - minY) / (maxY - minY)) * (height - padY * 2));
  };

  const grid = document.createElementNS("http://www.w3.org/2000/svg", "g");
  [0.25, 0.5, 0.75].forEach((tick) => {
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    const y = padY + tick * (height - padY * 2);
    line.setAttribute("x1", String(padX));
    line.setAttribute("x2", String(width - padX));
    line.setAttribute("y1", String(y));
    line.setAttribute("y2", String(y));
    line.setAttribute("stroke", "rgba(83, 64, 44, 0.12)");
    svg.appendChild(line);
  });
  svg.appendChild(grid);

  series.forEach((line) => {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    const d = line.points
      .map((point, index) => `${index === 0 ? "M" : "L"} ${xScale(point.x)} ${yScale(point.y)}`)
      .join(" ");
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", line.color);
    path.setAttribute("stroke-width", "3");
    path.setAttribute("stroke-linecap", "round");
    svg.appendChild(path);

    const legendItem = document.createElement("div");
    legendItem.className = "legend-item";
    legendItem.innerHTML = `<span class="legend-swatch" style="background:${line.color}"></span>${line.name}`;
    legend.appendChild(legendItem);
  });
}

function renderJob(job) {
  syncTrainingControls(job);
  state.activeJobId = job && !["completed", "failed", "stopped"].includes(job.status) ? job.id : null;
  $("#job-status-badge").textContent = job ? job.status : "Idle";
  if (!job) {
    $("#training-progress-bar").style.width = "0%";
    $("#training-progress-label").textContent = "No active job";
    $("#training-progress-percent").textContent = "0%";
    $("#training-status-card").textContent = "Select a base model and at least one corpus to start.";
    renderJobReports([]);
    renderLossChart([]);
    return;
  }
  const percent = Math.round((job.progress || 0) * 100);
  $("#training-progress-bar").style.width = `${percent}%`;
  $("#training-progress-label").textContent = job.current_model ? `${job.current_model}` : "Preparing";
  $("#training-progress-percent").textContent = `${percent}%`;
  $("#training-status-card").textContent = job.error ? `${job.message}: ${job.error}` : job.message;
  renderJobReports(job.reports || []);
  renderLossChart(lossSeriesFromJob(job));
}

function syncTrainingControls(job) {
  const pauseButton = $("#pause-job-button");
  const resumeButton = $("#resume-job-button");
  const stopButton = $("#stop-job-button");
  if (!job || ["completed", "failed", "stopped"].includes(job.status)) {
    pauseButton.disabled = true;
    pauseButton.hidden = false;
    resumeButton.disabled = true;
    resumeButton.hidden = true;
    stopButton.disabled = true;
    return;
  }

  if (job.status === "paused" || job.pause_requested) {
    pauseButton.disabled = true;
    pauseButton.hidden = true;
    resumeButton.disabled = false;
    resumeButton.hidden = false;
    stopButton.disabled = false;
    return;
  }

  if (job.status === "stopping") {
    pauseButton.disabled = true;
    pauseButton.hidden = false;
    resumeButton.disabled = true;
    resumeButton.hidden = true;
    stopButton.disabled = true;
    return;
  }

  pauseButton.disabled = false;
  pauseButton.hidden = false;
  resumeButton.disabled = true;
  resumeButton.hidden = true;
  stopButton.disabled = false;
}

async function sendTrainingAction(action) {
  if (!state.activeJobId) {
    return;
  }
  const payload = await api(`/api/jobs/${state.activeJobId}/${action}`, { method: "POST" });
  renderJob(payload.job);
}

function renderAnalysis(response) {
  state.lastAnalysis = response;
  const verdict = $("#analysis-verdict");
  verdict.className = "verdict-card";
  const label = response.report.prediction.verdict_label;
  verdict.classList.add(label === "Specific Corpus Signal" ? "good" : "warn");
  verdict.innerHTML = `
    <h3>${response.verdict.title}</h3>
    <p><strong>${label}</strong></p>
    <p>${response.verdict.subtitle}</p>
    <p>${response.verdict.explanation}</p>
  `;

  const highlights = $("#analysis-highlight-cards");
  const summary = response.beginner_summary;
  highlights.innerHTML = `
    <div class="analysis-highlight-card">
      <span class="step-label">Top result</span>
      <strong>${summary.likely_source}</strong>
    </div>
    <div class="analysis-highlight-card">
      <span class="step-label">Confidence</span>
      <strong>${summary.confidence_label}</strong>
    </div>
    <div class="analysis-highlight-card">
      <span class="step-label">Base model check</span>
      <strong>${summary.base_model_note}</strong>
    </div>
    <div class="analysis-highlight-card">
      <span class="step-label">Takeaway</span>
      <strong>${summary.takeaway}</strong>
    </div>
  `;

  const whyList = $("#analysis-why-list");
  whyList.innerHTML = "";
  summary.why_items.forEach((item) => {
    const card = document.createElement("div");
    card.className = "analysis-why-card";
    card.innerHTML = `<p>${item}</p>`;
    whyList.appendChild(card);
  });

  const rankingList = $("#analysis-ranking-list");
  rankingList.innerHTML = "";
  response.comparison_rows.forEach((row) => {
    const card = document.createElement("div");
    card.className = `analysis-ranking-card ${row.rank === 1 ? "is-top" : ""}`;
    card.innerHTML = `
      <span class="step-label">${row.rank_label}</span>
      <strong>${row.display_name}</strong>
      <p>${row.plain_reason}</p>
      <div class="analysis-ranking-meta">
        <span class="badge muted">Lower loss = better match</span>
        <span class="badge muted">Loss ${prettyNumber(row.mean_nll)}</span>
        <span class="badge muted">Gap ${prettyNumber(row.delta_vs_best)}</span>
      </div>
    `;
    rankingList.appendChild(card);
  });

  const tbody = $("#analysis-table tbody");
  tbody.innerHTML = "";
  response.comparison_rows.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.display_name}</td>
      <td>${prettyNumber(row.mean_nll)}</td>
      <td>${prettyNumber(row.perplexity)}</td>
      <td>${prettyNumber(row.delta_vs_best)}</td>
    `;
    tbody.appendChild(tr);
  });

  const pairwise = $("#pairwise-list");
  pairwise.innerHTML = "";
  response.report.pairwise.forEach((item) => {
    const card = document.createElement("div");
    card.className = "pairwise-card";
    card.innerHTML = `
      <p><strong>${item.better_model}</strong> beat ${item.worse_model}</p>
      <p>Mean-loss margin: ${prettyNumber(item.mean_nll_margin)} | Log-prob margin: ${prettyNumber(item.logprob_margin)}</p>
    `;
    pairwise.appendChild(card);
  });

  const tokenPanels = $("#token-panels");
  tokenPanels.innerHTML = "";
  response.token_panels.forEach((panel) => {
    const card = document.createElement("div");
    card.className = "token-card";
    const leadTokens = panel.leading_tokens
      .slice(0, 40)
      .map((token) => `<span class="token ${token.nll > 4 ? "hot" : ""}">${token.token}</span>`)
      .join("");
    const surprising = panel.top_surprising_tokens
      .slice(0, 12)
      .map((token) => `<span class="token hot">${token.token}</span>`)
      .join("");
    card.innerHTML = `
      <h4>${panel.model_name}</h4>
      <p class="small-copy">Leading tokens</p>
      <div class="token-line">${leadTokens}</div>
      <p class="small-copy" style="margin-top:12px;">Most surprising tokens</p>
      <div class="token-line">${surprising}</div>
    `;
    tokenPanels.appendChild(card);
  });
}

function renderAnalysisJob(job) {
  state.activeAnalysisJobId = job && !["completed", "failed"].includes(job.status) ? job.id : null;
  const bar = $("#analysis-progress-bar");
  const label = $("#analysis-progress-label");
  const percentLabel = $("#analysis-progress-percent");
  const verdict = $("#analysis-verdict");
  const analyzeButton = $("#analyze-button");

  if (!job) {
    bar.style.width = "0%";
    label.textContent = "No active analysis";
    percentLabel.textContent = "0%";
    analyzeButton.disabled = false;
    return;
  }

  const percent = Math.round((job.progress || 0) * 100);
  bar.style.width = `${percent}%`;
  label.textContent = job.message || "Analyzing...";
  percentLabel.textContent = `${percent}%`;
  analyzeButton.disabled = job.status === "queued" || job.status === "running";

  if (job.status === "queued" || job.status === "running") {
    verdict.className = "verdict-card warn";
    verdict.innerHTML = `
      <h3>Analysis in progress</h3>
      <p>${job.message}</p>
    `;
    $("#analysis-highlight-cards").innerHTML = "";
    $("#analysis-why-list").innerHTML = "";
    $("#analysis-ranking-list").innerHTML = "";
    return;
  }

  if (job.status === "failed") {
    verdict.className = "verdict-card warn";
    verdict.innerHTML = `
      <h3>Analysis failed</h3>
      <p>${job.error || job.message}</p>
    `;
    $("#analysis-highlight-cards").innerHTML = "";
    $("#analysis-why-list").innerHTML = "";
    $("#analysis-ranking-list").innerHTML = "";
    analyzeButton.disabled = false;
    return;
  }

  if (job.status === "completed" && job.result) {
    renderAnalysis(job.result);
    analyzeButton.disabled = false;
  }
}

async function refreshLibrary() {
  const selectedIds = new Set(state.trainedModels.filter((item) => item.selectedForAnalysis).map((item) => item.id));
  const payload = await api("/api/models/trained");
  state.trainedModels = (payload.models || []).map((item) => ({ ...item, selectedForAnalysis: selectedIds.has(item.id) }));
  state.activeJobId = payload.active_job ? payload.active_job.id : state.activeJobId;
  state.activeAnalysisJobId = payload.active_analysis_job ? payload.active_analysis_job.id : state.activeAnalysisJobId;
  renderTrainedModels();
  renderJob(payload.active_job || null);
  renderAnalysisJob(payload.active_analysis_job || null);
}

async function pollJob(jobId) {
  if (!jobId) {
    return;
  }
  if (state.jobPollTimer) {
    clearInterval(state.jobPollTimer);
  }
  const poll = async () => {
    try {
      const job = await api(`/api/jobs/${jobId}`);
      renderJob(job);
      if (job.status === "completed" || job.status === "failed") {
        clearInterval(state.jobPollTimer);
        state.jobPollTimer = null;
        await refreshLibrary();
      }
    } catch (error) {
      clearInterval(state.jobPollTimer);
      state.jobPollTimer = null;
    }
  };
  await poll();
  state.jobPollTimer = setInterval(poll, 2000);
}

async function pollAnalysisJob(jobId) {
  if (!jobId) {
    return;
  }
  if (state.analysisPollTimer) {
    clearInterval(state.analysisPollTimer);
  }
  const poll = async () => {
    try {
      const job = await api(`/api/analysis/${jobId}`);
      renderAnalysisJob(job);
      if (job.status === "completed" || job.status === "failed") {
        clearInterval(state.analysisPollTimer);
        state.analysisPollTimer = null;
        await refreshLibrary();
      }
    } catch (error) {
      clearInterval(state.analysisPollTimer);
      state.analysisPollTimer = null;
    }
  };
  await poll();
  state.analysisPollTimer = setInterval(poll, 1000);
}

async function boot() {
  state.bootstrap = await api("/api/bootstrap");
  state.selectedBaseModel = state.bootstrap.default_base_model;
  state.selectedProfileId = state.bootstrap.default_profile_id;
  renderBaseModels();
  renderSuggestedCorpora();
  renderProfiles();
  const defaultProfile = state.bootstrap.training_profiles.find((profile) => profile.id === state.selectedProfileId);
  applyProfileSettings(defaultProfile.settings);
  await refreshLibrary();
  if (state.bootstrap.active_job && state.bootstrap.active_job.id) {
    await pollJob(state.bootstrap.active_job.id);
  }
  if (state.bootstrap.active_analysis_job && state.bootstrap.active_analysis_job.id) {
    await pollAnalysisJob(state.bootstrap.active_analysis_job.id);
  }
}

window.addEventListener("DOMContentLoaded", async () => {
  $$(".tab").forEach((tab) => tab.addEventListener("click", () => switchTab(tab.dataset.tab)));

  $("#base-model-select").addEventListener("change", (event) => {
    state.selectedBaseModel = event.target.value;
    $("#base-model-pill").textContent = state.selectedBaseModel;
  });

  $("#model-search-button").addEventListener("click", async () => {
    const query = $("#model-search-input").value.trim();
    const payload = await api(`/api/search/models?q=${encodeURIComponent(query)}`);
    renderModelSearchResults(payload.results || []);
  });

  $("#dataset-search-button").addEventListener("click", async () => {
    const query = $("#dataset-search-input").value.trim();
    const payload = await api(`/api/search/datasets?q=${encodeURIComponent(query)}`);
    renderDatasetSearchResults(payload.results || []);
  });

  $("#dataset-config-select").addEventListener("change", async (event) => {
    if (!state.selectedDataset) {
      return;
    }
    const configValue = event.target.value;
    const configSuffix = configValue ? `&dataset_config=${encodeURIComponent(configValue)}` : "";
    const payload = await api(
      `/api/datasets/inspect?dataset_name=${encodeURIComponent(state.selectedDataset.dataset_name)}${configSuffix}`
    );
    state.selectedDataset.inspection = payload;
    populateSelect("#dataset-split-select", payload.splits, payload.splits[0]);
    populateSelect("#dataset-column-select", payload.columns.length ? payload.columns : [payload.suggested_text_column], payload.suggested_text_column);
  });

  $("#add-corpus-button").addEventListener("click", () => {
    if (!state.selectedDataset) {
      return;
    }
    const corpus = {
      name: $("#corpus-name-input").value.trim() || slugify(state.selectedDataset.label),
      source_type: "dataset",
      dataset_name: state.selectedDataset.dataset_name,
      dataset_config: $("#dataset-config-select").value || null,
      dataset_split: $("#dataset-split-select").value || "train",
      text_column: $("#dataset-column-select").value || "text",
      caution: state.selectedDataset.caution || "",
    };
    state.corpora.push(corpus);
    renderQueue();
  });

  $("#start-training-button").addEventListener("click", async () => {
    if (!state.corpora.length) {
      $("#training-status-card").textContent = "Add at least one corpus before you start training.";
      return;
    }
    $("#training-status-card").textContent = "Starting training job...";
    try {
      const payload = await api("/api/train", {
        method: "POST",
        body: JSON.stringify({
          base_model: state.selectedBaseModel,
          profile_id: state.selectedProfileId,
          corpora: state.corpora,
          settings: collectTrainingSettings(),
        }),
      });
      state.activeJobId = payload.job_id;
      renderJob(payload.job);
      await pollJob(payload.job_id);
    } catch (error) {
      $("#training-status-card").textContent = error.message;
    }
  });

  $("#refresh-library-button").addEventListener("click", refreshLibrary);
  $("#pause-job-button").addEventListener("click", async () => {
    try {
      await sendTrainingAction("pause");
    } catch (error) {
      $("#training-status-card").textContent = error.message;
    }
  });
  $("#resume-job-button").addEventListener("click", async () => {
    try {
      await sendTrainingAction("resume");
    } catch (error) {
      $("#training-status-card").textContent = error.message;
    }
  });
  $("#stop-job-button").addEventListener("click", async () => {
    try {
      await sendTrainingAction("stop");
    } catch (error) {
      $("#training-status-card").textContent = error.message;
    }
  });

  $("#analyze-button").addEventListener("click", async () => {
    const selectedModels = state.trainedModels.filter((item) => item.selectedForAnalysis).map((item) => item.id);
    if (!selectedModels.length) {
      $("#analysis-verdict").textContent = "Select at least one trained adapter first.";
      return;
    }
    try {
      $("#analysis-verdict").className = "verdict-card warn";
      $("#analysis-verdict").innerHTML = "<h3>Starting analysis</h3><p>Preparing selected models...</p>";
      const payload = await api("/api/analyze/start", {
        method: "POST",
        body: JSON.stringify({
          text: $("#analysis-text").value,
          model_ids: selectedModels,
          include_base_model: $("#include-base-checkbox").checked,
          run_neighborhood_test: $("#neighbor-checkbox").checked,
          num_neighbors: Number($("#num-neighbors-input").value || 6),
        }),
      });
      state.activeAnalysisJobId = payload.job_id;
      renderAnalysisJob(payload.job);
      await pollAnalysisJob(payload.job_id);
      switchTab("analyze");
    } catch (error) {
      $("#analysis-verdict").className = "verdict-card warn";
      $("#analysis-verdict").textContent = error.message;
      $("#analyze-button").disabled = false;
    }
  });

  $("#publish-button").addEventListener("click", async () => {
    const modelId = $("#publish-model-select").value;
    const repoId = $("#publish-repo-input").value.trim();
    if (!modelId || !repoId) {
      $("#publish-status").textContent = "Choose a model and repository id before uploading.";
      return;
    }
    $("#publish-status").textContent = "Uploading adapter...";
    try {
      const response = await api("/api/upload", {
        method: "POST",
        body: JSON.stringify({
          model_id: modelId,
          repo_id: repoId,
          private: $("#publish-private-checkbox").checked,
          token: $("#publish-token-input").value.trim() || null,
        }),
      });
      $("#publish-status").innerHTML = `Uploaded successfully. <a href="${response.url}" target="_blank" rel="noreferrer">${response.url}</a>`;
      switchTab("publish");
    } catch (error) {
      $("#publish-status").textContent = error.message;
    }
  });

  await boot();
});

const uploadInput = document.getElementById('dataset-file');
const analyzeButton = document.getElementById('analyze-button');
const statusEl = document.getElementById('status');
const profileEl = document.getElementById('profile-content');
const qualityEl = document.getElementById('quality-content');
const edaEl = document.getElementById('eda-content');
const phase3ExplanationOutput = document.getElementById('explainability-content');
const phase3PredictionOutput = document.getElementById('predictions-content');
const phase2Button = document.getElementById('phase2-button');
const phase2Output = document.getElementById('phase2-output');
const phase3Run = document.getElementById('phase3-run');
const apiStatus = document.getElementById('api-status');
const phase3Buttons = [...document.querySelectorAll('#explainability button, #predictions button')];
let uploadedFileName = null;
let activeRunId = null;

function isValidRunId(runId) {
  return typeof runId === 'string' && /^[a-f0-9]{32}$/i.test(runId);
}

async function checkApiStatus() {
  try {
    const response = await fetch('http://127.0.0.1:8000/health');
    if (!response.ok) throw new Error(`Health check failed with status ${response.status}`);
    apiStatus.textContent = 'Connected';
  } catch {
    apiStatus.textContent = 'Unavailable';
  }
}

checkApiStatus();

function showPhase2(result) {
  phase2Output.replaceChildren();
  const addText = (tag, text) => {
    const node = document.createElement(tag);
    node.textContent = text;
    phase2Output.appendChild(node);
    return node;
  };
  if (result.status !== 'complete') {
    addText('p', result.message || 'Phase 2 could not produce a benchmark.');
    const candidates = result.target_detection?.candidates || [];
    if (candidates.length) addText('pre', JSON.stringify(candidates, null, 2));
    return;
  }
  addText('h3', `Target: ${result.selected_target} (${Math.round((result.target_confidence || 0) * 100)}% confidence)`);
  addText('p', `Problem type: ${result.problem_type.problem_type.replaceAll('_', ' ')}. ${result.problem_type.reasoning}`);
  addText('p', `Features used: ${result.feature_preparation.feature_count} · Excluded: ${Object.keys(result.feature_preparation.excluded_features).length}`);
  if (result.class_imbalance) addText('p', `Class imbalance: ${result.class_imbalance.detected ? 'detected' : 'not detected'} · Train/test: ${result.split.train_rows}/${result.split.test_rows} rows`);
  const table = document.createElement('table');
  const headers = ['Model', 'Cross validation', 'Test metrics'];
  const head = document.createElement('tr');
  headers.forEach(value => { const th = document.createElement('th'); th.textContent = value; head.appendChild(th); });
  table.appendChild(head);
  result.models.forEach(model => {
    const row = document.createElement('tr');
    const cv = model.cross_validation;
    [model.model, `${cv.metric}: ${cv.mean.toFixed(3)} ± ${cv.std.toFixed(3)} (${cv.folds}-fold)`, Object.entries(model.test_metrics).map(([key, value]) => `${key}: ${value.toFixed(3)}`).join(' · ')].forEach(value => {
      const cell = document.createElement('td'); cell.textContent = value; row.appendChild(cell);
    });
    table.appendChild(row);
  });
  phase2Output.appendChild(table);
  addText('h3', `Best baseline: ${result.best_model}`);
  addText('p', `Selection metric: ${result.primary_metric}. Training, cross-validation, and test scores are reported separately.`);
  const excluded = result.feature_preparation.excluded_features;
  if (Object.keys(excluded).length) addText('p', `Excluded features: ${Object.entries(excluded).map(([name, why]) => `${name} (${why})`).join('; ')}`);
}

function showPhase1(result) {
  const profile = result.profiling;
  const overview = profile.dataset;
  const columns = profile.columns;
  document.getElementById('metric-rows').textContent = overview.rows.toLocaleString();
  document.getElementById('metric-columns').textContent = overview.columns.toLocaleString();
  document.getElementById('metric-missing').textContent = columns.reduce((total, column) => total + column.missing_count, 0).toLocaleString();
  document.getElementById('metric-duplicates').textContent = overview.duplicate_rows.toLocaleString();
  document.getElementById('dataset-name').textContent = result.dataset.file_name;

  profileEl.replaceChildren();
  const table = document.createElement('table');
  const header = document.createElement('tr');
  ['Column', 'Inferred type', 'Missing', 'Unique', 'Summary'].forEach(value => {
    const cell = document.createElement('th');
    cell.textContent = value;
    header.appendChild(cell);
  });
  table.appendChild(header);
  columns.forEach(column => {
    const row = document.createElement('tr');
    const summary = column.inferred_type === 'numeric'
      ? `Mean ${column.mean ?? '—'} · Min ${column.min ?? '—'} · Max ${column.max ?? '—'}`
      : `Most frequent ${column.most_frequent ?? '—'}`;
    [column.column, column.inferred_type, column.missing_count, column.unique_count, summary].forEach(value => {
      const cell = document.createElement('td');
      cell.textContent = String(value);
      row.appendChild(cell);
    });
    table.appendChild(row);
  });
  const tableWrap = document.createElement('div');
  tableWrap.className = 'table-wrap';
  tableWrap.appendChild(table);
  profileEl.replaceChildren(tableWrap);

  qualityEl.replaceChildren();
  const issueGroups = Object.entries(result.quality).filter(([, issues]) => Array.isArray(issues) && issues.length);
  if (!issueGroups.length) {
    qualityEl.textContent = 'No data-quality issues detected.';
  } else {
    const list = document.createElement('div');
    list.className = 'quality-list';
    issueGroups.forEach(([category, issues]) => {
      issues.forEach(issue => {
        const item = document.createElement('div');
        item.className = 'quality-item';
        item.textContent = `${category.replaceAll('_', ' ')} · ${issue.column} · ${issue.details}`;
        list.appendChild(item);
      });
    });
    qualityEl.appendChild(list);
  }

  edaEl.replaceChildren();
  const summary = result.eda.summary;
  const summaryText = document.createElement('p');
  summaryText.textContent = `Numeric: ${summary.numeric_columns.join(', ') || 'none'} · Categorical: ${summary.categorical_columns.join(', ') || 'none'} · Date/time: ${summary.datetime_columns.join(', ') || 'none'}`;
  edaEl.appendChild(summaryText);
  if (result.eda.charts.length) {
    const chartList = document.createElement('div');
    chartList.className = 'quality-list';
    result.eda.charts.forEach(chart => {
      const item = document.createElement('div');
      item.className = 'quality-item';
      item.textContent = `${chart.type.replaceAll('_', ' ')} · ${chart.column} · ${chart.path}`;
      chartList.appendChild(item);
    });
    edaEl.appendChild(chartList);
  } else {
    const empty = document.createElement('p');
    empty.className = 'muted';
    empty.textContent = 'No charts available for this dataset.';
    edaEl.appendChild(empty);
  }
  phase2Button.disabled = false;
}

async function analyzeFile() {
  const file = uploadInput.files[0];
  if (!file) {
    statusEl.textContent = 'Please choose a CSV or Excel file first.';
    return;
  }

  activeRunId = null;
  uploadedFileName = null;
  phase2Button.disabled = true;
  phase3Run.textContent = 'Upload a dataset and run Phase 2 to create a new analysis run.';
  phase3Buttons.forEach(button => { button.disabled = true; });
  phase3ExplanationOutput.textContent = 'Explanation methods need a completed saved run.';
  phase3PredictionOutput.textContent = 'A Phase 2 saved run is required.';

  const formData = new FormData();
  formData.append('file', file);
  statusEl.textContent = 'Uploading dataset...';

  try {
    const uploadResponse = await fetch('http://127.0.0.1:8000/upload', {
      method: 'POST',
      body: formData,
    });
    const uploadData = await uploadResponse.json();
    if (!uploadResponse.ok) {
      throw new Error(uploadData.detail || 'Upload failed');
    }
    uploadedFileName = uploadData.file_name;

    statusEl.textContent = 'Dataset uploaded. Running analysis...';

    const analyzeResponse = await fetch(`http://127.0.0.1:8000/analyze?file_name=${encodeURIComponent(uploadData.file_name)}`, {
      method: 'POST',
    });
    const analyzeData = await analyzeResponse.json();
    if (!analyzeResponse.ok) {
      throw new Error(analyzeData.detail || 'Analysis failed');
    }

    showPhase1(analyzeData);
    statusEl.textContent = 'Analysis complete.';
  } catch (error) {
    statusEl.textContent = `Error: ${error.message}`;
  }
}

analyzeButton.addEventListener('click', analyzeFile);

phase2Button.addEventListener('click', async () => {
  if (!uploadedFileName) {
    phase2Output.textContent = 'Upload and analyze a dataset first.';
    return;
  }
  activeRunId = null;
  phase3Run.textContent = 'Phase 2 is running…';
  phase3Buttons.forEach(button => { button.disabled = true; });
  phase3ExplanationOutput.textContent = 'No Phase 3 run yet.';
  phase3PredictionOutput.textContent = 'No Phase 3 run yet.';
  phase2Output.textContent = 'Detecting target and benchmarking baselines...';
  try {
    const chosenTarget = document.getElementById('target-column').value.trim();
    const query = new URLSearchParams({ file_name: uploadedFileName });
    if (chosenTarget) query.set('target', chosenTarget);
    const response = await fetch(`http://127.0.0.1:8000/phase2/analyze?${query}`, { method: 'POST' });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Phase 2 analysis failed');
    showPhase2(result);
    if (result.status === 'complete' && isValidRunId(result.run_id)) {
      activeRunId = result.run_id;
      phase3Run.textContent = `Run ${activeRunId} · ${result.selected_target} · ${result.problem_type.problem_type} · ${result.best_model}`;
      phase3Buttons.forEach(button => { button.disabled = false; });
      phase3ExplanationOutput.textContent = 'Reproducible run saved. Choose a Phase 3 analysis.';
      phase3PredictionOutput.textContent = 'Reproducible run saved. Enter feature changes to run a what-if analysis.';
    } else {
      activeRunId = null;
      phase3Run.textContent = result.status === 'complete'
        ? 'Phase 2 completed, but the API returned a missing or invalid saved-run ID. Restart the current backend and rerun Phase 2.'
        : 'Phase 2 did not produce a completed run.';
      phase3Buttons.forEach(button => { button.disabled = true; });
      phase3ExplanationOutput.textContent = 'A valid saved run is required for explanations.';
      phase3PredictionOutput.textContent = 'A valid saved run is required for scenario analysis.';
    }
  } catch (error) {
    phase2Output.textContent = `Error: ${error.message}`;
    activeRunId = null;
    phase3Run.textContent = 'Phase 2 failed; run it again to create a Phase 3 handoff.';
    phase3Buttons.forEach(button => { button.disabled = true; });
    phase3ExplanationOutput.textContent = 'Phase 2 failed; explanations are unavailable.';
    phase3PredictionOutput.textContent = 'Phase 2 failed; scenario analysis is unavailable.';
  }
});

async function requestPhase3(path, options = {}, output = phase3ExplanationOutput) {
  if (!isValidRunId(activeRunId)) throw new Error('Run Phase 2 first to create a valid saved analysis run.');
  const response = await fetch(`http://127.0.0.1:8000/phase3/${encodeURIComponent(activeRunId)}/${path}`, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || 'Phase 3 request failed');
  showPhase3(data, output);
}

function showPhase3(result, output) {
  output.replaceChildren();
  const addText = (tag, text) => {
    const node = document.createElement(tag);
    node.textContent = text;
    output.appendChild(node);
    return node;
  };
  if (result.method) addText('p', `Method: ${result.method}${result.metric ? ` · Metric: ${result.metric}` : ''}${result.computation_seconds !== undefined ? ` · Runtime: ${result.computation_seconds}s` : ''}`);
  if (result.configuration) {
    const config = result.configuration;
    addText('p', `Configuration: ${config.permutations} permutations · ${config.background_rows} background rows · ${config.estimated_model_predictions} estimated model predictions · seed ${config.seed}`);
  }
  if (result.prediction !== undefined) {
    addText('h3', `Prediction: ${result.prediction}`);
    addText('p', `Baseline output: ${Number(result.baseline_output).toFixed(4)} · Explained output: ${Number(result.explained_output).toFixed(4)} · Scale: ${result.output_scale}`);
    addText('p', `Additivity residual: ${Number(result.additivity_residual).toExponential(3)} · Explained class: ${result.explained_class ?? 'regression output'}`);
    if (result.class_probabilities) addText('p', `Class probabilities: ${Object.entries(result.class_probabilities).map(([name, value]) => `${name}: ${Number(value).toFixed(4)}`).join(' · ')}`);
  }
  if (result.original_prediction !== undefined) {
    addText('h3', `Prediction comparison: ${result.original_prediction} → ${result.modified_prediction}`);
    addText('p', `Difference: ${result.prediction_difference} (${result.difference_semantics}). Scenario: ${result.validation_status}`);
    result.changed_features.forEach(feature => addText('p', `${feature}: ${result.original_input[feature]} → ${result.modified_input[feature]}`));
    if (result.original_class_probabilities) addText('p', `Original class probabilities: ${Object.entries(result.original_class_probabilities).map(([name, value]) => `${name}: ${Number(value).toFixed(4)}`).join(' · ')}`);
    if (result.modified_class_probabilities) addText('p', `Modified class probabilities: ${Object.entries(result.modified_class_probabilities).map(([name, value]) => `${name}: ${Number(value).toFixed(4)}`).join(' · ')}`);
  }
  if (result.pairwise_spearman_mean !== undefined) {
    addText('p', `Rank correlation: ${Number(result.pairwise_spearman_mean).toFixed(3)} ± ${Number(result.pairwise_spearman_std).toFixed(3)} · Top-${result.top_k} overlap: ${Number(result.top_k_overlap_mean).toFixed(3)} ± ${Number(result.top_k_overlap_std).toFixed(3)} across ${result.folds_evaluated} folds.`);
    if (result.rank_variation) addText('p', `Rank SD by feature: ${Object.entries(result.rank_variation).map(([name, value]) => `${name}: ${Number(value.std_rank).toFixed(2)}`).join(' · ')}`);
  }
  if (Array.isArray(result.features) && result.features.length) {
    const table = document.createElement('table');
    const row = document.createElement('tr');
    const ablation = result.features[0].baseline_mean !== undefined;
    const local = result.features[0].contribution !== undefined;
    const headers = ablation ? ['Feature', 'Baseline mean ± SD', 'Ablated mean ± SD', 'Metric change'] : local ? ['Feature', 'Row value', 'Contribution', 'Variation'] : ['Rank', 'Feature', 'Importance mean', 'Variation (SD)'];
    headers.forEach(value => { const cell = document.createElement('th'); cell.textContent = value; row.appendChild(cell); });
    table.appendChild(row);
    result.features.forEach((feature, index) => {
      const tr = document.createElement('tr');
      let values;
      if (ablation) values = [feature.feature, `${feature.baseline_mean.toFixed(4)} ± ${feature.baseline_std.toFixed(4)}`, `${feature.ablated_mean.toFixed(4)} ± ${feature.ablated_std.toFixed(4)}`, feature.metric_change];
      else if (local) values = [feature.feature, feature.value, feature.contribution, feature.std];
      else values = [feature.rank ?? index + 1, feature.feature, feature.mean, feature.std];
      values.forEach(value => {
        const cell = document.createElement('td');
        cell.textContent = typeof value === 'number' ? value.toFixed(4) : String(value);
        tr.appendChild(cell);
      });
      table.appendChild(tr);
    });
    output.appendChild(table);
  }
  if (Array.isArray(result.fold_rankings)) result.fold_rankings.forEach((ranking, index) => addText('p', `Fold ${index + 1} ranking: ${ranking.join(' → ')}`));
  if (result.interpretation) addText('p', result.interpretation);
  if (result.limitations?.length) addText('p', `Limitations: ${result.limitations.join(' ')}`);
  if (!output.childElementCount) addText('pre', JSON.stringify(result, null, 2));
}

function bindPhase3(buttonId, path, bodyFactory, output = phase3ExplanationOutput) {
  document.getElementById(buttonId).addEventListener('click', async () => {
    output.textContent = 'Running analysis…';
    try {
      const body = bodyFactory ? bodyFactory() : null;
      await requestPhase3(path, body ? { method: 'POST', body: JSON.stringify(body) } : {}, output);
    } catch (error) {
      output.textContent = `Error: ${error.message}`;
    }
  });
}

bindPhase3('global-importance-button', 'global-importance');
bindPhase3('local-explanation-button', 'local-explanation', () => ({ row_index: Number(document.getElementById('phase3-row').value) }));
bindPhase3('what-if-button', 'what-if', () => ({
  row_index: Number(document.getElementById('phase3-row').value),
  changes: JSON.parse(document.getElementById('what-if-changes').value),
}), phase3PredictionOutput);
bindPhase3('ablation-button', 'ablation', () => ({ max_features: 5 }));
bindPhase3('stability-button', 'stability');

const menuToggle = document.getElementById('menu-toggle');
const sidebar = document.querySelector('.sidebar');
menuToggle.addEventListener('click', () => {
  const isOpen = sidebar.classList.toggle('open');
  menuToggle.setAttribute('aria-expanded', String(isOpen));
});

document.querySelectorAll('nav a[href^="#"]').forEach(link => {
  link.addEventListener('click', () => {
    document.querySelectorAll('nav a').forEach(item => item.classList.toggle('active', item === link));
    document.getElementById('page-title').textContent = link.querySelector('span').textContent;
    sidebar.classList.remove('open');
    menuToggle.setAttribute('aria-expanded', 'false');
  });
});

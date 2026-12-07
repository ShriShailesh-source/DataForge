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
const evaluationOutput = document.getElementById('evaluation-content');
const phase3Run = document.getElementById('phase3-run');
const apiStatus = document.getElementById('api-status');
const phase3Buttons = [...document.querySelectorAll('#explainability button, #predictions button')];
let uploadedFileName = null;
let activeRunId = null;
let activeInputSchema = null;
let workflowGeneration = 0;
const phase3OutputVersions = new WeakMap();

async function loadRunSchema(runId) {
  activeInputSchema = null;
  const container = document.getElementById('what-if-schema-controls');
  if (!container) return;
  container.replaceChildren();
  container.textContent = 'Loading saved-run feature schema…';
  const response = await fetch(`http://127.0.0.1:8000/phase3/${encodeURIComponent(runId)}/input-schema`);
  const schema = await response.json();
  if (!response.ok) throw new Error(schema.detail || 'Could not load saved-run feature schema');
  if (activeRunId !== runId || schema.run_id !== runId) return;
  container.replaceChildren();
  activeInputSchema = schema;
  schema.features.forEach(feature => {
    const label = make('label', 'scenario-field', feature.name);
    let control;
    if (feature.type === 'boolean') {
      control = make('input'); control.type = 'checkbox';
    } else if (feature.type === 'categorical') {
      control = make('select');
      feature.values.forEach(value => { const option = make('option', '', value); option.value = value; control.appendChild(option); });
    } else {
      control = make('input'); control.type = feature.type === 'date' ? 'date' : 'number';
      if (feature.type === 'numeric') { control.min = feature.min; control.max = feature.max; control.step = 'any'; control.value = feature.median ?? ''; }
    }
    control.dataset.feature = feature.name;
    control.dataset.userEdited = 'false';
    const markEdited = () => { control.dataset.userEdited = 'true'; };
    control.addEventListener('input', markEdited);
    control.addEventListener('change', markEdited);
    label.appendChild(control); container.appendChild(label);
  });
  if (!schema.features.length) container.textContent = 'This saved model has no editable input features.';
}

function parseWhatIfJson(id, label) {
  const raw = document.getElementById(id)?.value.trim();
  if (!raw || raw === '{}') return {};
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new Error(label + ' must contain valid JSON.');
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(label + ' must be a JSON object.');
  }
  return parsed;
}

function currentWhatIfChanges() {
  const schemaChanges = new Map();
  if (activeInputSchema?.run_id === activeRunId) {
    document.querySelectorAll('#what-if-schema-controls [data-feature]').forEach(control => {
      if (control.dataset.userEdited !== 'true') return;
      const feature = activeInputSchema.features.find(item => item.name === control.dataset.feature);
      if (!feature) throw new Error('The selected run feature schema is no longer current. Reload the run schema.');
      const value = feature.type === 'boolean' ? control.checked : feature.type === 'numeric' ? Number(control.value) : control.value;
      schemaChanges.set(feature.name, value);
    });
  }

  const jsonInputs = [
    ['what-if-json-input', 'Feature changes JSON'],
    ['what-if-advanced-json', 'Advanced JSON input'],
  ].map(([id, label]) => ({ label, values: parseWhatIfJson(id, label) }));
  const changes = Object.create(null);
  schemaChanges.forEach((value, name) => { changes[name] = value; });
  const jsonSources = new Map();
  jsonInputs.forEach(({ label, values }) => {
    Object.entries(values).forEach(([name, value]) => {
      if (schemaChanges.has(name)) {
        throw new Error('Feature "' + name + '" is set in both schema controls and JSON input. Edit it in only one place.');
      }
      if (jsonSources.has(name)) {
        throw new Error('Feature "' + name + '" is set in both JSON inputs. Edit it in only one place.');
      }
      jsonSources.set(name, label);
      changes[name] = value;
    });
  });
  if (!Object.keys(changes).length) throw new Error('Select or enter at least one feature change.');
  return changes;
}
function renderEvidenceInsights(target, groups) {
  const output = document.getElementById('insights-content');
  if (!output) return;
  output.replaceChildren();
  const lines = [];
  const quality = groups.phase1?.quality;
  if (quality) {
    for (const item of quality.missing_values || []) lines.push(`Missingness · ${item.column}: ${item.affected_rows} rows (${Number(item.percentage).toFixed(1)}%).`);
    for (const item of quality.outliers || []) lines.push(`Outlier check · ${item.column}: ${item.affected_rows} values outside the IQR rule; review in context.`);
    for (const item of quality.constant_columns || []) lines.push(`No variation · ${item.column} has one observed value.`);
  }
  const benchmark = groups.phase2;
  if (benchmark?.status === 'complete') {
    const best = benchmark.models.find(item => item.model === benchmark.best_model);
    if (best) lines.push(`Model selection · ${best.model} ranked best on ${benchmark.primary_metric}; CV mean ${best.cross_validation.mean.toPrecision(4)} (SD ${best.cross_validation.std.toPrecision(3)}). This compares tested baselines only.`);
    if (best && best.cross_validation.std > Math.abs(best.cross_validation.mean) * .25) lines.push(`Validation variation · ${best.model} has substantial fold-to-fold variation; interpret its average score cautiously.`);
  }
  const explanation = groups.explanation;
  if (explanation?.features?.length && explanation.features[0].mean !== undefined) lines.push(`Predictive importance · ${explanation.features[0].feature} ranked highest by ${explanation.method}; this is not causal evidence.`);
  if (explanation?.pairwise_spearman_mean != null) lines.push(`Explanation stability · mean fold ranking correlation ${Number(explanation.pairwise_spearman_mean).toFixed(3)} across ${explanation.folds_evaluated} folds; this is not prediction accuracy.`);
  if (!lines.length) { output.textContent = 'Insights will appear when the corresponding analyses return evidence.'; return; }
  lines.forEach(line => output.appendChild(make('p', 'insight-item', line)));
}

function isValidRunId(runId) {
  return typeof runId === 'string' && /^[a-f0-9]{32}$/i.test(runId);
}

function make(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = String(text);
  return node;
}

function renderBars(parent, title, rows, { label, value, variation = null } = {}) {
  if (!rows.length) return;
  parent.appendChild(make('h3', 'visual-title', title));
  const max = Math.max(1e-12, ...rows.map(value));
  const list = make('div', 'metric-bars');
  rows.forEach(row => {
    const item = make('div', 'metric-bar-row');
    const heading = make('div', 'metric-bar-heading');
    heading.appendChild(make('span', '', label(row)));
    heading.appendChild(make('b', '', `${Number(value(row)).toPrecision(4)}${variation ? ` ± ${Number(variation(row)).toPrecision(3)}` : ''}`));
    const track = make('div', 'frequency-track');
    const fill = make('i', 'frequency-fill');
    fill.style.width = `${Math.max(1, Math.abs(value(row)) / max * 100)}%`;
    fill.title = `${label(row)}: ${value(row)}`;
    track.appendChild(fill);
    item.appendChild(heading);
    item.appendChild(track);
    list.appendChild(item);
  });
  parent.appendChild(list);
}

function renderVisualSummary(summary) {
  const root = document.getElementById('eda-content');
  root.replaceChildren();
  const select = make('select', 'visual-feature-select');
  select.setAttribute('aria-label', 'Select feature to visualize');
  summary.features.forEach((feature, index) => {
    const option = make('option', '', feature.column);
    option.value = String(index);
    select.appendChild(option);
  });
  const chart = make('div', 'visual-chart');
  root.append(select, chart);
  const draw = () => {
    chart.replaceChildren();
    const feature = summary.features[Number(select.value)];
    if (!feature) { chart.appendChild(make('p', 'muted', 'No features to visualize.')); return; }
    chart.appendChild(make('h3', 'visual-title', feature.column));
    if (feature.kind === 'numeric') {
      const values = feature.histogram;
      if (!values.length) { chart.appendChild(make('p', 'muted', 'No non-missing numeric values.')); return; }
      const bars = make('div', 'bar-chart');
      const max = Math.max(1, ...values.map(bin => bin.count));
      values.forEach(bin => {
        const item = make('div', 'bar-item');
        item.title = `${bin.start.toPrecision(4)}–${bin.end.toPrecision(4)}: ${bin.count}`;
        const bar = make('i', 'bar'); bar.style.height = `${Math.max(2, bin.count / max * 100)}%`;
        item.appendChild(bar);
        bars.appendChild(item);
      });
      chart.appendChild(bars);
      chart.appendChild(make('p', 'muted', `Mean ${feature.statistics.mean.toPrecision(4)} · Median ${feature.statistics['50%'].toPrecision(4)} · SD ${feature.statistics.std?.toPrecision(4) ?? '—'} · Missing ${feature.missing_count}`));
    } else {
      const list = make('div', 'frequency-list');
      const max = Math.max(1, ...feature.top_categories.map(row => row.count));
      feature.top_categories.forEach(row => {
        const item = make('div', 'frequency-item');
        const label = make('span', '', `${row.value} · ${row.percentage.toFixed(1)}%`);
        const track = make('div', 'frequency-track'); const fill = make('i', 'frequency-fill');
        fill.style.width = `${row.count / max * 100}%`; track.appendChild(fill);
        item.append(label, track); list.appendChild(item);
      });
      if (feature.other_count) list.appendChild(make('p', 'muted', `${feature.other_count} additional records outside top categories`));
      chart.append(list, make('p', 'muted', `${feature.unique_count} unique · ${feature.missing_count} missing`));
    }
  };
  select.addEventListener('change', draw);
  draw();
  const numeric = summary.features.filter(item => item.kind === 'numeric');
  if (numeric.length > 1) {
    const heat = make('div', 'correlation-grid');
    heat.style.gridTemplateColumns = `repeat(${numeric.length + 1}, minmax(72px, 1fr))`;
    heat.appendChild(make('b', 'correlation-cell label', 'Pearson · correlation, not causation'));
    numeric.forEach(item => heat.appendChild(make('b', 'correlation-cell label', item.column)));
    numeric.forEach(row => {
      heat.appendChild(make('b', 'correlation-cell label', row.column));
      numeric.forEach(col => {
        const value = summary.correlation[row.column]?.[col.column];
        const cell = make('span', 'correlation-cell', value == null ? '—' : Number(value).toFixed(2));
        const strength = value == null ? 0 : Math.abs(value);
        cell.style.backgroundColor = value == null ? 'var(--panel2)' : `rgba(${value < 0 ? '255,130,144' : '124,156,255'},${0.12 + strength * 0.55})`;
        cell.title = `${row.column} × ${col.column}: ${value == null ? 'insufficient data' : Number(value).toFixed(5)}`;
        heat.appendChild(cell);
      });
    });
    root.appendChild(make('h3', 'visual-title', 'Feature correlation'));
    root.appendChild(heat);
  }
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
  renderBars(phase2Output, `Baseline comparison · ${result.primary_metric}`, result.models, {
    label: model => `${model.model}${model.model === result.best_model ? ' · selected' : ''}`,
    value: model => model.cross_validation.mean,
    variation: model => model.cross_validation.std,
  });
  addText('h3', `Best baseline: ${result.best_model}`);
  addText('p', `Selection metric: ${result.primary_metric}. Training, cross-validation, and test scores are reported separately.`);
  const excluded = result.feature_preparation.excluded_features;
  if (Object.keys(excluded).length) addText('p', `Excluded features: ${Object.entries(excluded).map(([name, why]) => `${name} (${why})`).join('; ')}`);
}

function showEvaluation(result) {
  evaluationOutput.replaceChildren();
  evaluationOutput.className = 'evaluation-summary';
  const add = (parent, tag, className, text) => {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    parent.appendChild(node);
    return node;
  };

  if (result.status !== 'complete') {
    evaluationOutput.className = 'empty-state';
    evaluationOutput.textContent = result.message || 'A completed benchmark is required for evaluation diagnostics.';
    return;
  }

  const selected = result.models?.find(model => model.model === result.best_model);
  const cv = selected?.cross_validation;
  const metric = (result.primary_metric || cv?.metric || '').split(/\s+/)[0];
  const heldOut = selected?.test_metrics?.[metric];
  if (!selected || !cv || !Number.isFinite(cv.mean) || !Number.isFinite(cv.std) || !Number.isFinite(heldOut)) {
    evaluationOutput.className = 'empty-state';
    evaluationOutput.textContent = 'Evaluation diagnostics are unavailable in this benchmark response.';
    return;
  }

  const grid = add(evaluationOutput, 'div', 'evaluation-grid', '');
  const variability = Math.abs(cv.mean) > 1e-12
    ? (cv.std / Math.abs(cv.mean) * 100).toFixed(1) + '% of the cross-validation mean'
    : 'not defined because the cross-validation mean is zero';
  const stability = add(grid, 'article', 'evaluation-card', '');
  add(stability, 'span', 'evaluation-label', 'Cross-validation spread');
  add(stability, 'strong', 'evaluation-value', variability);
  add(stability, 'small', 'evaluation-detail', cv.folds + '-fold ' + cv.metric + ' validation');

  const denominator = Math.abs(cv.mean);
  const gap = denominator > 1e-12 ? Math.abs(heldOut - cv.mean) / denominator * 100 : null;
  const direction = heldOut > cv.mean ? 'higher' : heldOut < cv.mean ? 'lower' : 'equal to';
  const gapText = gap === null
    ? 'difference cannot be normalized against a zero mean'
    : gap.toFixed(1) + '% ' + direction + ' than the cross-validation mean';
  const holdout = add(grid, 'article', 'evaluation-card', '');
  add(holdout, 'span', 'evaluation-label', 'Held-out comparison');
  add(holdout, 'strong', 'evaluation-value', gapText);
  add(holdout, 'small', 'evaluation-detail', metric + ' on the test split');

  const split = add(grid, 'article', 'evaluation-card', '');
  add(split, 'span', 'evaluation-label', 'Evaluation split');
  add(split, 'strong', 'evaluation-value', result.split.test_rows.toLocaleString() + ' held-out rows');
  add(split, 'small', 'evaluation-detail', result.split.train_rows.toLocaleString() + ' training rows');

  add(evaluationOutput, 'p', 'evaluation-note', 'Diagnostics are calculated from the selected baseline’s existing validation and test results. Detailed model scores remain in Automated ML.');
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
  if (result.visuals?.features) renderVisualSummary(result.visuals);
  renderEvidenceInsights(null, { phase1: result });
  phase2Button.disabled = false;
}

async function analyzeFile() {
  const file = uploadInput.files[0];
  if (!file) {
    statusEl.textContent = 'Please choose a CSV or Excel file first.';
    return;
  }

  const generation = ++workflowGeneration;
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
  evaluationOutput.className = 'empty-state';
  evaluationOutput.textContent = 'Waiting for a new benchmark.';

  try {
    const uploadResponse = await fetch('http://127.0.0.1:8000/upload', {
      method: 'POST',
      body: formData,
    });
    const uploadData = await uploadResponse.json();
    if (!uploadResponse.ok) {
      throw new Error(uploadData.detail || 'Upload failed');
    }
    if (generation !== workflowGeneration) return;
    uploadedFileName = uploadData.file_name;

    statusEl.textContent = 'Dataset uploaded. Running analysis...';

    const analyzeResponse = await fetch(`http://127.0.0.1:8000/analyze?file_name=${encodeURIComponent(uploadData.file_name)}`, {
      method: 'POST',
    });
    const analyzeData = await analyzeResponse.json();
    if (!analyzeResponse.ok) {
      throw new Error(analyzeData.detail || 'Analysis failed');
    }
    if (generation !== workflowGeneration) return;

    showPhase1(analyzeData);
    statusEl.textContent = 'Analysis complete.';
  } catch (error) {
    if (generation !== workflowGeneration) return;
    statusEl.textContent = `Error: ${error.message}`;
  }
}

analyzeButton.addEventListener('click', analyzeFile);

phase2Button.addEventListener('click', async () => {
  if (!uploadedFileName) {
    phase2Output.textContent = 'Upload and analyze a dataset first.';
    return;
  }
  const generation = ++workflowGeneration;
  const fileName = uploadedFileName;
  activeRunId = null;
  phase3Run.textContent = 'Phase 2 is running…';
  phase3Buttons.forEach(button => { button.disabled = true; });
  phase3ExplanationOutput.textContent = 'No Phase 3 run yet.';
  phase3PredictionOutput.textContent = 'No Phase 3 run yet.';
  phase2Output.textContent = 'Detecting target and benchmarking baselines...';
  evaluationOutput.className = 'empty-state';
  evaluationOutput.textContent = 'Calculating cross-validation and held-out diagnostics...';
  try {
    const chosenTarget = document.getElementById('target-column').value.trim();
    const query = new URLSearchParams({ file_name: fileName });
    if (chosenTarget) query.set('target', chosenTarget);
    const response = await fetch(`http://127.0.0.1:8000/phase2/analyze?${query}`, { method: 'POST' });
    const result = await response.json();
    if (generation !== workflowGeneration || uploadedFileName !== fileName) return;
    if (!response.ok) throw new Error(result.detail || 'Phase 2 analysis failed');
    showPhase2(result);
    showEvaluation(result);
    renderEvidenceInsights(null, { phase2: result });
    if (result.status === 'complete' && isValidRunId(result.run_id)) {
      activeRunId = result.run_id;
      await loadRunSchema(activeRunId);
      if (generation !== workflowGeneration || activeRunId !== result.run_id) return;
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
    if (generation !== workflowGeneration || uploadedFileName !== fileName) return;
    phase2Output.textContent = `Error: ${error.message}`;
    evaluationOutput.className = 'empty-state';
    evaluationOutput.textContent = 'Evaluation unavailable: ' + error.message;
    activeRunId = null;
    phase3Run.textContent = 'Phase 2 failed; run it again to create a Phase 3 handoff.';
    phase3Buttons.forEach(button => { button.disabled = true; });
    phase3ExplanationOutput.textContent = 'Phase 2 failed; explanations are unavailable.';
    phase3PredictionOutput.textContent = 'Phase 2 failed; scenario analysis is unavailable.';
  }
});

async function requestPhase3(path, options = {}, output = phase3ExplanationOutput) {
  if (!isValidRunId(activeRunId)) throw new Error('Run Phase 2 first to create a valid saved analysis run.');
  const runId = activeRunId;
  const generation = workflowGeneration;
  const outputVersion = (phase3OutputVersions.get(output) || 0) + 1;
  phase3OutputVersions.set(output, outputVersion);
  const isCurrent = () => activeRunId === runId
    && workflowGeneration === generation
    && phase3OutputVersions.get(output) === outputVersion;
  let response;
  let data;
  try {
    response = await fetch(`http://127.0.0.1:8000/phase3/${encodeURIComponent(runId)}/${path}`, {
      ...options,
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    });
    data = await response.json();
  } catch (error) {
    if (!isCurrent()) return;
    throw error;
  }
  if (!isCurrent()) return;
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
    if (result.features[0].contribution !== undefined) {
      const extent = Math.max(1e-12, ...result.features.map(item => Math.abs(item.contribution)));
      const waterfall = make('div', 'waterfall');
      result.features.forEach(item => {
        const row = make('div', 'waterfall-row');
        row.appendChild(make('span', '', item.feature));
        const track = make('div', 'waterfall-track');
        const bar = make('i', `waterfall-bar ${item.contribution >= 0 ? 'positive' : 'negative'}`);
        bar.style.width = `${Math.max(2, Math.abs(item.contribution) / extent * 100)}%`;
        bar.title = `Contribution ${Number(item.contribution).toPrecision(5)}`;
        track.appendChild(bar);
        row.appendChild(track);
        row.appendChild(make('b', '', Number(item.contribution).toPrecision(4)));
        waterfall.appendChild(row);
      });
      output.appendChild(make('p', 'muted', `Baseline ${Number(result.baseline_output).toPrecision(5)} → prediction ${Number(result.explained_output).toPrecision(5)} · additivity residual ${Number(result.additivity_residual).toExponential(2)} · ${result.method}`));
      output.appendChild(waterfall);
    } else if (result.features[0].mean !== undefined) {
      renderBars(output, result.method || 'Feature importance', [...result.features].sort((a, b) => b.mean - a.mean), { label: item => `#${item.rank} ${item.feature}`, value: item => item.mean, variation: item => item.std });
    } else if (result.features[0].metric_change !== undefined) {
      renderBars(output, `Feature ablation · ${result.metric}`, result.features, { label: item => `${item.feature} · Δ ${item.metric_change}`, value: item => Math.abs(item.metric_change) });
    }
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
  changes: currentWhatIfChanges(),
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

const uploadInput = document.getElementById('dataset-file');
const analyzeButton = document.getElementById('analyze-button');
const statusEl = document.getElementById('status');
const overviewEl = document.getElementById('overview');
const qualityEl = document.getElementById('quality-summary');
const reportEl = document.getElementById('report-output');
const phase2Button = document.getElementById('phase2-button');
const phase2Output = document.getElementById('phase2-output');
let uploadedFileName = null;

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

async function analyzeFile() {
  const file = uploadInput.files[0];
  if (!file) {
    statusEl.textContent = 'Please choose a CSV or Excel file first.';
    return;
  }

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

    overviewEl.textContent = JSON.stringify(analyzeData.report.dataset_overview, null, 2);
    qualityEl.textContent = JSON.stringify(analyzeData.quality, null, 2);
    reportEl.textContent = JSON.stringify({
      key_observations: analyzeData.report.key_observations,
      transformation_log: analyzeData.report.cleaning_transformation_log,
      charts: analyzeData.eda.charts,
    }, null, 2);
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
  phase2Output.textContent = 'Detecting target and benchmarking baselines...';
  try {
    const chosenTarget = document.getElementById('target-column').value.trim();
    const query = new URLSearchParams({ file_name: uploadedFileName });
    if (chosenTarget) query.set('target', chosenTarget);
    const response = await fetch(`http://127.0.0.1:8000/phase2/analyze?${query}`, { method: 'POST' });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Phase 2 analysis failed');
    showPhase2(result);
  } catch (error) {
    phase2Output.textContent = `Error: ${error.message}`;
  }
});
a
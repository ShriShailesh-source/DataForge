const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

class Element {
  constructor(id = '') {
    this.id = id;
    this.children = [];
    this.listeners = {};
    this.disabled = false;
    this.style = {};
    this.dataset = {};
    this.value = '0';
    this._text = '';
    this.classList = { toggle: () => true, remove: () => {} };
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
  get childElementCount() { return this.children.length; }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  setAttribute() {}
  querySelector() { return new Element('span'); }
  appendChild(child) { this.children.push(child); return child; }
  append(...children) { children.forEach(child => this.appendChild(child)); }
  replaceChildren(...children) { this._text = ''; this.children = children; }
}

function frontend() {
  const elements = new Map();
  const getElementById = id => {
    if (!elements.has(id)) elements.set(id, new Element(id));
    return elements.get(id);
  };
  const phase3Buttons = ['global-importance-button', 'local-explanation-button', 'what-if-button', 'ablation-button', 'stability-button'].map(getElementById);
  const document = {
    getElementById,
    querySelector: selector => selector === '.sidebar' ? new Element('sidebar') : null,
    querySelectorAll: selector => {
      if (selector === '#explainability button, #predictions button') return phase3Buttons;
      if (selector === '#what-if-schema-controls [data-feature]') {
        const controls = [];
        const visit = node => node.children.forEach(child => {
          if (child.dataset?.feature) controls.push(child);
          visit(child);
        });
        visit(getElementById('what-if-schema-controls'));
        return controls;
      }
      return [];
    },
    createElement: tag => new Element(tag),
  };
  const context = { document, console, URLSearchParams, FormData: class { append() {} }, fetch: async () => { throw new Error('Unexpected fetch'); } };
  const source = fs.readFileSync(path.join(__dirname, '..', 'app.js'), 'utf8');
  vm.runInNewContext(source, context, { filename: 'frontend/app.js' });
  getElementById('what-if-json-input').value = '{}';
  getElementById('what-if-advanced-json').value = '{}';
  vm.runInContext(`activeRunId = '${'a'.repeat(32)}'`, context);
  return { context, getElementById };
}

async function click(context, element) {
  await element.listeners.click();
}

test('renders Phase 1 results in the dashboard and enables Phase 2', async () => {
  const { context, getElementById } = frontend();
  getElementById('dataset-file').files = [{ name: 'sample.csv' }];
  context.fetch = async url => String(url).endsWith('/upload')
    ? { ok: true, json: async () => ({ file_name: 'sample.csv' }) }
    : { ok: true, json: async () => ({
      dataset: { file_name: 'sample.csv' },
      profiling: {
        dataset: { rows: 4, columns: 2, duplicate_rows: 1 },
        columns: [
          { column: 'signal', inferred_type: 'numeric', missing_count: 1, unique_count: 3, mean: 2, min: 1, max: 3 },
          { column: 'target', inferred_type: 'categorical', missing_count: 0, unique_count: 2, most_frequent: 'yes' },
        ],
      },
      quality: { missing_values: [{ column: 'signal', details: 'Missing values detected.' }] },
      eda: { summary: { numeric_columns: ['signal'], categorical_columns: ['target'], datetime_columns: [] }, charts: [{ type: 'numeric_distribution', column: 'signal', path: 'reports/signal_dist.png' }] },
    }) };

  await click(context, getElementById('analyze-button'));

  assert.equal(getElementById('metric-rows').textContent, '4');
  assert.equal(getElementById('metric-columns').textContent, '2');
  assert.equal(getElementById('metric-missing').textContent, '1');
  assert.equal(getElementById('metric-duplicates').textContent, '1');
  assert.match(getElementById('profile-content').textContent, /signal/);
  assert.match(getElementById('quality-content').textContent, /Missing values detected/);
  assert.match(getElementById('eda-content').textContent, /numeric distribution/);
  assert.equal(getElementById('phase2-button').disabled, false);
  assert.equal(getElementById('status').textContent, 'Analysis complete.');
});

test('renders global, local, stability and date what-if results', async () => {
  const { context, getElementById } = frontend();
  let response;
  context.fetch = async () => response;
  response = { ok: true, json: async () => ({ method: 'held-out grouped permutation importance', features: [{ rank: 1, feature: 'signal', mean: 0.42, std: 0.03 }], limitations: [] }) };
  await click(context, getElementById('global-importance-button'));
  assert.match(getElementById('explainability-content').textContent, /signal/);
  assert.match(getElementById('explainability-content').textContent, /0\.4200/);

  response = { ok: true, json: async () => ({ method: 'sampled Shapley', prediction: 21, baseline_output: 19, explained_output: 21, additivity_residual: 0, output_scale: 'model prediction', configuration: { permutations: 16, background_rows: 16, estimated_model_predictions: 100, seed: 42 }, features: [{ feature: 'event_date', value: 'derived date features', contribution: 2, std: 0.2 }] }) };
  await click(context, getElementById('local-explanation-button'));
  assert.match(getElementById('explainability-content').textContent, /event_date/);
  assert.match(getElementById('explainability-content').textContent, /Prediction: 21/);
  assert.match(getElementById('explainability-content').textContent, /16 permutations · 16 background rows · 100 estimated model predictions · seed 42/);

  getElementById('what-if-json-input').value = '{"event_date":"2024-02-29"}';
  response = { ok: true, json: async () => ({ original_prediction: 21, modified_prediction: 23, prediction_difference: 2, difference_semantics: 'modified minus original prediction', original_input: { event_date: '2020-01-01' }, modified_input: { event_date: '2024-02-29' }, changed_features: ['event_date'], validation_status: 'valid', empirical_support: {} }) };
  await click(context, getElementById('what-if-button'));
  assert.match(getElementById('predictions-content').textContent, /2020-01-01 → 2024-02-29/);

  response = { ok: true, json: async () => ({ method: 'matched-fold stability', pairwise_spearman_mean: 0.9, pairwise_spearman_std: 0.1, top_k_overlap_mean: 0.8, top_k_overlap_std: 0.1, top_k: 3, folds_evaluated: 3 }) };
  await click(context, getElementById('stability-button'));
  assert.match(getElementById('explainability-content').textContent, /Rank correlation/);

  response = { ok: true, json: async () => ({ method: 'matched-fold retraining', features: [{ feature: 'signal', baseline_mean: 0.8, baseline_std: 0.02, ablated_mean: 0.6, ablated_std: 0.04, metric_change: -0.2 }] }) };
  await click(context, getElementById('ablation-button'));
  assert.match(getElementById('explainability-content').textContent, /Ablated mean/);
  assert.match(getElementById('explainability-content').textContent, /signal/);
});

test('renders a useful response when explanation results are missing', async () => {
  const { context, getElementById } = frontend();
  context.fetch = async () => ({ ok: true, json: async () => ({ method: 'permutation', features: [], limitations: ['No feature rows returned'] }) });
  await click(context, getElementById('global-importance-button'));
  assert.match(getElementById('explainability-content').textContent, /No feature rows returned/);
});

test('renders API error responses in the Phase 3 panel', async () => {
  const { context, getElementById } = frontend();
  context.fetch = async () => ({ ok: false, json: async () => ({ detail: 'Invalid date value' }) });
  getElementById('what-if-json-input').value = '{"event_date":"bad"}';
  await click(context, getElementById('what-if-button'));
  assert.equal(getElementById('predictions-content').textContent, 'Error: Invalid date value');
});

test('hands classification and regression run IDs from Phase 2 to Phase 3 unchanged', async t => {
  for (const [kind, runId] of [['binary_classification', 'a'.repeat(32)], ['regression', 'b'.repeat(32)]]) {
    await t.test(kind, async () => {
      const { context, getElementById } = frontend();
      vm.runInContext("uploadedFileName = 'fixture.csv'", context);
      const requests = [];
      context.fetch = async url => {
        requests.push(String(url));
        if (String(url).includes('/phase2/analyze?')) {
          return { ok: true, json: async () => ({
            status: 'complete', run_id: runId, selected_target: 'target', target_confidence: .9,
            problem_type: { problem_type: kind, reasoning: 'test type' },
            feature_preparation: { feature_count: 1, excluded_features: {} },
            class_imbalance: null, split: { train_rows: 96, test_rows: 24 },
            models: [{ model: 'Baseline', cross_validation: { metric: kind === 'regression' ? 'rmse' : 'f1_weighted', mean: .8, std: .1, folds: 5 }, test_metrics: { score: .8 } }],
            best_model: 'Baseline', primary_metric: kind === 'regression' ? 'rmse (minimize)' : 'f1_weighted (maximize)',
          }) };
        }
        return { ok: true, json: async () => ({ method: 'test', features: [] }) };
      };

      await click(context, getElementById('phase2-button'));
      assert.match(getElementById('phase3-run').textContent, new RegExp(runId));
      assert.equal(getElementById('global-importance-button').disabled, false);
      getElementById('what-if-json-input').value = '{"signal": 1}';
      for (const [button, action] of [
        ['global-importance-button', 'global-importance'],
        ['local-explanation-button', 'local-explanation'],
        ['what-if-button', 'what-if'],
        ['ablation-button', 'ablation'],
        ['stability-button', 'stability'],
      ]) {
        await click(context, getElementById(button));
        assert.equal(requests.at(-1), `http://127.0.0.1:8000/phase3/${runId}/${action}`);
      }
    });
  }
});

test('renders nonduplicative classification and regression evaluation diagnostics', async t => {
  for (const [kind, cvMean, cvStd, testScore, metric, direction, expectedGap] of [
    ['classification', .8, .04, .76, 'f1_weighted', 'lower', '5.0'],
    ['regression', 100, 5, 104, 'rmse', 'higher', '4.0'],
  ]) {
    await t.test(kind, async () => {
      const { context, getElementById } = frontend();
      const runId = kind === 'classification' ? 'c'.repeat(32) : 'd'.repeat(32);
      vm.runInContext("uploadedFileName = 'fixture.csv'", context);
      context.fetch = async url => {
        if (String(url).includes('/phase2/analyze?')) return { ok: true, json: async () => ({
          status: 'complete',
          run_id: runId,
          selected_target: 'target',
          target_confidence: .9,
          problem_type: { problem_type: kind === 'classification' ? 'binary_classification' : 'regression', reasoning: 'test task' },
          feature_preparation: { feature_count: 1, excluded_features: {} },
          class_imbalance: null,
          best_model: 'Baseline',
          primary_metric: metric + (kind === 'classification' ? ' (maximize)' : ' (minimize)'),
          models: [{ model: 'Baseline', cross_validation: { metric, mean: cvMean, std: cvStd, folds: 5 }, test_metrics: { [metric]: testScore } }],
          split: { train_rows: 96, test_rows: 24 },
        }) };
        return { ok: true, json: async () => ({ run_id: runId, features: [] }) };
      };

      await click(context, getElementById('phase2-button'));
      const evaluation = getElementById('evaluation-content').textContent;
      assert.match(evaluation, /Cross-validation spread/);
      assert.match(evaluation, /5-fold/);
      assert.match(evaluation, new RegExp(expectedGap + '% ' + direction + ' than the cross-validation mean'));
      assert.match(evaluation, /24 held-out rows/);
      assert.doesNotMatch(evaluation, new RegExp(String(testScore) + '\\.000'));
      assert.match(evaluation, /Detailed model scores remain in Automated ML/);
    });
  }
});
test('keeps Phase 3 disabled for missing or malformed Phase 2 run IDs', async t => {
  for (const runId of [undefined, 'short-id']) {
    await t.test(String(runId), async () => {
      const { context, getElementById } = frontend();
      vm.runInContext("uploadedFileName = 'fixture.csv'", context);
      context.fetch = async () => ({ ok: true, json: async () => ({
        status: 'complete', run_id: runId, selected_target: 'target', target_confidence: .9,
        problem_type: { problem_type: 'regression', reasoning: 'test type' },
        feature_preparation: { feature_count: 1, excluded_features: {} },
        class_imbalance: null, split: { train_rows: 96, test_rows: 24 },
        models: [{ model: 'Baseline', cross_validation: { metric: 'rmse', mean: 1, std: .1, folds: 5 }, test_metrics: { score: 1 } }],
        best_model: 'Baseline', primary_metric: 'rmse (minimize)',
      }) });

      await click(context, getElementById('phase2-button'));
      assert.match(getElementById('phase3-run').textContent, /missing or invalid saved-run ID/);
      assert.equal(getElementById('global-importance-button').disabled, true);
    });
  }
});


test('ignores stale Phase 3 results after the active run changes', async () => {
  const { context, getElementById } = frontend();
  let resolveResponse;
  context.fetch = () => new Promise(resolve => { resolveResponse = resolve; });

  const pending = getElementById('global-importance-button').listeners.click();
  vm.runInContext(`activeRunId = '${'b'.repeat(32)}'; workflowGeneration++`, context);
  resolveResponse({ ok: true, json: async () => ({
    method: 'stale response marker',
    features: [{ rank: 1, feature: 'old_dataset_feature', mean: 0.9, std: 0.1 }],
  }) });
  await pending;

  assert.doesNotMatch(getElementById('explainability-content').textContent, /stale response marker|old_dataset_feature/);
});

test('ignores a stale Phase 2 response after a newer dataset is selected', async () => {
  const { context, getElementById } = frontend();
  vm.runInContext("uploadedFileName = 'older.csv'", context);
  let resolveResponse;
  context.fetch = () => new Promise(resolve => { resolveResponse = resolve; });

  const pending = getElementById('phase2-button').listeners.click();
  getElementById('phase3-run').textContent = 'New dataset selected.';
  vm.runInContext("uploadedFileName = 'newer.csv'; workflowGeneration++", context);
  resolveResponse({ ok: true, json: async () => ({ status: 'complete', run_id: 'a'.repeat(32) }) });
  await pending;

  assert.equal(getElementById('phase3-run').textContent, 'New dataset selected.');
  assert.equal(getElementById('global-importance-button').disabled, true);
});


test('uses the exact correlation matrix column count', async () => {
  const { context, getElementById } = frontend();
  getElementById('dataset-file').files = [{ name: 'sample.csv' }];
  context.fetch = async url => String(url).endsWith('/upload')
    ? { ok: true, json: async () => ({ file_name: 'sample.csv' }) }
    : { ok: true, json: async () => ({
      dataset: { file_name: 'sample.csv' },
      profiling: { dataset: { rows: 2, columns: 2, duplicate_rows: 0 }, columns: [] },
      quality: {},
      eda: { charts: [], summary: { numeric_columns: ['signal', 'noise'], categorical_columns: [], datetime_columns: [] } },
      visuals: {
        features: [
          { column: 'signal', kind: 'numeric', histogram: [], statistics: {}, missing_count: 0 },
          { column: 'noise', kind: 'numeric', histogram: [], statistics: {}, missing_count: 0 },
        ],
        correlation: { signal: { signal: 1, noise: 0.5 }, noise: { signal: 0.5, noise: 1 } },
      },
    }) };

  await click(context, getElementById('analyze-button'));
  const findGrid = element => element.className === 'correlation-grid'
    ? element
    : element.children.map(findGrid).find(Boolean);
  const correlationGrid = findGrid(getElementById('eda-content'));
  assert.equal(correlationGrid.style.gridTemplateColumns, 'repeat(3, minmax(72px, 1fr))');
});


test('removes schema loading text after controls render', async () => {
  const { context, getElementById } = frontend();
  const runId = 'a'.repeat(32);
  vm.runInContext(`activeRunId = '${runId}'`, context);
  const container = getElementById('what-if-schema-controls');
  context.fetch = async () => ({ ok: true, json: async () => ({
    run_id: runId,
    features: [{ name: 'signal', type: 'numeric', min: 0, max: 10, median: 5 }],
  }) });

  await context.loadRunSchema(runId);

  assert.doesNotMatch(container.textContent, /Loading saved-run feature schema/);
  assert.match(container.textContent, /signal/);
});

test('what-if controls and JSON inputs use unique, named HTML IDs', () => {
  const markup = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
  const ids = [...markup.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]);
  assert.equal(ids.length, new Set(ids).size);
  assert.match(markup, /id="what-if-schema-controls"/);
  assert.match(markup, /id="what-if-json-input"/);
  assert.match(markup, /id="what-if-advanced-json"/);
});

test('submits values entered in the Advanced JSON textarea', async () => {
  const { context, getElementById } = frontend();
  const requests = [];
  context.fetch = async (url, options) => {
    requests.push({ url: String(url), body: JSON.parse(options.body) });
    return { ok: true, json: async () => ({
      original_prediction: 1,
      modified_prediction: 2,
      prediction_difference: 1,
      difference_semantics: 'modified minus original prediction',
      original_input: { signal: 0, group: 'north' },
      modified_input: { signal: 42, group: 'south' },
      changed_features: ['signal', 'group'],
      validation_status: 'valid',
    }) };
  };
  getElementById('what-if-json-input').value = '{}';
  getElementById('what-if-advanced-json').value = '{"signal":42,"group":"south"}';

  await click(context, getElementById('what-if-button'));

  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, 'http://127.0.0.1:8000/phase3/' + 'a'.repeat(32) + '/what-if');
  assert.deepEqual(requests[0].body.changes, { signal: 42, group: 'south' });
});

test('shows a validation error and sends no request for malformed Advanced JSON', async () => {
  const { context, getElementById } = frontend();
  let requestCount = 0;
  context.fetch = async () => { requestCount += 1; throw new Error('Should not submit malformed JSON'); };
  getElementById('what-if-json-input').value = '{}';
  getElementById('what-if-advanced-json').value = '{"signal":';

  await click(context, getElementById('what-if-button'));

  assert.equal(requestCount, 0);
  assert.equal(getElementById('predictions-content').textContent, 'Error: Advanced JSON input must contain valid JSON.');
});

test('submits edited schema controls and rejects conflicting JSON values', async () => {
  const { context, getElementById } = frontend();
  const runId = 'a'.repeat(32);
  const requests = [];
  context.fetch = async (url, options = {}) => {
    if (String(url).endsWith('/input-schema')) return { ok: true, json: async () => ({
      run_id: runId,
      features: [
        { name: 'signal', type: 'numeric', min: 0, max: 20, median: 5 },
        { name: 'group', type: 'categorical', values: ['north', 'south'] },
      ],
    }) };
    requests.push(JSON.parse(options.body));
    return { ok: true, json: async () => ({
      original_prediction: 1,
      modified_prediction: 2,
      prediction_difference: 1,
      difference_semantics: 'modified minus original prediction',
      original_input: { signal: 1, group: 'north' },
      modified_input: { signal: 12, group: 'south' },
      changed_features: ['signal', 'group'],
      validation_status: 'valid',
    }) };
  };

  await context.loadRunSchema(runId);
  const controls = context.document.querySelectorAll('#what-if-schema-controls [data-feature]');
  const signal = controls.find(control => control.dataset.feature === 'signal');
  const group = controls.find(control => control.dataset.feature === 'group');
  signal.value = '12';
  signal.listeners.input();
  group.value = 'south';
  group.listeners.change();
  getElementById('what-if-json-input').value = '{}';
  getElementById('what-if-advanced-json').value = '{}';

  await click(context, getElementById('what-if-button'));
  assert.deepEqual(requests[0].changes, { signal: 12, group: 'south' });

  getElementById('what-if-advanced-json').value = '{"signal":13}';
  await click(context, getElementById('what-if-button'));
  assert.equal(requests.length, 1);
  assert.equal(getElementById('predictions-content').textContent, 'Error: Feature "signal" is set in both schema controls and JSON input. Edit it in only one place.');
});
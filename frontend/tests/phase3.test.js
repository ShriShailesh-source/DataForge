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
    this.value = '0';
    this._text = '';
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
  get childElementCount() { return this.children.length; }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  appendChild(child) { this.children.push(child); return child; }
  replaceChildren(...children) { this._text = ''; this.children = children; }
}

function frontend() {
  const elements = new Map();
  const getElementById = id => {
    if (!elements.has(id)) elements.set(id, new Element(id));
    return elements.get(id);
  };
  const phase3Buttons = ['global-importance-button', 'local-explanation-button', 'what-if-button', 'ablation-button', 'stability-button'].map(getElementById);
  const document = { getElementById, querySelectorAll: () => phase3Buttons, createElement: tag => new Element(tag) };
  const context = { document, console, URLSearchParams, FormData: class {}, fetch: async () => { throw new Error('Unexpected fetch'); } };
  const source = fs.readFileSync(path.join(__dirname, '..', 'app.js'), 'utf8');
  vm.runInNewContext(source, context, { filename: 'frontend/app.js' });
  vm.runInContext(`activeRunId = '${'a'.repeat(32)}'`, context);
  return { context, getElementById };
}

async function click(context, element) {
  await element.listeners.click();
}

test('renders global, local, stability and date what-if results', async () => {
  const { context, getElementById } = frontend();
  let response;
  context.fetch = async () => response;
  response = { ok: true, json: async () => ({ method: 'held-out grouped permutation importance', features: [{ rank: 1, feature: 'signal', mean: 0.42, std: 0.03 }], limitations: [] }) };
  await click(context, getElementById('global-importance-button'));
  assert.match(getElementById('phase3-output').textContent, /signal/);
  assert.match(getElementById('phase3-output').textContent, /0\.4200/);

  response = { ok: true, json: async () => ({ method: 'sampled Shapley', prediction: 21, baseline_output: 19, explained_output: 21, additivity_residual: 0, output_scale: 'model prediction', features: [{ feature: 'event_date', value: 'derived date features', contribution: 2, std: 0.2 }] }) };
  await click(context, getElementById('local-explanation-button'));
  assert.match(getElementById('phase3-output').textContent, /event_date/);
  assert.match(getElementById('phase3-output').textContent, /Prediction: 21/);

  getElementById('what-if-changes').value = '{"event_date":"2024-02-29"}';
  response = { ok: true, json: async () => ({ original_prediction: 21, modified_prediction: 23, prediction_difference: 2, difference_semantics: 'modified minus original prediction', original_input: { event_date: '2020-01-01' }, modified_input: { event_date: '2024-02-29' }, changed_features: ['event_date'], validation_status: 'valid', empirical_support: {} }) };
  await click(context, getElementById('what-if-button'));
  assert.match(getElementById('phase3-output').textContent, /2020-01-01 → 2024-02-29/);

  response = { ok: true, json: async () => ({ method: 'matched-fold stability', pairwise_spearman_mean: 0.9, pairwise_spearman_std: 0.1, top_k_overlap_mean: 0.8, top_k_overlap_std: 0.1, top_k: 3, folds_evaluated: 3 }) };
  await click(context, getElementById('stability-button'));
  assert.match(getElementById('phase3-output').textContent, /Rank correlation/);

  response = { ok: true, json: async () => ({ method: 'matched-fold retraining', features: [{ feature: 'signal', baseline_mean: 0.8, baseline_std: 0.02, ablated_mean: 0.6, ablated_std: 0.04, metric_change: -0.2 }] }) };
  await click(context, getElementById('ablation-button'));
  assert.match(getElementById('phase3-output').textContent, /Ablated mean/);
  assert.match(getElementById('phase3-output').textContent, /signal/);
});

test('renders a useful response when explanation results are missing', async () => {
  const { context, getElementById } = frontend();
  context.fetch = async () => ({ ok: true, json: async () => ({ method: 'permutation', features: [], limitations: ['No feature rows returned'] }) });
  await click(context, getElementById('global-importance-button'));
  assert.match(getElementById('phase3-output').textContent, /No feature rows returned/);
});

test('renders API error responses in the Phase 3 panel', async () => {
  const { context, getElementById } = frontend();
  context.fetch = async () => ({ ok: false, json: async () => ({ detail: 'Invalid date value' }) });
  getElementById('what-if-changes').value = '{"event_date":"bad"}';
  await click(context, getElementById('what-if-button'));
  assert.equal(getElementById('phase3-output').textContent, 'Error: Invalid date value');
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
      getElementById('what-if-changes').value = '{"signal": 1}';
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

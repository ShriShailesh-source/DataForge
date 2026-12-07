# DataForge

DataForge is a deterministic Python-based data profiling, exploratory analysis, and baseline ML benchmarking engine.

## What is implemented

- CSV and Excel ingestion
- Schema inference
- Dataset profiling
- Data-quality checks for missingness, duplicates, constant columns, and suspicious numerical values
- Conservative cleaning with transformation logging
- EDA chart generation
- Structured final report output
- FastAPI backend with a minimal browser UI
- Phase 2 target ranking, problem-type detection, leakage-safe preprocessing, and baseline model benchmarking

## Project structure

- backend/app/ - FastAPI app and analysis modules
- backend/app/ml/ - Phase 2 target detection and sklearn benchmark pipeline
- backend/tests/ - pytest coverage for Phase 1 behavior
- frontend/ - minimal browser upload interface
- datasets/ - uploaded datasets
- reports/ - generated EDA charts
- README.md - setup and run instructions

## Setup

From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the backend

```bash
uvicorn backend.app.main:app --reload
```

Then open:

- http://127.0.0.1:8000/docs
- http://127.0.0.1:8000 for the root status endpoint

## Browser UI

Open the frontend file directly in a browser or serve it from a simple static server:

```bash
python -m http.server 8001 --directory frontend
```

Then visit:

- http://127.0.0.1:8001/index.html

## Example Python usage

```python
from backend.app.ingestion.loader import load_dataset
from backend.app.profiling.profile import profile_dataset
from backend.app.quality.quality import run_quality_checks
from backend.app.cleaning.cleaner import clean_dataset
from backend.app.eda.eda import generate_eda
from backend.app.reports.report import generate_report

result = load_dataset("datasets/sample.csv")
df = result["dataframe"]
profile = profile_dataset(df)
quality = run_quality_checks(df)
cleaned = clean_dataset(df, remove_duplicates=True, fill_missing=True)
eda = generate_eda(df)
report = generate_report(df)
```

## Phase 2: target detection and ML benchmarks

Phase 2 builds on the Phase 1 dataset loader and adds deterministic, heuristic target ranking. Column names, label cardinality, uniqueness, and identifier signals contribute to a confidence score. The system selects only a sufficiently confident top candidate with a clear margin; otherwise it returns `No sufficiently reliable target detected.` You can supply a target explicitly through the API or browser UI.

Numeric targets with a small set of repeated values are treated as encoded classification labels. Other numeric targets with many distinct values are treated as regression targets; ambiguous cases are returned as uncertain. Feature preparation excludes constant and identifier-like columns, extracts year/month/day/day-of-week from date fields, imputes missing values, scales numeric values, and one-hot encodes nominal categories. All learned transforms are kept inside sklearn pipelines and fitted within training folds only.

The default split is 80/20 with random seed 42. Classification uses stratification when each class has enough examples, reports class distribution and imbalance, and uses weighted F1 as its primary metric. Regression reports MAE, RMSE, and R², selecting by lowest RMSE. Baselines are logistic regression, decision tree, and random forest for classification; ridge, decision tree, and random forest for regression. Five-fold CV is used when dataset size and class counts permit.

After uploading a dataset (or running Phase 1), run `POST /phase2/analyze?file_name=sample.csv`. Optional parameters are `target`, `test_size` (0.1–0.5), and `random_state`. Results are available at `/phase2/targets`, `/phase2/problem-type`, `/phase2/features`, `/phase2/benchmark`, `/phase2/best-model`, and `/phase2/report`, with the same `file_name` query parameter. The browser UI has a Phase 2 panel and optional target override.

Known Phase 2 limitations: this is a small set of baseline estimators, with no hyperparameter search, time-aware split, or high-cardinality encoding strategy. Heuristic detection can be uncertain, especially for small or unusually structured datasets. Benchmarks require at least 10 rows and two examples per class. Feature exclusion heuristics inspect the full dataset before splitting, so the pipeline should not be described as completely leakage-proof.

## Phase 3: explainability and reproducible runs

Phase 3 uses the exact winning fitted preprocessing-plus-estimator pipeline from Phase 2. Every completed Phase 2 benchmark now stores a reproducible run and adds `run_id` to its response. `POST /phase3/analyze` is also available to run the Phase 2 benchmark and create the same artifact.

### Run lifecycle and artifacts

The application generates a unique 32-character run ID. It stores trusted application-generated artifacts under `artifacts/runs/<run_id>/` (override the root with `DATAFORGE_RUNS_DIR`):

- `metadata.json`: dataset SHA-256, timestamp, target, problem type, selected model/configuration, preprocessing/split/CV configuration, package versions, feature groups and run status.
- `metrics.json`: the Phase 2 benchmark result.
- `feature_mapping.json`: original feature groups and their engineered inputs.
- `model.joblib`: the fitted pipeline plus train/evaluation data and matched CV fold indices required by Phase 3.

Writes stage in a temporary directory and rename into the run directory after serialization. The API loads artifacts only from the application-owned run directory. Joblib is a pickle-based format: artifacts must remain trusted and must never be loaded from user uploads. The artifact includes dataset rows from the training and held-out splits; protect the artifacts directory accordingly.

### Phase 3 API

- `POST /phase3/analyze?file_name=...&target=...` runs Phase 2 and persists the run.
- `GET /phase3/{run_id}/summary` returns provenance and benchmark metadata.
- `GET /phase3/{run_id}/global-importance?repeats=10&seed=42` computes repeated grouped permutation importance on held-out evaluation rows using weighted F1 for classification or negative RMSE scoring for regression.
- `POST /phase3/{run_id}/local-explanation` accepts `{"row_index": 0, "permutations": 32, "background_rows": 24, "seed": 42}`. It reports a predicted output, baseline output, class probabilities where available, grouped sampled Shapley contributions, additivity residual, and runtime. The output is a probability of the predicted class for classifiers and the prediction value for regressors.
- `POST /phase3/{run_id}/what-if` accepts `{"row_index": 0, "changes": {"age": 40}}`. Numeric changes must be finite and within the training range; categorical changes must have been observed in training. Original date/time columns can be edited with a valid date string (prefer ISO `YYYY-MM-DD`); their year, month, day, and weekday inputs are regenerated together. The response displays the original and modified raw input dates and compares predictions from the same saved fitted pipeline. Derived date parts are not independently editable. Older saved artifacts without raw input rows can still analyze existing features but cannot provide original date text.
- `POST /phase3/{run_id}/ablation` accepts optional `features` and `max_features` (1–10). It retrains the selected estimator configuration without each original feature group on the exact same saved CV folds and reports baseline/ablated mean, standard deviation, metric delta and runtime.
- `GET /phase3/{run_id}/stability?repeats=3&top_k=5&seed=42` refits on matched CV folds and reports pairwise Spearman rank correlation and top-k overlap for grouped permutation importance.

Unknown runs, corrupted artifacts, unsupported operations, and invalid values return explicit HTTP errors. The browser Phase 3 panel becomes available after a completed Phase 2 run and displays the corresponding real API result. API routes can also be explored at `/docs`.

### Interpretation and limitations

Permutation importance measures held-out score reduction after shuffling a feature group. Correlated features can divide or distort importance. Local explanations use a bounded, model-agnostic sampled Shapley estimator over original feature groups with training rows as the background; this is not the SHAP package’s TreeExplainer, and sampling/background choices plus feature dependence affect attributions. Contributions explain model outputs, not causes. What-if outputs describe how this fitted model responds to edited values; they do not guarantee real-world outcomes. Scenario validation checks feature types, known categories, univariate numeric ranges, and flags unusual joint combinations using a sampled nearest-neighbour heuristic; that heuristic is not a domain-validity guarantee. Explanation stability measures ranking variability, which is distinct from prediction accuracy. Local, global, and stability requests enforce feature-count/operation limits and run synchronously. Large ablations or datasets may still need background job handling later.

### Tests and research evaluation

Run backend tests with `pytest backend/tests -q` and the dependency-free frontend renderer checks with `node --test frontend/tests/phase3.test.js`. The suite includes artifact reload and prediction consistency, classification and regression responses, unsupported explanations, missing Phase 3 results, API errors, and valid/invalid original-date scenarios. On Windows installations where scikit-learn intermittently fails while initializing its bundled OpenMP `vcomp140.dll` during pytest collection (WinError 1114), no dependency change is needed: use `python -c "import sklearn, pytest, sys; sys.exit(pytest.main(['backend/tests', '-q']))"` to load scikit-learn before pytest. This is an environment/runtime workaround; it does not mask test failures. The synthetic research suite covers strong and weak signal, correlated redundant inputs, nonlinear signal, irrelevant noise, categorical signal, missing values, and a target-derived proxy. Run it with `python -m backend.evaluation.phase3_research --rows 400 --seed 42 --output reports/phase3_research_results.json`; it records runtime and Python `tracemalloc` peak (excluding native-library memory).

Run the public benchmark procedure with `python -m backend.evaluation.public_benchmarks --seed 42 --output backend/evaluation/results/phase3_public_benchmarks.json`. It uses scikit-learn's local breast cancer classification and diabetes regression datasets, without external downloads, and records selected-model test/CV metrics, grouped global permutation importance, explanation stability, and runtime in JSON. The stored result is one reproducible seed/configuration run; runtime depends on the machine and software environment. These small, curated datasets do not establish generalization to production data, and feature importance/stability depend on the fitted model and sampled rows. No broader scientific or uniqueness claim follows from this benchmark.

## Tests

Run the test suite:

```bash
pytest backend/tests -q
```

## Notes

- Raw uploads are preserved and never overwritten.
- Cleaning is conservative and all changes are recorded in a transformation log.
- Phase 2 is deterministic Python code; no LLM or autonomous decision agent is used.

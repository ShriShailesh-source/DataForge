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

Known limitations: this is a small set of baseline estimators, with no hyperparameter search, time-aware split, high-cardinality encoding strategy, explainability, or causal analysis. Heuristic detection can be uncertain, especially for small or unusually structured datasets. Benchmarks require at least 10 rows and two examples per class.

## Tests

Run the test suite:

```bash
pytest backend/tests -q
```

## Notes

- Raw uploads are preserved and never overwritten.
- Cleaning is conservative and all changes are recorded in a transformation log.
- Phase 2 is deterministic Python code; no LLM or autonomous decision agent is used.

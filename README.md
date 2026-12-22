# 🚀 MLCLI – Build ML Pipelines. Talk to Your Data.

MLCLI is a modular toolkit that automates full machine learning workflows and lets you interact with your data through a CLI, a Streamlit app, or directly from Python. The central engine (`mlengine`) is independent of Click, Streamlit and Groq.

## Python API (Milestone 1)

```python
from MLtool import ExperimentConfig, MLCLIPipeline

config = ExperimentConfig(
    task="classification",      # "classification" | "regression" | "auto"
    dataset="data.csv",
    target="churn",
    test_size=0.2,
    metric="recall",
)
result = MLCLIPipeline(config).run()

result.metrics             # Metrics (dict + attribute access, e.g. result.metrics.recall)
result.model               # Fitted scikit-learn estimator
result.preprocessing       # PreprocessingResult (transformer, columns, steps, features)
result.feature_importance  # dict feature -> normalized importance, sorted
result.execution_time      # ExecutionTimer (total_seconds, stage_timings)
result.status              # "success"
```

Prediction on new data (DataFrame, CSV path, dict or list of records):

```python
predictions = MLCLIPipeline(config).run()  # or reuse the fitted pipeline
pipe = MLCLIPipeline(config)
result = pipe.run()
pipe.predict(new_df)
pipe.predict_proba(new_df)               # classification only

loaded = MLCLIPipeline.from_artifact(result.artifact_path)
```

## Engine architecture

| Module | Responsibility |
| --- | --- |
| `mlengine/config.py` | Single `ExperimentConfig` object with validation |
| `mlengine/data.py` | CSV loading, target validation, dataset summary |
| `mlengine/datasets.py` | Managed dataset resources: upload, validation, profiling, target detection, preview, versioning and metadata |
| `mlengine/preprocessing.py` | Configurable feature engineering, missing-value handling, encoding, scaling, outlier handling, feature selection and inspectable reports |
| `mlengine/imbalance.py` | Class imbalance handling applied to training data only (`class_weight`, oversampling, undersampling, SMOTE) |
| `mlengine/training.py` | Candidate models, cross-validation selection, feature importance |
| `mlengine/evaluation.py` | Consistent classification/regression metrics |
| `mlengine/prediction.py` | Prediction and probability inference |
| `mlengine/pipeline.py` | `MLCLIPipeline` orchestrating all stages |
| `mlengine/result.py` | `PipelineResult`, `PreprocessingResult`, `ExecutionTimer`, `Metrics` |
| `mlengine/errors.py` | Meaningful domain errors per stage |
| `mlengine/logging_utils.py` | Structured JSON logs for every stage |

## Managed datasets (Milestone 2)

CSV files can be uploaded into a managed, versioned dataset store instead of
being passed as loose file paths. The default store lives in `.mlcli/datasets`
and can be changed with `MLCLI_DATASET_DIR` or `DatasetStore(root=...)`.

### CLI

```bash
# 2.1 Upload (validates first; each upload creates a new version)
python Click.py dataset upload customer_churn.csv --name customer_churn

# 2.2 Validate a CSV file or a managed version
python Click.py dataset validate customer_churn.csv
python Click.py dataset validate customer_churn --version v1

# 2.3 Profile: missing values, distributions, duplicates, detected columns
python Click.py dataset profile customer_churn

# 2.4 Detect possible target columns
python Click.py dataset targets customer_churn

# 2.5 Preview rows and column info
python Click.py dataset preview customer_churn --rows 5

# 2.6 Versioning and 2.7 Metadata
python Click.py dataset versions customer_churn
python Click.py dataset info customer_churn --version v2
python Click.py dataset list
```

Every `dataset` command supports `--json` for machine-readable output.
`profile` renders a summary like:

```text
customer_churn.csv (v2)
12,000 rows · 18 columns
Validated

  Features:          18
  Missing values:    8%
  Duplicate rows:    142
  Target classes:    2

Detected columns
Column         Type  Missing  Unique
-------------  ----  -------  ------
age            Integer
monthly_spend  Float
contract_type  Categorical
churn          Boolean
```

### Python API

```python
from mlengine import DatasetStore, ExperimentConfig, MLCLIPipeline

store = DatasetStore()  # or DatasetStore("path/to/store")
version = store.upload("customer_churn.csv", name="customer_churn")
version.version_label      # "v1"
version.sha256             # SHA-256 of the stored CSV
version.schema             # inferred columns and types
version.uploaded_at        # UTC upload timestamp
version.profile            # missing values, distributions, duplicates

store.validate("customer_churn", version=1)
store.profile("customer_churn", version=1)
store.detect_targets("customer_churn")       # ranked target candidates
store.preview("customer_churn", rows=5)      # rows + column information
store.list_versions("customer_churn")
store.load("customer_churn", version=1)      # pandas DataFrame

# Use a managed dataset (latest or a specific version) in a pipeline
config = ExperimentConfig(
    task="auto",
    dataset="customer_churn@v2",   # or dataset="customer_churn", dataset_version=2
    target="churn",
    save_model=False,
)
result = MLCLIPipeline(config).run()
```

Managed dataset names may be passed to `ml-run` directly:
`python Click.py ml-run customer_churn@v2 churn -t 0.2`.

## Configurable preprocessing (Milestone 3)

Every preprocessing stage is configurable through `ExperimentConfig` (and
matching `ml-run` flags), fitted on the training split only, and applied to the
test/validation split through the same fitted pipeline.

```python
config = ExperimentConfig(
    task="classification",
    dataset="customer_churn.csv",
    target="churn",
    # Missing values
    numeric_strategy="median",          # mean | median | most_frequent | constant
    categorical_strategy="most_frequent",
    # Encoding and scaling
    categorical_encoding="onehot",      # onehot | ordinal
    numeric_scaler="standard",          # standard | minmax | robust | none
    scale_numeric=True,
    # Duplicate handling (before train/test split to prevent leakage)
    duplicate_strategy="drop",          # drop | keep
    # Outliers (bounds learned on training data)
    outlier_method="iqr",               # none | iqr | zscore
    outlier_action="clip",              # detect | clip | none
    outlier_threshold=None,             # IQR multiplier (default 1.5) or Z threshold (default 3.0)
    # Feature selection
    feature_selection="variance",       # none | variance | univariate | mutual_info
    feature_selection_k=None,           # optional k for univariate/mutual_info
    feature_selection_threshold=0.0,
    # Class imbalance (training data only)
    imbalance_strategy="none",          # none | class_weight | oversample | undersample | smote
    # Feature engineering
    extract_date_features=True,
    date_cyclical_features=False,
    text_features=False,
    text_vectorizer="count",            # count | tfidf
    max_text_features=100,
    interaction_features=False,
    test_size=0.2,
)
result = MLCLIPipeline(config).run()

# Show exactly what transformations were applied
print(result.preprocessing.format_report())
print(result.preprocessing_report)       # same report as a property
result.show_preprocessing()             # prints and returns the report
```

Example output:

```text
Preprocessing Pipeline

[✓] Missing values detected: 12 missing value(s) in 1 column(s) (income: 12)
[✓] Numerical imputation: Median
[✓] Categorical imputation: Most Frequent
[✓] Categorical encoding: One-Hot
[✓] Feature scaling: StandardScaler
[✓] Outlier detection: IQR (3 found, clipped 3)
[✓] Feature selection: Variance threshold (10/12 features kept)
[✓] Feature engineering: date features (1)
[✓] Duplicate handling: removed 2 duplicate row(s)
[✓] Class imbalance handling: Random oversampling (96 -> 120 rows)
[✓] Train/Test split: 80/20 (train=96, test=24, stratified)
[✓] Leakage prevention: fit on training data, applied through the same pipeline
```

Structured metadata is also available on `result.preprocessing`:
`missing_values`, `duplicates`, `outliers`, `feature_selection`,
`imbalance_handling`, `split`, `leakage_prevention`, `settings` and `checklist`.
Preprocessing (including feature selection and outlier bounds) is fitted on
`X_train` only; the test split is transformed with that fitted object and is
never used for fitting or class resampling.

CLI example:

```bash
python Click.py ml-run data.csv churn \
  --numeric-strategy median \
  --categorical-encoding onehot \
  --numeric-scaler standard \
  --outlier-method iqr --outlier-action clip \
  --feature-selection variance \
  --imbalance-strategy oversample
```

## Tests

```bash
pytest -q tests
```

## Demo Usage

### CLI

```bash
python Click.py ml-run <data_path|dataset[@version]> <target_column> --test-size 0.2 --metric recall
python Click.py data-run <data_path|dataset[@version]> <target_column> -k <GROQ_API_KEY>
```

### Streamlit Web App

```bash
streamlit run app.py
```

## 🧰 Tech Stack
Core engine: scikit-learn, pandas, numpy, joblib <br>
Optional components: Click, Streamlit, Dask, Groq, plotext

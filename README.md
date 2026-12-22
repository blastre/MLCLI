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
| `mlengine/preprocessing.py` | Date/text feature engineering, imputation, encoding, scaling |
| `mlengine/training.py` | Candidate models, cross-validation selection, feature importance |
| `mlengine/evaluation.py` | Consistent classification/regression metrics |
| `mlengine/prediction.py` | Prediction and probability inference |
| `mlengine/pipeline.py` | `MLCLIPipeline` orchestrating all stages |
| `mlengine/result.py` | `PipelineResult`, `PreprocessingResult`, `ExecutionTimer`, `Metrics` |
| `mlengine/errors.py` | Meaningful domain errors per stage |
| `mlengine/logging_utils.py` | Structured JSON logs for every stage |

## Tests

```bash
pytest -q tests
```

## Demo Usage

### CLI

```bash
python Click.py ml-run <data_path> <target_column> --test-size 0.2 --metric recall
python Click.py data-run <data_path> <target_column> -k <GROQ_API_KEY>
```

### Streamlit Web App

```bash
streamlit run app.py
```

## 🧰 Tech Stack
Core engine: scikit-learn, pandas, numpy, joblib <br>
Optional components: Click, Streamlit, Dask, Groq, plotext

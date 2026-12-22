import json
import os

import pandas as pd
import pytest
from click.testing import CliRunner

import Click as mlcli_click
from mlengine import (
    DatasetManager,
    DatasetNotFoundError,
    DatasetStore,
    DatasetValidationError,
    DatasetVersionError,
    ExperimentConfig,
    MLCLIPipeline,
    detect_targets,
    infer_logical_type,
    load_dataset,
    profile_dataframe,
    resolve_dataset_path,
    upload_dataset,
    validate_csv,
)


@pytest.fixture
def churn_frame():
    return pd.DataFrame(
        {
            "customer_id": list(range(1, 9)),
            "age": [25, 40, 35, 50, 29, 44, 31, 38],
            "monthly_spend": [10.5, 20.0, 30.2, 99.9, 15.1, 45.5, 22.3, 50.0],
            "contract_type": [
                "monthly",
                "yearly",
                "monthly",
                "two-year",
                "monthly",
                "yearly",
                "monthly",
                "two-year",
            ],
            "churn": ["true", "false", "false", "true", "false", "true", "false", "false"],
        }
    )


@pytest.fixture
def churn_csv(tmp_path, churn_frame):
    path = tmp_path / "customer_churn.csv"
    churn_frame.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def store(tmp_path):
    return DatasetStore(tmp_path / "store")


# ----------------------------------------------------------------- upload / metadata
def test_upload_stores_versioned_csv_and_metadata(store, churn_csv, churn_frame):
    version = store.upload(churn_csv, name="customer_churn", description="first upload")

    assert version.name == "customer_churn"
    assert version.version == 1
    assert version.version_label == "v1"
    assert version.row_count == 8
    assert version.column_count == 5
    assert version.size_bytes == os.path.getsize(churn_csv)
    assert len(version.sha256) == 64
    assert version.uploaded_at
    assert version.validation.valid is True
    assert version.description == "first upload"
    assert os.path.isfile(version.path)
    assert store.exists("customer_churn")
    assert store.path("customer_churn") == version.path

    loaded = store.load("customer_churn")
    pd.testing.assert_frame_equal(loaded, pd.read_csv(churn_csv))

    # Metadata is persisted and readable from a fresh store instance.
    reopened = DatasetStore(store.root)
    fetched = reopened.get("customer_churn")
    assert fetched.to_dict()["sha256"] == version.sha256
    assert fetched.schema[0]["name"] == "customer_id"


def test_upload_default_name_sanitizes_filename(store, tmp_path):
    path = tmp_path / "my data file.csv"
    pd.DataFrame({"x": [1, 2, 3, 4], "target": [0, 1, 0, 1]}).to_csv(path, index=False)
    version = store.upload(path)
    assert version.name == "my_data_file"


def test_upload_creates_new_versions(store, churn_csv, tmp_path):
    v1 = store.upload(churn_csv, name="customer_churn")
    second = tmp_path / "customer_churn_v2.csv"
    df = pd.read_csv(churn_csv).head(6)
    df.loc[0, "age"] = 99
    df.to_csv(second, index=False)
    v2 = store.upload(second, name="customer_churn")

    assert v1.version == 1
    assert v2.version == 2
    assert v2.sha256 != v1.sha256
    assert v2.row_count == 6
    assert [v.version for v in store.list_versions("customer_churn")] == [1, 2]
    assert store.get("customer_churn").version == 2
    assert store.get("customer_churn", "v1").version == 1
    assert store.get("customer_churn", 1).version == 1
    assert store.resolve("customer_churn@v1") == v1.path
    assert store.resolve("customer_churn:2") == v2.path

    summaries = store.list_datasets()
    assert len(summaries) == 1
    assert summaries[0].name == "customer_churn"
    assert summaries[0].latest_version == 2
    assert summaries[0].versions == [1, 2]


def test_invalid_version_and_missing_dataset_errors(store, churn_csv):
    with pytest.raises(DatasetNotFoundError):
        store.get("unknown")
    store.upload(churn_csv, name="customer_churn")
    with pytest.raises(DatasetNotFoundError):
        store.get("customer_churn", 9)
    with pytest.raises(DatasetVersionError):
        store.get("customer_churn", "abc")
    with pytest.raises(DatasetVersionError):
        store.get("customer_churn", 0)


def test_delete_dataset_version_and_all(store, churn_csv):
    store.upload(churn_csv, name="customer_churn")
    store.upload(churn_csv, name="customer_churn")
    store.delete("customer_churn", 1)
    assert [v.version for v in store.list_versions("customer_churn")] == [2]
    store.delete("customer_churn")
    assert not store.exists("customer_churn")
    assert store.list_datasets() == []


def test_module_level_helpers(tmp_path, churn_csv, monkeypatch):
    monkeypatch.setenv("MLCLI_DATASET_DIR", str(tmp_path / "default_store"))
    version = upload_dataset(churn_csv, name="churn")
    assert version.name == "churn"
    assert load_dataset("churn").shape[0] == 8
    assert resolve_dataset_path("churn") == version.path
    assert len(mlcli_click.cli.commands) > 0


# --------------------------------------------------------------------- validation
def test_validation_checks_format_columns_and_types(tmp_path, churn_csv):
    result = validate_csv(churn_csv)
    assert result.valid is True
    assert result.status == "validated"
    assert result.checks["file_exists"]
    assert result.checks["file_format"]
    assert result.checks["header"]
    assert result.checks["columns"]
    assert result.checks["rows"]
    assert result.checks["data_types"]
    json.dumps(result.to_dict())


def test_validation_rejects_bad_csv_formats(tmp_path):
    missing = validate_csv(tmp_path / "missing.csv")
    assert missing.valid is False
    assert any("not found" in error for error in missing.errors)

    empty = tmp_path / "empty.csv"
    empty.write_text("")
    assert validate_csv(empty).valid is False

    header_only = tmp_path / "header.csv"
    header_only.write_text("a,b\n")
    result = validate_csv(header_only)
    assert result.valid is False
    assert any("no data rows" in error.lower() for error in result.errors)

    duplicate = tmp_path / "dupe.csv"
    duplicate.write_text("a,a,b\n1,2,3\n")
    result = validate_csv(duplicate)
    assert result.valid is False
    assert any("duplicate" in error.lower() for error in result.errors)

    blank = tmp_path / "blank.csv"
    blank.write_text("a,,b\n1,2,3\n")
    result = validate_csv(blank)
    assert result.valid is False
    assert any("blank" in error.lower() for error in result.errors)

    parquet = tmp_path / "data.parquet"
    parquet.write_text("not really parquet")
    result = validate_csv(parquet)
    assert result.valid is False
    assert any("unsupported" in error.lower() for error in result.errors)


def test_upload_invalid_file_raises_with_validation_result(store, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,a\n1,2\n")
    with pytest.raises(DatasetValidationError) as exc_info:
        store.upload(bad)
    assert exc_info.value.validation is not None
    assert exc_info.value.validation.valid is False
    assert not store.exists("bad")

    with pytest.raises(DatasetNotFoundError):
        store.upload(tmp_path / "missing.csv")


def test_validation_warns_about_data_quality_issues(tmp_path):
    path = tmp_path / "messy.csv"
    path.write_text("a,b,c\n1,x,5\n1,x,oops\n1,x,7\n1,x,9\n")
    result = validate_csv(path)
    assert result.valid is True
    joined = " ".join(result.warnings).lower()
    assert "constant" in joined
    assert "mixed" in joined


def test_validation_of_stored_dataset_and_version(store, churn_csv):
    store.upload(churn_csv, name="customer_churn")
    result = store.validate("customer_churn")
    assert result.valid is True
    assert store.validate(churn_csv).valid is True


def test_upload_sanitizes_path_traversal_name(store, churn_csv):
    version = store.upload(churn_csv, name="../escape")
    assert version.name not in ("..", "../escape")
    assert os.path.commonpath([version.path, str(store.root)]) == str(store.root)


# ------------------------------------------------------------- types / profiling
def test_logical_type_inference():
    series_cases = {
        "Integer": pd.Series([1, 2, 3]),
        "Float": pd.Series([1.5, 2.25, 3.75]),
        "Boolean": pd.Series(["yes", "no", "yes"]),
        "Categorical": pd.Series(["basic", "premium", "basic", "enterprise"]),
        "Datetime": pd.Series(["2023-01-01", "2023-02-15", "2024-03-20"]),
        "Text": pd.Series(["a long sentence describing an event " * 2] * 5),
    }
    for expected, series in series_cases.items():
        series.name = expected
        assert infer_logical_type(series) == expected


def test_profile_reports_missing_distributions_duplicates_and_types(churn_csv):
    df = pd.read_csv(churn_csv)
    df.loc[0, "monthly_spend"] = float("nan")
    df.loc[1, "age"] = float("nan")
    df = pd.concat([df, df.iloc[[2]]], ignore_index=True)
    targets = detect_targets(df)
    profile = profile_dataframe(df, targets=targets)

    assert profile["summary"]["rows"] == 9
    assert profile["summary"]["columns"] == 5
    assert profile["missing_values"]["missing_cells"] == 2
    assert profile["summary"]["missing_pct"] == pytest.approx(2 / 45 * 100, rel=1e-3)
    assert profile["duplicates"]["count"] == 1
    assert profile["columns"]["age"]["type"] == "Integer"
    assert profile["columns"]["monthly_spend"]["type"] == "Float"
    assert profile["columns"]["contract_type"]["type"] == "Categorical"
    assert profile["columns"]["churn"]["type"] == "Boolean"
    assert "histogram" in profile["numeric"]["monthly_spend"]
    assert profile["categorical"]["contract_type"]["top_values"]
    assert profile["boolean"]["churn"]["true"] == 3
    assert profile["boolean"]["churn"]["false"] == 6
    assert profile["summary"]["detected_target"] == "churn"
    assert profile["summary"]["target_classes"] == 2
    json.dumps(profile)


def test_store_profile_matches_uploaded_data(store, churn_csv):
    uploaded = store.upload(churn_csv, name="customer_churn")
    profile = store.profile("customer_churn")
    assert profile == uploaded.profile
    assert profile["summary"]["rows"] == 8
    assert profile["columns"]["contract_type"]["type"] == "Categorical"


# --------------------------------------------------------------- target detection
def test_target_detection_identifies_sensible_column(churn_frame):
    candidates = detect_targets(churn_frame)
    assert candidates
    assert candidates[0].column == "churn"
    assert candidates[0].task == "classification"
    assert candidates[0].confidence > 0.5
    # Identifier columns should not be recommended as target.
    assert "customer_id" not in [c.column for c in candidates]


def test_target_detection_works_for_regression_and_with_store(regression_csv, store):
    df = pd.read_csv(regression_csv)
    candidates = detect_targets(df)
    assert candidates[0].column == "price"
    assert candidates[0].task == "regression"

    store.upload(regression_csv, name="houses")
    stored_candidates = store.detect_targets("houses", max_candidates=1)
    assert stored_candidates[0].column == "price"


def test_target_detection_ignores_constant_and_handles_empty():
    df = pd.DataFrame({"id": range(20), "const": ["x"] * 20, "value": [1.0] * 20})
    assert detect_targets(df) == []
    assert detect_targets(pd.DataFrame()) == []


# ---------------------------------------------------------------------- preview
def test_preview_returns_rows_columns_and_pagination(store, churn_csv):
    store.upload(churn_csv, name="customer_churn")
    preview = store.preview("customer_churn", rows=3)
    assert preview.total_rows == 8
    assert preview.total_columns == 5
    assert len(preview.rows) == 3
    assert [col["name"] for col in preview.columns] == list(pd.read_csv(churn_csv).columns)
    assert preview.columns[0]["type"] == "Integer"
    assert preview.rows[0]["customer_id"] == 1
    json.dumps(preview.to_dict())

    second_page = store.preview("customer_churn", rows=2, offset=3)
    assert len(second_page.rows) == 2
    assert second_page.rows[0]["customer_id"] == 4
    assert second_page.offset == 3
    assert store.preview("customer_churn", rows=0).rows == []


# ----------------------------------------------------------- pipeline integration
def test_pipeline_uses_managed_dataset_and_version(tmp_path, classification_csv, monkeypatch):
    root = tmp_path / "store"
    monkeypatch.setenv("MLCLI_DATASET_DIR", str(root))
    store = DatasetStore(root)
    record = store.upload(classification_csv, name="churn")

    config = ExperimentConfig(
        task="auto",
        dataset="churn",
        target="churn",
        save_model=False,
        log_file=None,
        model_names=["logistic_regression"],
    )
    result = MLCLIPipeline(config).run()
    assert result.status == "success"
    assert result.data_summary["resolved_dataset_path"] == record.path

    config_v = ExperimentConfig(
        task="auto",
        dataset="churn@v1",
        target="churn",
        save_model=False,
        log_file=None,
        model_names=["logistic_regression"],
    )
    result_v = MLCLIPipeline(config_v).run()
    assert result_v.status == "success"
    assert result_v.data_summary["resolved_dataset_path"] == record.path

    config_exp = ExperimentConfig(
        task="auto",
        dataset="churn",
        dataset_version=1,
        target="churn",
        save_model=False,
        log_file=None,
        model_names=["logistic_regression"],
    )
    assert MLCLIPipeline(config_exp).run().status == "success"

    with pytest.raises(Exception):
        ExperimentConfig(task="auto", dataset=classification_csv, dataset_version=1, target="churn")
        MLCLIPipeline(
            ExperimentConfig(
                task="auto",
                dataset=classification_csv,
                dataset_version=1,
                target="churn",
                save_model=False,
                log_file=None,
            )
        ).run()


# ------------------------------------------------------------------------- CLI
def test_cli_dataset_commands(tmp_path, churn_csv, monkeypatch):
    root = tmp_path / "cli_store"
    monkeypatch.setenv("MLCLI_DATASET_DIR", str(root))
    runner = CliRunner()

    result = runner.invoke(mlcli_click.cli, ["dataset", "upload", churn_csv, "--name", "customer_churn"])
    assert result.exit_code == 0, result.output
    assert "Uploaded customer_churn v1" in result.output
    assert "Validated: yes" in result.output
    assert "Boolean" in result.output

    result = runner.invoke(mlcli_click.cli, ["dataset", "upload", churn_csv, "--name", "customer_churn", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["version"] == 2
    assert payload["sha256"]

    result = runner.invoke(mlcli_click.cli, ["dataset", "profile", "customer_churn"])
    assert result.exit_code == 0, result.output
    assert "Detected columns" in result.output
    assert "churn" in result.output
    assert "Target classes:    2" in result.output

    result = runner.invoke(mlcli_click.cli, ["dataset", "profile", "customer_churn", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["profile"]["summary"]["rows"] == 8
    assert payload["targets"][0]["column"] == "churn"

    result = runner.invoke(mlcli_click.cli, ["dataset", "preview", "customer_churn", "--rows", "2"])
    assert result.exit_code == 0, result.output
    assert "Showing rows 1–2 of 8 rows" in result.output
    assert "customer_id" in result.output

    result = runner.invoke(mlcli_click.cli, ["dataset", "targets", "customer_churn", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.output)[0]["column"] == "churn"

    result = runner.invoke(mlcli_click.cli, ["dataset", "validate", churn_csv])
    assert result.exit_code == 0, result.output
    assert "Validated" in result.output

    bad = tmp_path / "bad.csv"
    bad.write_text("a,a\n1,2\n")
    result = runner.invoke(mlcli_click.cli, ["dataset", "validate", str(bad)])
    assert result.exit_code == 1
    assert "Invalid" in result.output

    result = runner.invoke(mlcli_click.cli, ["dataset", "list"])
    assert result.exit_code == 0
    assert "customer_churn" in result.output

    result = runner.invoke(mlcli_click.cli, ["dataset", "versions", "customer_churn"])
    assert result.exit_code == 0
    assert "v1" in result.output and "v2" in result.output

    result = runner.invoke(mlcli_click.cli, ["dataset", "info", "customer_churn", "--version", "v1", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["version"] == 1
    assert payload["schema"][0]["name"] == "customer_id"

    result = runner.invoke(mlcli_click.cli, ["dataset", "profile", "customer_churn", "--version", "v1"])
    assert result.exit_code == 0

    result = runner.invoke(mlcli_click.cli, ["dataset", "metadata", "customer_churn"])
    assert result.exit_code == 0
    result = runner.invoke(mlcli_click.cli, ["dataset", "detect-target", "customer_churn"])
    assert result.exit_code == 0


def test_cli_ml_run_accepts_managed_dataset(tmp_path, classification_csv, monkeypatch):
    root = tmp_path / "store"
    monkeypatch.setenv("MLCLI_DATASET_DIR", str(root))
    store = DatasetStore(root)
    store.upload(classification_csv, name="churn")

    runner = CliRunner()
    out = tmp_path / "models"
    result = runner.invoke(
        mlcli_click.cli,
        [
            "ml-run",
            "churn",
            "churn",
            "-t",
            "0.2",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Pipeline Execution Details" in result.output
    assert "Final Metrics" in result.output

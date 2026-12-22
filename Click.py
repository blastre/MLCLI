import os
os.environ["LIGHTGBM_VERBOSITY"] = "0"

import importlib
import json
import warnings
import logging
from typing import Any, List, Tuple

import click

from MLtool import (
    DatasetStore,
    ExperimentConfig,
    MLCLIError,
    MLCLIPipeline,
    detect_targets,
    profile_dataframe,
    validate_csv,
)
from Datatool import DataTool
import pandas as pd

os.environ["LIGHTGBM_VERBOSITY"] = "0"
warnings.filterwarnings("ignore", message="No further splits with positive gain, best gain: -inf")
logging.getLogger("lightgbm").setLevel(logging.ERROR)


@click.group()
@click.version_option("1.0.0")
def cli():
    """Unified CLI: `ml-run` for the ML engine, `data-run` for Datatool."""
    pass


@cli.command("start")
def start():
    """Display welcome message and list of available commands and flags."""
    click.secho("Welcome to the ML Track CLI!", fg="bright_blue", bold=True)
    click.echo("Here are the available commands and their options:\n")

    click.secho("ml-run", fg="green", bold=True)
    click.echo("  Run the ML pipeline with detailed output.")
    click.echo("  Usage: python Click.py ml-run <data_path|dataset[@version]> <target_column> [OPTIONS]")
    click.echo("  Options:")
    click.echo("    -t, --test-size FLOAT   Test split fraction (default: 0.2)")
    click.echo("    -m, --metric TEXT       Optimization metric (optional)")
    click.echo("    -o, --output-dir TEXT   Directory to save models (default: saved_models)")
    click.echo("    -V, --dataset-version   Version of a managed dataset (optional)")
    click.echo("    --model / --models      Model name(s): logistic_regression, svm, random_forest,")
    click.echo("                            gradient_boosting, linear_regression, xgboost, lightgbm, pytorch_mlp")
    click.echo("    --model-params JSON     Hyperparameters (JSON object)")
    click.echo("    --param-grid JSON       Hyperparameter search grid (JSON object)")
    click.echo("    --hpo-strategy TEXT     Hyperparameter optimization: none | grid | random")
    click.echo("    --early-stopping        Enable early stopping where supported")
    click.echo("    --early-stopping-metric Metric monitored for early stopping")
    click.echo("    --custom-metric SPEC    Custom metric as module:function (repeatable)")
    click.echo("    --cv-folds INT          Cross-validation folds (default: 5)")
    click.echo("    --random-state INT      Reproducible random seed (default: 42)\n")

    click.secho("data-run", fg="green", bold=True)
    click.echo("  Analyze & visualize your dataset with LLM support.")
    click.echo("  Usage: python Click.py data-run <data_path> <target_column> [OPTIONS]")
    click.echo("  Options:")
    click.echo("    -k, --api-key TEXT      GROQ API key (required for LLM features)")
    click.echo("    -n, --top-n INT         Number of top features to show (default: 5)")
    click.echo("    -q, --query TEXT        Optional LLM question about the data")
    click.echo("    -i, --interactive       Enable interactive query mode after analysis")
    click.echo("    --no-plots              Skip generating plots")
    click.echo("    --no-llm                Skip LLM summary and query")
    click.echo("\n--------------------------------------------------\n")

    click.secho("dataset", fg="green", bold=True)
    click.echo("  Manage versioned dataset resources (CSV).")
    click.echo("  Usage: python Click.py dataset <COMMAND> [ARGS] [OPTIONS]")
    click.echo("  Commands:")
    click.echo("    upload          Validate and upload a CSV dataset")
    click.echo("    validate        Check format, columns and data types")
    click.echo("    profile         Missing values, distributions, duplicates, targets")
    click.echo("    targets         Detect possible target columns")
    click.echo("    preview         Display rows and column information")
    click.echo("    list            List managed datasets")
    click.echo("    info            Show metadata for a dataset version")
    click.echo("    versions        List stored versions of a dataset")
    click.echo("  Options for commands: -r/--root, --version, --json")
    click.echo("  Dataset store: MLCLI_DATASET_DIR (default: .mlcli/datasets)")
    click.echo("\n--------------------------------------------------\n")


# ----- ML engine runner -----
@cli.command("ml-run")
@click.argument("data", type=str)
@click.argument("target", type=str)
@click.option("-k", "--api-key", envvar=["GROQ_API", "GROQ_API_KEY"], help="Unused; kept for backwards compatibility")
@click.option("-t", "--test-size", default=0.2, help="Test split fraction")
@click.option("-m", "--metric", default=None, help="Optimization metric (e.g. recall, f1, r2)")
@click.option("-b", "--batch-size", default=10000, help="Kept for backwards compatibility")
@click.option("-o", "--output-dir", default="saved_models", help="Where to save models")
@click.option("-T", "--temperature", type=float, default=None, help="Kept for backwards compatibility")
@click.option("-V", "--dataset-version", type=int, default=None, help="Version of a managed dataset")
@click.option(
    "--numeric-strategy",
    type=click.Choice(["mean", "median", "most_frequent", "constant"]),
    default="mean",
    show_default=True,
    help="Numerical missing-value imputation strategy",
)
@click.option(
    "--categorical-strategy",
    type=click.Choice(["most_frequent", "constant"]),
    default="most_frequent",
    show_default=True,
    help="Categorical missing-value imputation strategy",
)
@click.option(
    "--categorical-encoding",
    type=click.Choice(["onehot", "ordinal"]),
    default="onehot",
    show_default=True,
    help="Categorical feature encoding",
)
@click.option(
    "--numeric-scaler",
    "--scaler",
    "numeric_scaler",
    type=click.Choice(["standard", "minmax", "robust", "none"]),
    default="standard",
    show_default=True,
    help="Numerical feature scaling",
)
@click.option("--scale-numeric/--no-scale-numeric", default=True, show_default=True)
@click.option(
    "--duplicate-strategy",
    type=click.Choice(["drop", "keep"]),
    default="drop",
    show_default=True,
    help="How duplicate rows are handled before splitting",
)
@click.option(
    "--outlier-method",
    type=click.Choice(["none", "iqr", "zscore"]),
    default="iqr",
    show_default=True,
    help="Outlier detection method",
)
@click.option(
    "--outlier-action",
    type=click.Choice(["detect", "clip", "none"]),
    default="detect",
    show_default=True,
    help="What to do with detected outliers",
)
@click.option("--outlier-threshold", type=float, default=None, help="IQR multiplier or Z-Score threshold")
@click.option(
    "--feature-selection",
    type=click.Choice(["none", "variance", "univariate", "mutual_info"]),
    default="none",
    show_default=True,
    help="Feature selection method",
)
@click.option("--feature-selection-k", type=int, default=None, help="Number of features to keep")
@click.option("--feature-selection-threshold", type=float, default=0.0, show_default=True)
@click.option(
    "--imbalance-strategy",
    type=click.Choice(["none", "class_weight", "oversample", "undersample", "smote"]),
    default="none",
    show_default=True,
    help="Class imbalance handling (training data only)",
)
@click.option("--date-features/--no-date-features", "extract_date_features", default=True, show_default=True)
@click.option("--date-cyclical-features", is_flag=True, default=False, help="Add cyclical month/day date features")
@click.option("--text-features", is_flag=True, default=False, help="Enable text vectorization features")
@click.option(
    "--text-vectorizer",
    type=click.Choice(["count", "tfidf"]),
    default="count",
    show_default=True,
    help="Text vectorizer",
)
@click.option("--max-text-features", type=int, default=100, show_default=True)
@click.option("--interaction-features", is_flag=True, default=False, help="Add pairwise numeric interactions")
@click.option("--model", "--models", "model_names", multiple=True, help="Model name(s) to evaluate (repeatable or comma-separated)")
@click.option("--model-params", "--hyperparameters", "model_params_json", default=None, help="Model hyperparameters as JSON")
@click.option("--param-grid", "--hyperparameter-grid", "param_grid_json", default=None, help="Hyperparameter search grid as JSON")
@click.option(
    "--hpo-strategy",
    "--optimization",
    "--optimization-strategy",
    "hpo_strategy",
    type=click.Choice(["none", "grid", "random"]),
    default="none",
    show_default=True,
    help="Hyperparameter optimization strategy",
)
@click.option("--hpo-iterations", "--optimization-iterations", "hpo_iterations", type=int, default=10, show_default=True)
@click.option("--early-stopping/--no-early-stopping", default=False, show_default=True, help="Enable early stopping where applicable")
@click.option("--early-stopping-rounds", "--early-stopping-patience", type=int, default=10, show_default=True)
@click.option("--early-stopping-metric", default=None, help="Metric monitored for early stopping (default: backend loss)")
@click.option("--cv-folds", "--cv", type=int, default=5, show_default=True)
@click.option("--random-state", "--seed", "random_state", type=int, default=42, show_default=True)
@click.option("--custom-metric", "custom_metric_specs", multiple=True, help="Custom metric as module:function (repeatable)")
def ml_run(
    data,
    target,
    api_key,
    test_size,
    metric,
    batch_size,
    temperature,
    output_dir,
    dataset_version,
    numeric_strategy,
    categorical_strategy,
    categorical_encoding,
    numeric_scaler,
    scale_numeric,
    duplicate_strategy,
    outlier_method,
    outlier_action,
    outlier_threshold,
    feature_selection,
    feature_selection_k,
    feature_selection_threshold,
    imbalance_strategy,
    extract_date_features,
    date_cyclical_features,
    text_features,
    text_vectorizer,
    max_text_features,
    interaction_features,
    model_names,
    model_params_json,
    param_grid_json,
    hpo_strategy,
    hpo_iterations,
    early_stopping,
    early_stopping_rounds,
    early_stopping_metric,
    cv_folds,
    random_state,
    custom_metric_specs,
):
    os.makedirs(output_dir, exist_ok=True)

    def _parse_json_option(raw, option_name):
        if raw is None:
            return None
        try:
            parsed = json.loads(raw)
        except Exception as exc:
            raise click.ClickException(f"{option_name} must be valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise click.ClickException(f"{option_name} must be a JSON object.")
        return parsed

    model_params = _parse_json_option(model_params_json, "--model-params")
    param_grid = _parse_json_option(param_grid_json, "--param-grid")

    parsed_models: list[str] = []
    for raw_name in model_names or ():
        for part in str(raw_name).split(","):
            if part.strip():
                parsed_models.append(part.strip())

    custom_metrics = None
    if custom_metric_specs:
        custom_metrics = {}
        for spec in custom_metric_specs:
            try:
                if "=" in spec and ":" in spec and spec.index("=") < spec.index(":"):
                    name, target_spec = spec.split("=", 1)
                    name = name.strip()
                else:
                    name, target_spec = None, spec
                module_name, func_name = target_spec.split(":", 1)
                module = importlib.import_module(module_name.strip())
                func = getattr(module, func_name.strip())
                custom_metrics[name or getattr(func, "__name__", "custom_metric")] = func
            except Exception as exc:
                raise click.ClickException(
                    f"Could not load custom metric {spec!r}: {exc}"
                ) from exc

    click.secho(
        f"[ML engine] test_size={test_size}, metric={metric or 'auto'}",
        fg="cyan", bold=True
    )

    try:
        config = ExperimentConfig(
            task="auto",
            dataset=data,
            dataset_version=dataset_version,
            target=target,
            test_size=test_size,
            metric=metric,
            output_dir=output_dir,
            save_model=True,
            numeric_strategy=numeric_strategy,
            categorical_strategy=categorical_strategy,
            categorical_encoding=categorical_encoding,
            numeric_scaler=numeric_scaler,
            scale_numeric=scale_numeric,
            duplicate_strategy=duplicate_strategy,
            outlier_method=outlier_method,
            outlier_action=outlier_action,
            outlier_threshold=outlier_threshold,
            feature_selection=feature_selection,
            feature_selection_k=feature_selection_k,
            feature_selection_threshold=feature_selection_threshold,
            imbalance_strategy=imbalance_strategy,
            extract_date_features=extract_date_features,
            date_cyclical_features=date_cyclical_features,
            text_features=text_features,
            text_vectorizer=text_vectorizer,
            max_text_features=max_text_features,
            interaction_features=interaction_features,
            model_names=parsed_models or None,
            model_params=model_params,
            param_grid=param_grid,
            hpo_strategy=hpo_strategy,
            hpo_iterations=hpo_iterations,
            early_stopping=early_stopping,
            early_stopping_rounds=early_stopping_rounds,
            early_stopping_metric=early_stopping_metric,
            cv_folds=cv_folds,
            random_state=random_state,
            custom_metrics=custom_metrics,
        )
    except MLCLIError as exc:
        raise click.ClickException(str(exc)) from exc
    pipe = MLCLIPipeline(config)
    with click.progressbar(
        length=1,
        label="Running ML pipeline",
        fill_char=click.style('#', fg='green')
    ) as bar:
        try:
            res = pipe.run()
        except MLCLIError as exc:
            raise click.ClickException(str(exc)) from exc
        bar.update(1)

    click.secho("\n" + "=" * 40, fg="magenta")
    click.secho("Raw Data Summary", fg="magenta", bold=True)
    click.secho("=" * 40, fg="magenta")
    summary = res.data_summary
    click.echo(f"Dataset Shape: {summary['n_rows_used']} rows, {summary['n_columns']} columns")
    click.echo(f"Target Column: {target}")

    click.secho("\nMissing Values:", fg="yellow", bold=True)
    for col, count in summary["missing_values"].items():
        click.echo(f"  - {col}: {count}")

    click.secho("\nTarget Distribution:", fg="yellow", bold=True)
    dist = summary.get("target_distribution", {})
    if res.task == "classification":
        for cls, cnt in dist.items():
            click.echo(f"  - Class {cls}: {cnt} samples")
    else:
        click.echo(f"  - Mean: {dist.get('mean', 0):.2f}")
        click.echo(f"  - Std: {dist.get('std', 0):.2f}")
        click.echo(f"  - Range: {dist.get('min', 0):.2f} to {dist.get('max', 0):.2f}")

    click.secho("\n" + "=" * 40, fg="blue")
    click.secho("Pipeline Execution Details", fg="blue", bold=True)
    click.secho("=" * 40, fg="blue")
    click.echo(f"- Task Type: {res.task.capitalize()}")
    click.echo(f"- Status: {res.status}")
    click.echo(f"- Train/Test Split: {100 * (1 - config.test_size):.0f}%/{100 * config.test_size:.0f}%")
    click.echo(f"- Execution Time: {res.execution_time.total_seconds:.3f}s")

    click.secho("\nPreprocessing Pipeline", fg="green", bold=True)
    click.echo()
    for line in (res.preprocessing.checklist or res.preprocessing.build_checklist()):
        click.echo(line)
    click.echo()
    click.echo(f"  - Numeric Features: {res.preprocessing.numeric_columns}")
    click.echo(f"  - Categorical Features: {res.preprocessing.categorical_columns}")
    click.echo(f"  - Output Features: {res.preprocessing.n_features_out}")

    click.secho("\nModel Selection:", fg="bright_cyan", bold=True)
    click.echo(f"- Selected Model: {res.model_name}")
    if res.model_category:
        click.echo(f"- Category: {res.model_category}")
    if res.backend:
        click.echo(f"- Backend: {res.backend}")
    click.echo(f"- Random Seed: {res.random_state}")
    for name, score in res.candidate_scores.items():
        cv_info = res.cv_results.get(name, {})
        std = cv_info.get("std_score")
        if std is not None:
            click.echo(f"  - {name}: {score:.4f} (+/- {std:.4f})")
        else:
            click.echo(f"  - {name}: {score:.4f}")
    if res.best_params:
        click.echo(f"- Best Hyperparameters: {res.best_params}")
    if res.early_stopping and res.early_stopping.get("applicable"):
        enabled = res.early_stopping.get("enabled")
        stopped = res.early_stopping.get("stopped_early")
        click.echo(f"- Early Stopping: enabled={enabled}, stopped_early={stopped}")

    click.secho("\nFinal Metrics:", fg="bright_yellow", bold=True)
    for metric_name, value in res.metrics.items():
        click.echo(f"  - {metric_name.upper()}: {value:.4f}")

    if res.feature_importance:
        click.secho("\nTop Feature Importance:", fg="bright_yellow", bold=True)
        for name, value in list(res.feature_importance.items())[:5]:
            click.echo(f"  - {name}: {value:.4f}")

    if res.artifact_path:
        click.secho(f"\nModel saved to: {res.artifact_path}", fg="bright_magenta")


# ----- Datatool runner -----
@cli.command("data-run")
@click.argument("data", type=str)
@click.argument("target", type=str)
@click.option("-k", "--api-key", envvar=["GROQ_API", "GROQ_API_KEY"], help="GROQ API key")
@click.option("-n", "--top-n", default=5, help="How many top features to show")
@click.option("-q", "--query", default=None, help="Optional LLM question about the data")
@click.option("-i", "--interactive", is_flag=True, help="Enable interactive query mode after analysis")
@click.option("--no-plots", is_flag=True, help="Skip generating plots")
@click.option("--no-llm", is_flag=True, help="Skip LLM summary and query")
def data_run(data, target, api_key, top_n, query, interactive, no_plots, no_llm):
    """Analyze & visualize dataset with comprehensive EDA, plus LLM summary/query."""
    if not api_key and not no_llm:
        raise click.UsageError("API key required for Datatool LLM features (use -k or env).")

    dt = DataTool(api_key if not no_llm else None)

    try:
        data_path = DatasetStore().resolve(data, strict=False)
    except MLCLIError:
        data_path = data

    with click.progressbar(length=1, label="Loading data", fill_char=click.style('#', fg='green')) as bar:
        df = dt.load_data(data_path)
        bar.update(1)

    with click.progressbar(length=1, label="Analyzing dataset", fill_char=click.style('#', fg='green')) as bar:
        info = dt.analyze_data(df, target)
        bar.update(1)

    click.secho("\n=== Dataset Statistics ===", fg="green", bold=True)
    dt.print_basic_stats(info)

    with click.progressbar(length=1, label="Computing correlations", fill_char=click.style('#', fg='green')) as bar:
        corr = dt.compute_correlations(df)
        bar.update(1)

    if not no_plots:
        click.secho("\n=== Correlation Heatmap ===", fg="cyan", bold=True)
        dt.print_cli_heatmap(corr)

        if target in corr.columns:
            click.secho(f"\n=== Top {top_n} Features vs {target} ===", fg="cyan", bold=True)
            dt.print_cli_scatter(df, corr, target, top_n=top_n)

        if info['missing_values']['total_missing_cells'] > 0:
            click.secho("\n=== Missing Data Visualization ===", fg="cyan", bold=True)
            dt.print_missing_data_chart(df)

        if target in df.columns and (df[target].dtype == 'object' or df[target].nunique() < 10):
            click.secho(f"\n=== Distribution of Target ({target}) ===", fg="cyan", bold=True)
            dt.print_distribution_bars(df, target)
        elif target in df.columns:
            click.secho(f"\n=== Histogram of Target ({target}) ===", fg="cyan", bold=True)
            dt.print_cli_histogram(df, target)

    if not no_llm:
        click.secho("\n=== LLM Dataset Summary ===", fg="green", bold=True)
        with click.progressbar(length=1, label="Generating LLM summary", fill_char=click.style('#', fg='green')) as bar:
            summary = dt.get_llm_summary(info, corr, target)
            bar.update(1)
        click.echo(summary)

        if query:
            click.secho("\n=== LLM Answer ===", fg="yellow", bold=True)
            with click.progressbar(length=1, label="Processing query", fill_char=click.style('#', fg='green')) as bar:
                answer = dt.ask_query(query, info, corr, target)
                bar.update(1)
            click.echo(answer)

        if interactive:
            run_query_loop(dt, info, corr, target)


def run_query_loop(dt: DataTool, info: dict, corr: pd.DataFrame, target: str):
    """Interactive query loop for context-aware questions about the dataset."""
    click.secho("\n=== Interactive Query Mode ===", fg="bright_green", bold=True)
    click.echo("Enter questions about the dataset. Type 'exit', 'quit', or press Ctrl+C to exit.")

    conversation_history: List[Tuple[str, str]] = []

    try:
        while True:
            query = click.prompt("\nQuery", type=str).strip()
            if query.lower() in ('exit', 'quit', 'q'):
                click.secho("Exiting query mode.", fg="yellow")
                break
            if not query:
                continue

            click.secho("Processing query...", fg="cyan")
            answer = dt.ask_query(query, conversation_history, info, corr, target)
            conversation_history.append((query, answer))

            click.secho("\n=== Answer ===", fg="yellow", bold=True)
            click.echo(answer)

    except KeyboardInterrupt:
        click.secho("\nExiting query mode.", fg="yellow")
    click.echo("Thank you for using DataTool!")


# ----- Dataset resources -----
def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def _format_pct(value: float) -> str:
    rounded = round(value)
    if abs(value - rounded) < 0.05:
        return f"{rounded:.0f}%"
    return f"{value:.1f}%"


def _truncate(value: Any, width: int = 36) -> str:
    text = "null" if value is None else str(value).replace("\n", " ")
    if len(text) > width:
        return text[: width - 1] + "…"
    return text


def _print_table(headers: List[str], rows: List[List[Any]], max_width: int = 36) -> None:
    rendered = [[_truncate(cell, max_width) for cell in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in rendered:
        for index, cell in enumerate(row):
            if index < len(widths):
                widths[index] = max(widths[index], len(cell))
    click.secho("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)).rstrip(), bold=True)
    click.echo("  ".join("-" * width for width in widths))
    for row in rendered:
        click.echo("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))).rstrip())


def _display_validation(result, source_label: str | None = None) -> None:
    if source_label:
        click.secho(source_label, fg="bright_cyan", bold=True)
    if result.valid:
        click.secho("Validated", fg="green", bold=True)
    else:
        click.secho("Invalid", fg="red", bold=True)
    if result.checks:
        click.echo(
            "Checks: "
            + ", ".join(f"{name}={'ok' if ok else 'failed'}" for name, ok in result.checks.items())
        )
    if result.errors:
        click.echo()
        click.secho("Errors:", fg="red", bold=True)
        for message in result.errors:
            click.echo(f"  - {message}")
    if result.warnings:
        click.echo()
        click.secho("Warnings:", fg="yellow", bold=True)
        for message in result.warnings:
            click.echo(f"  - {message}")


def _display_metadata(metadata, store_root: str | None = None) -> None:
    click.secho(f"{metadata.name} ({metadata.version_label})", fg="bright_cyan", bold=True)
    click.echo(f"Source file: {metadata.source_filename}")
    click.echo(f"Format: {metadata.format}")
    click.echo(f"Rows: {metadata.row_count:,}  |  Columns: {metadata.column_count}")
    click.echo(f"Size: {_format_bytes(metadata.size_bytes)} ({metadata.size_bytes:,} bytes)")
    click.echo(f"SHA-256: {metadata.sha256}")
    click.echo(f"Uploaded: {metadata.uploaded_at}")
    click.echo(f"Validated: {'yes' if metadata.validation.valid else 'no'}")
    click.echo(f"Path: {metadata.path}")
    if store_root:
        click.echo(f"Store: {store_root}")
    if metadata.description:
        click.echo(f"Description: {metadata.description}")
    if metadata.targets:
        top = metadata.targets[0]
        click.echo(f"Suggested target: {top.column} ({top.task}, confidence {top.confidence:.2f})")
    click.echo()
    click.secho("Schema", bold=True)
    _print_table(
        ["Column", "Type", "Dtype", "Nullable"],
        [
            [
                col.get("name"),
                col.get("type"),
                col.get("dtype"),
                "yes" if col.get("nullable") else "no",
            ]
            for col in metadata.schema
        ],
    )


def _display_profile(
    profile: dict,
    *,
    title: str,
    validated: bool,
    candidates: list | None = None,
) -> None:
    summary = profile.get("summary", {})
    rows = int(summary.get("rows", profile.get("rows", 0)))
    cols = int(summary.get("columns", profile.get("columns", 0)))
    click.secho(title, fg="bright_cyan", bold=True)
    click.echo(f"{rows:,} rows · {cols} columns")
    if validated:
        click.secho("Validated", fg="green", bold=True)
    else:
        click.secho("Not validated", fg="yellow", bold=True)
    click.echo()

    target_classes = summary.get("target_classes")
    click.echo(f"  Features:          {summary.get('features', cols)}")
    click.echo(f"  Missing values:    {_format_pct(float(summary.get('missing_pct', 0.0)))}")
    click.echo(f"  Duplicate rows:    {int(summary.get('duplicate_rows', 0)):,}")
    click.echo(f"  Target classes:    {target_classes if target_classes is not None else '—'}")

    click.echo()
    click.secho("Detected columns", bold=True)
    column_map = profile.get("columns", {})
    _print_table(
        ["Column", "Type", "Missing", "Unique"],
        [
            [
                name,
                info.get("type"),
                _format_pct(float(info.get("missing_pct", 0.0))),
                info.get("unique_count", 0),
            ]
            for name, info in column_map.items()
        ],
    )

    if candidates:
        click.echo()
        click.secho("Possible targets", bold=True)
        for candidate in candidates:
            reasons = "; ".join(candidate.reasons) if getattr(candidate, "reasons", None) else ""
            suffix = f": {reasons}" if reasons else ""
            click.echo(
                f"  - {candidate.column} ({candidate.task}, "
                f"confidence {candidate.confidence:.2f}){suffix}"
            )


@cli.group("dataset")
def dataset_group():
    """Manage versioned dataset resources."""
    pass


def _root_option(func):
    return click.option(
        "-r",
        "--root",
        envvar="MLCLI_DATASET_DIR",
        default=None,
        help="Dataset store directory (default: .mlcli/datasets)",
    )(func)


@dataset_group.command("upload")
@click.argument("file", type=click.Path(exists=True, dir_okay=False))
@click.option("-n", "--name", default=None, help="Dataset name (default: file stem)")
@click.option("-d", "--description", default=None, help="Optional description")
@_root_option
@click.option("--json", "as_json", is_flag=True, help="Print JSON output")
def dataset_upload(file, name, description, root, as_json):
    """Validate a CSV file and store it as a new dataset version."""
    store = DatasetStore(root)
    try:
        metadata = store.upload(file, name=name, description=description)
    except MLCLIError as exc:
        if not as_json:
            raise click.ClickException(str(exc)) from exc
        click.echo(json.dumps({"error": str(exc)}, indent=2))
        raise click.exceptions.Exit(1)

    if as_json:
        click.echo(json.dumps(metadata.to_dict(), indent=2, default=str))
        return
    click.secho(
        f"Uploaded {metadata.name} {metadata.version_label} "
        f"from {metadata.source_filename}",
        fg="green",
        bold=True,
    )
    _display_metadata(metadata, store.root)
    if metadata.validation.warnings:
        click.echo()
        click.secho("Validation warnings:", fg="yellow", bold=True)
        for warning in metadata.validation.warnings:
            click.echo(f"  - {warning}")


@dataset_group.command("validate")
@click.argument("source")
@click.option("-v", "--version", default=None, help="Dataset version (e.g. v1 or latest)")
@_root_option
@click.option("--json", "as_json", is_flag=True, help="Print JSON output")
def dataset_validate(source, version, root, as_json):
    """Validate a CSV file or a managed dataset version."""
    store = DatasetStore(root)
    try:
        result = store.validate(source, version=version)
    except MLCLIError as exc:
        if not as_json:
            raise click.ClickException(str(exc)) from exc
        click.echo(json.dumps({"error": str(exc)}, indent=2))
        raise click.exceptions.Exit(1)

    if as_json:
        click.echo(json.dumps(result.to_dict(), indent=2, default=str))
    else:
        _display_validation(result, source)
    if not result.valid:
        raise click.exceptions.Exit(1)


@dataset_group.command("profile")
@click.argument("source")
@click.option("-v", "--version", default=None, help="Dataset version (e.g. v1 or latest)")
@_root_option
@click.option("--json", "as_json", is_flag=True, help="Print JSON output")
def dataset_profile(source, version, root, as_json):
    """Profile a CSV file or a managed dataset version."""
    store = DatasetStore(root)
    try:
        if os.path.exists(source):
            validation = validate_csv(source)
            if not validation.valid:
                raise click.ClickException(
                    "Cannot profile invalid dataset: " + "; ".join(validation.errors)
                )
            frame = pd.read_csv(source)
            candidates = detect_targets(frame)
            profile = profile_dataframe(frame, targets=candidates)
            title = os.path.basename(source)
            validated = validation.valid
            dataset_name = os.path.basename(source)
            dataset_version = None
        else:
            record = store.get(source, version)
            profile = record.profile
            candidates = record.targets
            title = f"{record.source_filename or record.name} ({record.version_label})"
            validated = record.validation.valid
            dataset_name = record.name
            dataset_version = record.version
    except MLCLIError as exc:
        raise click.ClickException(str(exc)) from exc
    except Exception as exc:
        raise click.ClickException(f"Failed to profile dataset {source!r}: {exc}") from exc

    if as_json:
        payload = {
            "name": dataset_name,
            "version": dataset_version,
            "profile": profile,
            "targets": [candidate.to_dict() for candidate in (candidates or [])],
        }
        click.echo(json.dumps(payload, indent=2, default=str))
        return
    _display_profile(profile, title=title, validated=validated, candidates=candidates)


@dataset_group.command("targets")
@click.argument("name")
@click.option("-v", "--version", default=None, help="Dataset version (e.g. v1 or latest)")
@click.option("--max", "max_candidates", type=int, default=5, help="Maximum candidates")
@_root_option
@click.option("--json", "as_json", is_flag=True, help="Print JSON output")
def dataset_targets(name, version, max_candidates, root, as_json):
    """Detect possible target columns for a managed dataset."""
    store = DatasetStore(root)
    try:
        record = store.get(name, version)
        candidates = store.detect_targets(
            record.name, record.version, max_candidates=max_candidates
        )
    except MLCLIError as exc:
        raise click.ClickException(str(exc)) from exc

    if as_json:
        click.echo(json.dumps([candidate.to_dict() for candidate in candidates], indent=2))
        return
    click.secho(
        f"Target candidates for {record.name} ({record.version_label})",
        fg="bright_cyan",
        bold=True,
    )
    if not candidates:
        click.echo("No obvious target column detected.")
        return
    _print_table(
        ["Column", "Task", "Confidence", "Type", "Unique", "Reasons"],
        [
            [
                candidate.column,
                candidate.task,
                f"{candidate.confidence:.2f}",
                candidate.logical_type,
                candidate.unique_count,
                "; ".join(candidate.reasons),
            ]
            for candidate in candidates
        ],
    )


dataset_group.add_command(dataset_targets, "detect-target")


@dataset_group.command("preview")
@click.argument("name")
@click.option("-v", "--version", default=None, help="Dataset version (e.g. v1 or latest)")
@click.option("-n", "--rows", type=int, default=5, show_default=True, help="Rows to display")
@click.option("--offset", type=int, default=0, show_default=True, help="Rows to skip")
@_root_option
@click.option("--json", "as_json", is_flag=True, help="Print JSON output")
def dataset_preview(name, version, rows, offset, root, as_json):
    """Display rows and column information for a managed dataset."""
    store = DatasetStore(root)
    try:
        preview = store.preview(name, version=version, rows=rows, offset=offset)
    except MLCLIError as exc:
        raise click.ClickException(str(exc)) from exc

    if as_json:
        click.echo(json.dumps(preview.to_dict(), indent=2, default=str))
        return

    click.secho(f"{preview.name} (v{preview.version})", fg="bright_cyan", bold=True)
    if preview.rows:
        click.echo(
            f"Showing rows {preview.offset + 1}–{preview.offset + len(preview.rows)} "
            f"of {preview.total_rows:,} rows · {preview.total_columns} columns"
        )
    else:
        click.echo(
            f"Showing 0 of {preview.total_rows:,} rows · {preview.total_columns} columns"
        )
    click.echo(
        "Columns: "
        + ", ".join(
            f"{col.get('name')} ({col.get('type')}"
            + (f", {col.get('missing_pct', 0):.1f}% missing" if col.get("missing_pct") else "")
            + ")"
            for col in preview.columns
        )
    )
    if not preview.rows:
        click.echo("(no rows)")
        return
    headers = [str(col.get("name")) for col in preview.columns]
    table_rows = [[row.get(header) for header in headers] for row in preview.rows]
    click.echo()
    _print_table(headers, table_rows, max_width=28)


@dataset_group.command("list")
@_root_option
@click.option("--json", "as_json", is_flag=True, help="Print JSON output")
def dataset_list(root, as_json):
    """List managed datasets."""
    store = DatasetStore(root)
    datasets = store.list_datasets()
    if as_json:
        click.echo(json.dumps([item.to_dict() for item in datasets], indent=2, default=str))
        return
    if not datasets:
        click.echo(f"No datasets found in {store.root}. Upload one with `dataset upload`.")
        return
    _print_table(
        ["Name", "Latest", "Versions", "Rows", "Columns", "Size", "Updated At"],
        [
            [
                item.name,
                f"v{item.latest_version}",
                len(item.versions),
                f"{item.row_count:,}",
                item.column_count,
                _format_bytes(item.size_bytes),
                item.updated_at,
            ]
            for item in datasets
        ],
    )


@dataset_group.command("info")
@click.argument("name")
@click.option("-v", "--version", default=None, help="Dataset version (e.g. v1 or latest)")
@_root_option
@click.option("--json", "as_json", is_flag=True, help="Print JSON output")
def dataset_info(name, version, root, as_json):
    """Show stored metadata for a dataset version."""
    store = DatasetStore(root)
    try:
        metadata = store.get(name, version)
    except MLCLIError as exc:
        raise click.ClickException(str(exc)) from exc
    if as_json:
        click.echo(json.dumps(metadata.to_dict(), indent=2, default=str))
        return
    _display_metadata(metadata, store.root)


dataset_group.add_command(dataset_info, "metadata")


@dataset_group.command("versions")
@click.argument("name")
@_root_option
@click.option("--json", "as_json", is_flag=True, help="Print JSON output")
def dataset_versions(name, root, as_json):
    """List every stored version of a dataset."""
    store = DatasetStore(root)
    try:
        versions = store.list_versions(name)
    except MLCLIError as exc:
        raise click.ClickException(str(exc)) from exc
    if as_json:
        click.echo(json.dumps([item.to_dict() for item in versions], indent=2, default=str))
        return
    click.secho(f"Versions of {name}", fg="bright_cyan", bold=True)
    _print_table(
        ["Version", "Source file", "Rows", "Columns", "Size", "SHA-256", "Uploaded"],
        [
            [
                item.version_label,
                item.source_filename,
                f"{item.row_count:,}",
                item.column_count,
                _format_bytes(item.size_bytes),
                item.sha256[:12] + "…" if item.sha256 else "",
                item.uploaded_at,
            ]
            for item in versions
        ],
    )


if __name__ == "__main__":
    cli()

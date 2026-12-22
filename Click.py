import os
os.environ["LIGHTGBM_VERBOSITY"] = "0"

import warnings
import logging
from typing import List, Tuple

import click

from MLtool import ExperimentConfig, MLCLIError, MLCLIPipeline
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
    click.echo("  Usage: python Click.py ml-run <data_path> <target_column> [OPTIONS]")
    click.echo("  Options:")
    click.echo("    -t, --test-size FLOAT   Test split fraction (default: 0.2)")
    click.echo("    -m, --metric TEXT       Optimization metric (optional)")
    click.echo("    -o, --output-dir TEXT   Directory to save models (default: saved_models)\n")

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


# ----- ML engine runner -----
@cli.command("ml-run")
@click.argument("data", type=click.Path(exists=True))
@click.argument("target", type=str)
@click.option("-k", "--api-key", envvar=["GROQ_API", "GROQ_API_KEY"], help="Unused; kept for backwards compatibility")
@click.option("-t", "--test-size", default=0.2, help="Test split fraction")
@click.option("-m", "--metric", default=None, help="Optimization metric (e.g. recall, f1, r2)")
@click.option("-b", "--batch-size", default=10000, help="Kept for backwards compatibility")
@click.option("-o", "--output-dir", default="saved_models", help="Where to save models")
@click.option("-T", "--temperature", type=float, default=None, help="Kept for backwards compatibility")
def ml_run(data, target, api_key, test_size, metric, batch_size, temperature, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    click.secho(
        f"[ML engine] test_size={test_size}, metric={metric or 'auto'}",
        fg="cyan", bold=True
    )

    config = ExperimentConfig(
        task="auto",
        dataset=data,
        target=target,
        test_size=test_size,
        metric=metric,
        output_dir=output_dir,
        save_model=True,
    )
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

    click.secho("\nPreprocessing Steps:", fg="green", bold=True)
    for step in res.preprocessing.steps:
        click.echo(f"  - {step}")
    click.echo(f"  - Numeric Features: {res.preprocessing.numeric_columns}")
    click.echo(f"  - Categorical Features: {res.preprocessing.categorical_columns}")

    click.secho("\nModel Selection:", fg="bright_cyan", bold=True)
    click.echo(f"- Selected Model: {res.model_name}")
    for name, score in res.candidate_scores.items():
        click.echo(f"  - {name}: {score:.4f}")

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
@click.argument("data", type=click.Path(exists=True))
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

    with click.progressbar(length=1, label="Loading data", fill_char=click.style('#', fg='green')) as bar:
        df = dt.load_data(data)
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


if __name__ == "__main__":
    cli()

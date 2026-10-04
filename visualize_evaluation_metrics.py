#!/usr/bin/env python3
"""Generate final-evaluation and per-epoch Dice metric visualizations."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


CONDITIONS = ("all", "no_t1n", "no_t1c", "no_t2w", "no_t2f")
METRICS = ("ET", "TC", "WT")
METRIC_COLORS = {"ET": "#1f77b4", "TC": "#ff7f0e", "WT": "#2ca02c"}
FOLD_PATTERN = re.compile(r"^fold_(\d+)$")


class VisualizationError(ValueError):
    """Raised when evaluation inputs cannot be visualized safely."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot final missing-modality Dice scores and per-epoch Dice histories "
            "for experiments listed in the compiled evaluation JSON."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("runs/evaluations/all_results.json"),
        help="compiled evaluation JSON (default: %(default)s)",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="directory containing experiment runs (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/evaluations/plots"),
        help="root directory for generated PNGs (default: %(default)s)",
    )
    parser.add_argument(
        "--dpi",
        type=positive_integer,
        default=200,
        help="PNG resolution in dots per inch (default: %(default)s)",
    )
    return parser.parse_args(argv)


def positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise VisualizationError(f"JSON file does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except json.JSONDecodeError as exc:
        raise VisualizationError(
            f"Invalid JSON in {path} at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    except OSError as exc:
        raise VisualizationError(f"Could not read {path}: {exc}") from exc


def require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise VisualizationError(f"{context} must be a JSON object")
    return value


def dice_value(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VisualizationError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise VisualizationError(f"{context} must be finite")
    if not 0.0 <= result <= 1.0:
        raise VisualizationError(f"{context} must be between 0 and 1, got {result}")
    return result


def fold_number(fold: str, context: str = "fold") -> int:
    match = FOLD_PATTERN.fullmatch(fold)
    if match is None:
        raise VisualizationError(f"{context} must use the form fold_<number>, got {fold!r}")
    return int(match.group(1))


def validate_metric_group(
    value: Any,
    context: str,
    required_metrics: Iterable[str] = METRICS,
) -> dict[str, float]:
    group = require_mapping(value, context)
    validated = {}
    for metric in required_metrics:
        if metric not in group:
            raise VisualizationError(f"{context} is missing metric {metric!r}")
        validated[metric] = dice_value(group[metric], f"{context}.{metric}")
    return validated


def load_final_results(path: Path) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Return experiment -> fold -> condition -> metric for final evaluations."""
    document = require_mapping(load_json(path), str(path))
    results = document.get("results")
    if not isinstance(results, list):
        raise VisualizationError(f"{path}.results must be a JSON array")

    grouped: dict[str, dict[str, dict[str, dict[str, float]]]] = defaultdict(dict)
    for index, raw_result in enumerate(results):
        context = f"{path}.results[{index}]"
        result = require_mapping(raw_result, context)
        experiment = result.get("experiment")
        fold = result.get("fold")
        if not isinstance(experiment, str) or not experiment.strip():
            raise VisualizationError(f"{context}.experiment must be a non-empty string")
        if "patch128" in experiment.lower():
            continue
        if not isinstance(fold, str):
            raise VisualizationError(f"{context}.fold must be a string")
        fold_number(fold, f"{context}.fold")
        if fold in grouped[experiment]:
            raise VisualizationError(f"Duplicate final result for {experiment}/{fold}")

        raw_metrics = require_mapping(result.get("metrics"), f"{context}.metrics")
        condition_metrics = {}
        for condition in CONDITIONS:
            if condition not in raw_metrics:
                raise VisualizationError(f"{context}.metrics is missing condition {condition!r}")
            condition_metrics[condition] = validate_metric_group(
                raw_metrics[condition], f"{context}.metrics.{condition}"
            )
        grouped[experiment][fold] = condition_metrics

    if not grouped:
        raise VisualizationError(f"{path} contains no non-patch128 evaluation results")
    return dict(grouped)


def load_epoch_histories(
    runs_dir: Path, experiments: Iterable[str]
) -> dict[str, dict[str, dict[int, dict[str, float]]]]:
    """Return experiment -> fold -> epoch -> all-modality metrics."""
    histories: dict[str, dict[str, dict[int, dict[str, float]]]] = {}
    for experiment in sorted(experiments):
        experiment_dir = runs_dir / experiment
        if not experiment_dir.is_dir():
            raise VisualizationError(f"Run directory does not exist: {experiment_dir}")

        fold_histories: dict[str, dict[int, dict[str, float]]] = {}
        fold_dirs = sorted(
            (path for path in experiment_dir.iterdir() if path.is_dir() and FOLD_PATTERN.fullmatch(path.name)),
            key=lambda path: fold_number(path.name),
        )
        for fold_dir in fold_dirs:
            metric_files = sorted((fold_dir / "metrics").glob("epoch_*.json"))
            if not metric_files:
                continue
            epochs: dict[int, dict[str, float]] = {}
            for metric_path in metric_files:
                document = require_mapping(load_json(metric_path), str(metric_path))
                epoch = document.get("epoch")
                if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                    raise VisualizationError(f"{metric_path}.epoch must be a non-negative integer")
                if epoch in epochs:
                    raise VisualizationError(
                        f"Duplicate epoch {epoch} for {experiment}/{fold_dir.name}: {metric_path}"
                    )
                metrics = validate_metric_group(
                    document.get("all"),
                    f"{metric_path}.all",
                    (*METRICS, "mean"),
                )
                epochs[epoch] = metrics
            fold_histories[fold_dir.name] = dict(sorted(epochs.items()))

        if not fold_histories:
            raise VisualizationError(
                f"No epoch_*.json metric files found below {experiment_dir}/fold_*/metrics"
            )
        histories[experiment] = fold_histories
    return histories


def mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        raise VisualizationError("Cannot aggregate an empty metric sequence")
    return statistics.fmean(values), statistics.pstdev(values)


def aggregate_final(
    folds: Mapping[str, Mapping[str, Mapping[str, float]]]
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    means: dict[str, dict[str, float]] = {}
    deviations: dict[str, dict[str, float]] = {}
    for condition in CONDITIONS:
        means[condition] = {}
        deviations[condition] = {}
        for metric in METRICS:
            values = [folds[fold][condition][metric] for fold in folds]
            means[condition][metric], deviations[condition][metric] = mean_and_std(values)
    return means, deviations


def best_epoch(history: Mapping[int, Mapping[str, float]]) -> int:
    if not history:
        raise VisualizationError("Cannot select a best epoch from an empty history")
    return max(history, key=lambda epoch: (history[epoch]["mean"], -epoch))


def aggregate_epochs(
    folds: Mapping[str, Mapping[int, Mapping[str, float]]]
) -> tuple[dict[int, dict[str, float]], dict[int, dict[str, float]]]:
    shared_epochs = set.intersection(*(set(history) for history in folds.values()))
    if not shared_epochs:
        raise VisualizationError("Folds have no shared epochs for aggregate plotting")

    means: dict[int, dict[str, float]] = {}
    deviations: dict[int, dict[str, float]] = {}
    for epoch in sorted(shared_epochs):
        means[epoch] = {}
        deviations[epoch] = {}
        for metric in (*METRICS, "mean"):
            values = [history[epoch][metric] for history in folds.values()]
            means[epoch][metric], deviations[epoch][metric] = mean_and_std(values)
    return means, deviations


def subplot_grid(panel_count: int) -> tuple[int, int]:
    columns = min(3, panel_count)
    rows = math.ceil(panel_count / columns)
    return rows, columns


def flattened_axes(axes: Any) -> list[Any]:
    if hasattr(axes, "flat"):
        return list(axes.flat)
    return [axes]


def safe_filename(experiment: str) -> str:
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", experiment).strip("._")
    if not filename:
        raise VisualizationError(f"Experiment name cannot form a safe filename: {experiment!r}")
    return filename


def import_pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("matplotlib"):
            raise VisualizationError(
                "Matplotlib is required to generate plots. Install it with: "
                "python -m pip install matplotlib"
            ) from exc
        raise
    return plt


def plot_final_experiment(
    plt: Any,
    experiment: str,
    folds: Mapping[str, Mapping[str, Mapping[str, float]]],
    output_path: Path,
    dpi: int,
) -> None:
    ordered_folds = sorted(folds, key=fold_number)
    aggregate, deviations = aggregate_final(folds)
    panels = [(fold, folds[fold], None) for fold in ordered_folds]
    panels.append(("Aggregate", aggregate, deviations))

    rows, columns = subplot_grid(len(panels))
    figure, axes = plt.subplots(rows, columns, figsize=(5.4 * columns, 4.3 * rows), squeeze=False)
    axes_list = flattened_axes(axes)
    x_positions = list(range(len(CONDITIONS)))
    width = 0.24

    for axis, (label, values, errors) in zip(axes_list, panels):
        for metric_index, metric in enumerate(METRICS):
            offset = (metric_index - 1) * width
            heights = [values[condition][metric] for condition in CONDITIONS]
            y_errors = None if errors is None else [errors[condition][metric] for condition in CONDITIONS]
            axis.bar(
                [position + offset for position in x_positions],
                heights,
                width=width,
                yerr=y_errors,
                capsize=3 if y_errors is not None else 0,
                color=METRIC_COLORS[metric],
                label=metric,
            )
        title = label.replace("fold_", "Fold ")
        if label == "Aggregate":
            title = "Aggregate (mean ± SD)"
        axis.set_title(title)
        axis.set_xticks(x_positions, CONDITIONS, rotation=25, ha="right")
        axis.set_ylim(0.0, 1.0)
        axis.set_ylabel("Dice score")
        axis.grid(axis="y", alpha=0.25)

    for axis in axes_list[len(panels) :]:
        axis.set_visible(False)
    handles, labels = axes_list[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=len(METRICS),
        frameon=False,
    )
    figure.suptitle(f"Final evaluation: {experiment}", y=0.995, fontsize=14)
    figure.tight_layout(rect=(0, 0, 1, 0.89))
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def mark_best_epoch(axis: Any, epoch: int) -> None:
    axis.axvline(epoch, color="#444444", linestyle="--", linewidth=1.2, alpha=0.85)
    axis.annotate(
        f"best: {epoch}",
        xy=(epoch, 0.98),
        xycoords=("data", "axes fraction"),
        xytext=(4, -2),
        textcoords="offset points",
        rotation=90,
        va="top",
        ha="left",
        fontsize=8,
        color="#333333",
    )


def plot_epoch_experiment(
    plt: Any,
    experiment: str,
    folds: Mapping[str, Mapping[int, Mapping[str, float]]],
    output_path: Path,
    dpi: int,
) -> None:
    ordered_folds = sorted(folds, key=fold_number)
    aggregate, deviations = aggregate_epochs(folds)
    panels = [(fold, folds[fold], None) for fold in ordered_folds]
    panels.append(("Aggregate", aggregate, deviations))

    rows, columns = subplot_grid(len(panels))
    figure, axes = plt.subplots(rows, columns, figsize=(5.4 * columns, 4.3 * rows), squeeze=False)
    axes_list = flattened_axes(axes)

    for axis, (label, history, errors) in zip(axes_list, panels):
        epochs = sorted(history)
        for metric in METRICS:
            values = [history[epoch][metric] for epoch in epochs]
            axis.plot(
                epochs,
                values,
                color=METRIC_COLORS[metric],
                marker="o",
                markersize=2.8,
                linewidth=1.6,
                label=metric,
            )
            if errors is not None:
                standard_deviations = [errors[epoch][metric] for epoch in epochs]
                lower = [max(0.0, value - deviation) for value, deviation in zip(values, standard_deviations)]
                upper = [min(1.0, value + deviation) for value, deviation in zip(values, standard_deviations)]
                axis.fill_between(epochs, lower, upper, color=METRIC_COLORS[metric], alpha=0.14)

        selected_epoch = best_epoch(history)
        mark_best_epoch(axis, selected_epoch)
        title = label.replace("fold_", "Fold ")
        if label == "Aggregate":
            title = "Aggregate (mean ± SD)"
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Dice score")
        axis.set_ylim(0.0, 1.0)
        axis.grid(alpha=0.25)

    for axis in axes_list[len(panels) :]:
        axis.set_visible(False)
    handles, labels = axes_list[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=len(METRICS),
        frameon=False,
    )
    figure.suptitle(f"Per-epoch evaluation: {experiment}", y=0.995, fontsize=14)
    figure.tight_layout(rect=(0, 0, 1, 0.89))
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def generate_plots(args: argparse.Namespace) -> list[Path]:
    final_results = load_final_results(args.input)
    epoch_histories = load_epoch_histories(args.runs_dir, final_results)
    plt = import_pyplot()

    final_dir = args.output_dir / "final_metrics"
    epoch_dir = args.output_dir / "epoch_curves"
    try:
        final_dir.mkdir(parents=True, exist_ok=True)
        epoch_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise VisualizationError(f"Could not create output directories below {args.output_dir}: {exc}") from exc

    generated = []
    used_filenames: dict[str, str] = {}
    for experiment in sorted(final_results):
        filename = safe_filename(experiment)
        if filename in used_filenames:
            raise VisualizationError(
                f"Experiments {used_filenames[filename]!r} and {experiment!r} map to the same filename"
            )
        used_filenames[filename] = experiment

        final_path = final_dir / f"{filename}.png"
        epoch_path = epoch_dir / f"{filename}.png"
        plot_final_experiment(plt, experiment, final_results[experiment], final_path, args.dpi)
        plot_epoch_experiment(plt, experiment, epoch_histories[experiment], epoch_path, args.dpi)
        generated.extend((final_path, epoch_path))
    return generated


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        generated = generate_plots(args)
    except VisualizationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Generated {len(generated)} plots:")
    for path in generated:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

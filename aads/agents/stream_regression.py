"""Explicit numeric regression for sources that should not be materialized."""

import json
import pickle
import time

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures

from aads.core.schemas import (
    ArtifactType,
    DataQualityReport,
    DatasetMeta,
    TaskType,
    ExperimentRecord,
)
from aads.tools.processing.streaming import numeric_batches


def prepare(x, median, lower, upper):
    x = np.asarray(x, dtype=float)
    return np.clip(np.where(np.isfinite(x), x, median), lower, upper)


def metrics(s):
    n, total, squares, absolute, residual = s
    variance = squares - total**2 / n
    return {
        "rmse": round(float(np.sqrt(residual / n)), 4),
        "mae": round(float(absolute / n), 4),
        "r2": round(float(1 - residual / variance), 4) if variance > 0 else float(residual == 0),
    }


def run(path, digest, config, state, artifacts, notify, checkpoint):
    from aads.core.schemas import AutonomyMode

    features, target = config.stream_features, state.target_column
    if not target or not features or len(set(features + [target])) != len(features) + 1:
        raise ValueError("Select distinct numeric inputs and one separate numeric target")
    state.task_type = TaskType.REGRESSION
    if state.autonomy_mode != AutonomyMode.FULLY_AUTONOMOUS:
        checkpoint(f"Fit ordered numeric regression for {target} from {features}?")
    notify("[PROFILER] Scanning selected numeric columns in Arrow batches")
    rows = valid = missing = 0
    for block in numeric_batches(path, features, target):
        rows += len(block)
        valid += int(np.isfinite(block[:, -1]).sum())
        missing += int(np.isnan(block).sum())
    test = int(valid * config.test_size)
    val = int(valid * config.validation_size)
    train = valid - test - val
    if min(train, val, test) < 2 or train < len(features) + 2:
        raise ValueError("Too few numeric observations for the requested split")
    state.dataset_meta = DatasetMeta(
        file_path=path.name,
        file_hash=digest,
        file_size_bytes=path.stat().st_size,
        file_format=path.suffix[1:],
        n_rows=rows,
        n_cols=len(features) + 1,
        column_names=features + [target],
        missing_cells=missing,
        execution_engine="pyarrow",
    )
    quality = DataQualityReport(
        overall_score=round(100 * (1 - missing / (rows * (len(features) + 1))), 2),
        missing_summary={"selected_missing_cells": missing, "excluded_targets": rows - valid},
    )

    def save(folder, name, data, kind=ArtifactType.METADATA):
        output = artifacts.get_path(folder) / name
        output.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
        artifacts.register_artifact(kind, output, name)

    save("metadata", "data_quality_report.json", quality.model_dump())
    counts = dict(
        source_rows=rows, train=train, validation=val, test=test, missing_targets=rows - valid
    )
    save("metadata", "split.json", counts)
    if state.autonomy_mode == AutonomyMode.MANUAL_APPROVAL:
        checkpoint(f"Fit on the first {train} eligible rows in file order?")
    notify(f"[ML EXPERIMENT] Streaming {valid} eligible rows in file order")
    # R preserves the least-squares objective for every coefficient vector.
    degrees = [1, 2] if len(features) <= 8 else [1]
    accum = {degree: None for degree in degrees}
    scores = {degree: np.zeros(5) for degree in degrees}
    predictors, timings, ranking = {}, {}, []
    elapsed = {degree: 0.0 for degree in degrees}
    test_score = np.zeros(5)
    diagnostics = []
    index = 0
    for block in numeric_batches(path, features, target):
        block = block[np.isfinite(block[:, -1])]
        while len(block):
            end = train if index < train else train + val if index < train + val else valid
            if end <= index:
                raise ValueError("Input changed during scan")
            part, block = block[: end - index], block[end - index :]
            x, y = part[:, :-1], part[:, -1]
            if not index:
                calibration = x[: min(len(x), 32768)]
                if np.isnan(calibration).all(axis=0).any():
                    raise ValueError("A selected input is missing throughout calibration")
                if any(np.array_equal(col, y) for col in x.T):
                    raise ValueError("A selected input copies the target")
                lower, median, upper = np.nanquantile(calibration, [0.001, 0.5, 0.999], axis=0)
                transform = FunctionTransformer(
                    prepare, kw_args=dict(median=median, lower=lower, upper=upper)
                )
                save(
                    "cleaned_data",
                    "calibration.json",
                    dict(
                        rows=len(calibration),
                        features=features,
                        median=median.tolist(),
                        lower=lower.tolist(),
                        upper=upper.tolist(),
                    ),
                )
            if index < train:
                for degree in degrees:
                    start = time.perf_counter()
                    design = PolynomialFeatures(degree).fit_transform(transform.transform(x))
                    augmented = np.column_stack([design, y])
                    if accum[degree] is not None:
                        augmented = np.vstack([accum[degree], augmented])
                    accum[degree] = np.linalg.qr(augmented, mode="r")
                    elapsed[degree] += time.perf_counter() - start
                    if index + len(y) == train:
                        r = accum[degree]
                        poly = PolynomialFeatures(degree).fit(x[:1])
                        fit = LinearRegression(fit_intercept=False).fit(r[:, :-1], r[:, -1])
                        predictors[degree] = make_pipeline(transform, poly, fit)
                        timings[degree] = round(elapsed[degree], 4)
            else:
                validation = index < train + val
                for degree in degrees if validation else ranking[:1]:
                    error = y - predictors[degree].predict(x)
                    if not validation:
                        stride = max(1, (test + 1999) // 2000)
                        sample = slice((train + val - index) % stride, None, stride)
                        diagnostics.append(np.column_stack((y[sample], error[sample])))
                    stat = scores[degree] if validation else test_score
                    stat += [len(y), y.sum(), y @ y, np.abs(error).sum(), error @ error]
                if index + len(y) == train + val:
                    ranking = sorted(degrees, key=lambda d: scores[d][-1])
                    notify("[EVALUATION] Testing the validation winner on the final partition")
            index += len(y)
    if index != valid or int(test_score[0]) != test:
        raise ValueError("Incomplete evaluation")
    from matplotlib.figure import Figure

    actual, residual = np.concatenate(diagnostics).T
    figure = Figure(figsize=(8, 4), tight_layout=True)
    ax = figure.subplots()
    ax.scatter(actual - residual, residual, s=6, alpha=0.4)
    ax.axhline(0, color="black")
    ax.set(
        xlabel="Predicted",
        ylabel="Actual minus predicted",
        title=f"Test residuals · {len(actual):,} evenly spaced observations",
    )
    chart = artifacts.get_path("visualizations") / "model_evaluation" / "residuals.png"
    figure.savefig(chart)
    artifacts.register_artifact(
        ArtifactType.VISUALIZATION, chart, "Test residuals (systematic sample)"
    )
    final = metrics(test_score)
    top, manifest, table = [], [], []
    for rank, degree in enumerate(ranking, 1):
        name = "LinearRegression" if degree == 1 else "QuadraticRegression"
        filename = f"model_{rank:02}_{name.lower()}.pkl"
        output = artifacts.get_path("models") / filename
        output.write_bytes(pickle.dumps(predictors[degree]))
        np.testing.assert_allclose(
            pickle.loads(output.read_bytes()).predict(x), predictors[degree].predict(x)
        )
        artifacts.register_artifact(ArtifactType.MODEL, output, name)
        validation = metrics(scores[degree])
        state.add_experiment(
            ExperimentRecord(
                experiment_id=f"{state.run_id}_{degree}",
                model_name=name,
                metrics=validation,
                is_best=rank == 1,
                is_baseline=degree == 1,
            )
        )
        common = dict(
            rank=rank,
            filename=filename,
            training_time=timings[degree],
            selection_reason="Validation RMSE",
        )
        top.append(dict(common, model_name=name, metrics=validation))
        manifest.append(
            dict(
                common,
                model=name,
                validation_metrics=validation,
                test_metrics=final if rank == 1 else {},
            )
        )
        table.append(
            dict(
                rank=rank,
                model=name,
                training_time_seconds=timings[degree],
                is_best=rank == 1,
                **validation,
            )
        )
    save(
        "models",
        "model_metadata.json",
        dict(top_models=manifest, selection_metric="rmse", features=features),
    )
    save("models", "model_comparison.json", table)
    save("experiments", "metrics.json", table)
    summary = (
        f"# Streaming regression for {target}\n\n{rows} source rows. {rows - valid} missing targets excluded. "
        f"File order split with {train} training, {val} validation and {test} independent test rows. "
        "Rows are kept in source order, including repeated observations.\n\n"
        f"Selected inputs in prediction order: {', '.join(features)}. Selected-cell completeness {quality.overall_score}%. "
        f"The first {len(calibration)} training rows determine median fills and 0.1–99.9 percentile clipping. "
        "Each exported model includes the fitted transformations.\n\n"
        f"Validation winner {top[0]['model_name']}. Independent test metrics {final}."
    )
    report = dict(summary=summary, metrics=final, split=counts, model_name=top[0]["model_name"])
    save("reports", "model_report.json", report, ArtifactType.REPORT)
    for phase in [
        "profiling",
        "planning",
        "data_quality",
        "cleaning",
        "split",
        "feature_engineering",
        "preprocessing",
        "ml_experiment",
        "evaluation",
    ]:
        state.mark_phase_complete(phase)
    return top, report, quality

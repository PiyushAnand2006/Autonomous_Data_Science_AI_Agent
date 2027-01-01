"""Disk-backed supervised training. Reserve validation and test before the deployment refit."""

import json
import pickle
import shutil
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from aads.agents.stream_regression import metrics
from aads.core.schemas import ArtifactType, ExperimentRecord, TaskType
from aads.tools.processing.large import source
from aads.tools.ml.threshold import binary_scores, histogram


class SeasonalLevel:
    """Use all complete cycles for phase effects and exponentially smooth the level."""

    def __init__(self, period):
        self.period = period

    def fit(self, y):
        p = self.period
        # Weight the partial first cycle too, keeping the last cycle aligned to the origin.
        first = len(y) % p
        shape = np.zeros(p)
        cycles = y[first:].reshape(-1, p)
        level = float(y[: first or p].mean())
        if first:
            shape[-first:] = y[:first] - level
        for i in range(0, len(cycles), 32768):
            part = cycles[i : i + 32768]
            means = part.mean(axis=1, dtype=float)
            shape += part.sum(axis=0, dtype=float) - means.sum()
            weights = 0.5 ** np.arange(len(part), 0, -1, dtype=float)
            level = level * weights[0] + means @ weights
        self.pattern = level + shape / (len(cycles) + (np.arange(p) >= p - first))
        return self

    def predict(self, frame):
        return np.resize(self.pattern, len(frame))

    def evaluate(self, y):
        stats = np.zeros(5)
        for i in range(0, len(y), 65536):
            actual = y[i : i + 65536].astype(float)
            err = actual - self.pattern[np.arange(i, i + len(actual)) % self.period]
            stats += [len(actual), actual.sum(), actual @ actual, np.abs(err).sum(), err @ err]
        return metrics(stats)


class BatchModel:
    """Predict directly on raw frames, preserving the original labels."""

    def __init__(self, frame, features):
        self.features = features
        self.dates = [c for c in features if pd.api.types.is_datetime64_any_dtype(frame[c])]
        self.strings = [
            c
            for c in features
            if c not in self.dates and not pd.api.types.is_numeric_dtype(frame[c])
        ]
        self.classes_ = None
        self.threshold = 0.5
        self.rare = False
        self.min_recall = None
        self.ordered_hours = False
        self.level_weight = 0.0
        self.elapsed_time = False

    def encode(self, frame):
        cols = []
        times = []
        for c in self.features:
            s = frame[c]
            if c in self.dates:
                t = pd.to_datetime(s, utc=True, errors="coerce")
                times.append(t)
                cols.extend(
                    [t.dt.year, t.dt.month, t.dt.day, t.dt.dayofweek, t.dt.hour, t.dt.minute]
                )
            elif c in self.strings:
                # Stable bounded representation, including categories absent from the preview.
                cols.append(pd.util.hash_pandas_object(s.astype("string"), index=False) % 2**23)
            else:
                cols.append(pd.to_numeric(s, errors="coerce"))
        if getattr(self, "elapsed_time", False):
            cols.append((times[1] - times[0]).dt.total_seconds())
        if getattr(self, "ordered_hours", False):
            for t in times:
                cols.extend([t.dt.second, t.dt.dayofyear])
            for t in times:
                # Preserve adjacency across day, month and year boundaries.
                cols.append((t - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1))
        x = np.column_stack([v.to_numpy(dtype=np.float32, na_value=np.nan) for v in cols])
        x[~np.isfinite(x)] = np.nan
        return x

    def predict_encoded(self, x, rounds):
        p = self.booster.predict(x, num_iteration=rounds, num_threads=1)
        if getattr(self, "level_weight", 0):
            p = (1 - self.level_weight) * p + self.level_weight * self.level
        return p

    def predict(self, frame):
        p = self.predict_encoded(self.encode(frame), self.rounds)
        if self.classes_ is None:
            return p
        labels = (p >= self.threshold).astype(int) if p.ndim == 1 else p.argmax(axis=1)
        return self.classes_[labels]


def score(model, x, y, rounds, threshold=None):
    k = 0 if model.classes_ is None else len(model.classes_)
    hist = np.zeros((2, 10001), dtype=np.int64)
    cm = np.zeros((k, k), dtype=np.int64)
    stats = np.zeros(5)
    for i in range(0, len(y), 65536):
        actual = y[i : i + 65536].astype(float)
        p = model.predict_encoded(x[i : i + 65536], rounds)
        if not np.isfinite(p).all():
            raise ValueError("Non-finite batch predictions")
        if k == 2:
            hist += histogram(actual, p)
        elif k:
            cm += confusion_matrix(actual, p.argmax(axis=1), labels=np.arange(k))
        else:
            err = actual - p
            stats += [len(actual), actual.sum(), actual @ actual, np.abs(err).sum(), err @ err]
    if k == 2:
        return binary_scores(hist, threshold, model.rare, model.min_recall)
    if k:
        f1 = 2 * cm.diagonal() / np.maximum(1, cm.sum(axis=0) + cm.sum(axis=1))
        return dict(
            f1=float(np.average(f1, weights=cm.sum(axis=1))), accuracy=float(cm.trace() / cm.sum())
        ), None
    return metrics(stats), None


def run(path, frame, config, state, artifacts, notify):
    target = state.target_column
    classification = state.task_type == TaskType.CLASSIFICATION
    features = [c for c in frame if c != target and c not in state.columns_to_drop]
    temporal = state.task_type == TaskType.FORECASTING
    horizon = config.forecast_horizon if temporal else 0
    if temporal:
        timestamp = state.scan_summary["time_column"]
        if not timestamp or timestamp == target:
            raise ValueError("Specify a timestamp separate from the target")
        frame = frame.copy()
        frame[timestamp] = pd.to_datetime(frame[timestamp], utc=True)
        if horizon:
            features = [timestamp]
            frequency = pd.infer_freq(frame[timestamp])
            if not frequency:
                raise ValueError("Future forecasts require regular timestamps")
        previous = None
        offset = 0
    if (
        not features
        or config.validation_size <= 0
        or config.validation_size + config.test_size >= 1
    ):
        raise ValueError("Need usable predictors and three nonempty partitions")
    model = BatchModel(frame, features)
    model.ordered_hours = classification and bool(model.dates)
    model.min_recall = config.min_rare_recall
    model.elapsed_time = classification and len(model.dates) == 2
    width = model.encode(frame.iloc[:1]).shape[1]
    rows = state.scan_summary["source_rows"]
    classes = {}
    rng = np.random.default_rng(state.random_seed)
    counts = [0, 0, 0]
    notify("[PREPROCESSING] Partitioning every labeled observation on disk")
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as maps:
        root = Path(tmp)
        if (
            shutil.disk_usage(root).free
            < rows * (width + 1) * (8 if horizon else 4) + 128 * 1024**2
        ):
            raise ValueError("Insufficient scratch space for full training")
        with source(path) as data, ExitStack() as streams:
            files = [
                [streams.enter_context((root / f"{i}{kind}").open("wb")) for kind in "xy"]
                for i in range(3)
            ]
            if temporal:
                # The timestamp was checked against the schema. Quote it as an identifier.
                column = '"' + timestamp.replace('"', '""') + '"'
                data = data.order(f"CAST({column} AS TIMESTAMPTZ)")
            for batch in data.to_arrow_reader(max(1, min(65536, 2000000 // width))):
                df = batch.to_pandas()
                split = np.searchsorted(
                    [1 - config.test_size - config.validation_size, 1 - config.test_size],
                    rng.random(len(df)),
                )
                if temporal:
                    dates = pd.to_datetime(df[timestamp], utc=True, format="mixed")
                    if (
                        dates.isna().any()
                        or not dates.is_monotonic_increasing
                        or not dates.is_unique
                        or (previous is not None and dates.iloc[0] <= previous)
                    ):
                        raise ValueError("Expected unique complete timestamps")
                    if horizon:
                        start = (
                            dates.iloc[0]
                            if previous is None
                            else previous + pd.tseries.frequencies.to_offset(frequency)
                        )
                        expected = pd.date_range(start, periods=len(df), freq=frequency)
                        if not (expected == dates).all():
                            raise ValueError(
                                "Forecast timestamps must be regular across the entire source"
                            )
                    previous = dates.iloc[-1]
                    df[timestamp] = dates
                    split = np.searchsorted(
                        [1 - config.test_size - config.validation_size, 1 - config.test_size],
                        (np.arange(len(df)) + offset) / rows,
                        side="right",
                    )
                    offset += len(df)
                labels = df[target]
                if classification:
                    for value in labels.dropna().unique():
                        if len(classes) >= 256 and value not in classes:
                            raise ValueError("More than 256 classes. Check target and task.")
                        classes.setdefault(value, len(classes))
                    labels = labels.map(classes)
                y = pd.to_numeric(labels, errors="coerce").to_numpy(
                    dtype=np.float32, na_value=np.nan
                )
                if horizon and not np.isfinite(y).all():
                    raise ValueError(
                        "A regular forecast requires a numeric value at every timestamp"
                    )
                x = model.encode(df)
                for i, (xf, yf) in enumerate(files):
                    mask = (split == i) & np.isfinite(y)
                    x[mask].tofile(xf)
                    y[mask].tofile(yf)
                    counts[i] += int(mask.sum())
        if min(counts) < 2 or (classification and len(classes) < 2):
            raise ValueError("Insufficient labeled data for training, validation and testing")

        def mapped(name):
            arr = np.memmap(root / name, mode="r", dtype="float32")
            maps.callback(arr._mmap.close)
            return arr.reshape(-1, width) if name.endswith("x") else arr

        params = dict(
            objective="regression",
            learning_rate=0.1,
            num_leaves=24,
            max_bin=511 if classification else 63,
            verbosity=-1,
            num_threads=1,
            seed=state.random_seed,
            force_col_wise=True,
        )
        train_y = mapped("0y")
        if classification:
            freq = np.bincount(train_y.astype(int), minlength=len(classes))
            if not freq.all():
                raise ValueError(
                    "A class has no training examples. Change the seed or supply more labels."
                )
            if len(classes) == 2:
                model.rare = bool(freq.min() < 0.1 * freq.sum())
                params.update(
                    objective="binary",
                    boost_from_average=False,
                    scale_pos_weight=float(np.sqrt(freq.max() / freq.min())),
                )
                if model.rare:
                    params.update(num_leaves=48, feature_fraction=0.9, lambda_l2=10)
                    if model.dates:
                        params["max_bin_by_feature"] = [511] * (width - len(model.dates)) + [
                            8192
                        ] * len(model.dates)
                # Index 1 always denotes the minority in the training partition.
                if freq[0] < freq[1]:
                    classes = {key: 1 - index for key, index in classes.items()}
                    train_y = 1 - train_y
            else:
                params.update(objective="multiclass", num_class=len(classes))
            model.classes_ = np.array(sorted(classes, key=classes.get))
        flip = classification and len(classes) == 2 and freq[0] < freq[1]

        if horizon:
            from aads.tools.ml.forecast import season_length

            period = season_length(frame[timestamp])

        def train(x, y, rounds):
            if horizon and horizon > period and len(y) >= 2 * period:
                # Shrink long calendar extrapolations when phases vary across seasons.
                cycles = min(8, len(y) // period)
                recent = y[-cycles * period :].reshape(cycles, period).astype(float)
                centered = recent - recent.mean(axis=1, keepdims=True)
                strength = centered.mean(axis=0).var() / max(centered.var(), 1e-12)
                model.level = float(recent[-2:].mean())
                model.level_weight = 0.75 * (1 - np.clip(strength, 0, 1))
            dataset = lgb.Dataset(x, label=y, params=params)
            booster = lgb.train(params, dataset, num_boost_round=rounds)
            if dataset.num_data() != len(y):
                raise ValueError("Incomplete training")
            return booster

        checkpoints = (16, 48, 96, 128) if model.rare else (16, 48)
        notify(
            f"[ML EXPERIMENT] Fitting {counts[0]:,} rows, validating {len(checkpoints)} boosting checkpoints"
        )
        start = time.monotonic()
        model.booster = train(mapped("0x"), train_y, checkpoints[-1])
        elapsed = time.monotonic() - start
        vx, vy = mapped("1x"), mapped("1y")
        candidates = [(n, *score(model, vx, 1 - vy if flip else vy, n)) for n in checkpoints]
        if horizon and len(train_y) >= 2 * period:
            seasonal = SeasonalLevel(period).fit(train_y)
            candidates.append((0, seasonal.evaluate(vy), None))
        metric = ("f2" if model.rare else "f1") if classification else "rmse"
        if model.rare and model.min_recall is not None:
            metric = "precision"
        candidates.sort(key=lambda c: c[1][metric], reverse=classification)
        rounds, validation, threshold = candidates[0]
        model.rounds, model.threshold = rounds, threshold
        ty = mapped("2y")
        if horizon:
            # Move the forecast origin to the test boundary after validation selection.
            def history(kind):
                with (root / f"origin{kind}").open("wb") as stream:
                    for i in (0, 1):
                        with (root / f"{i}{kind}").open("rb") as part:
                            shutil.copyfileobj(part, stream)
                return mapped(f"origin{kind}")

            if rounds:
                model.booster = train(history("x"), history("y"), rounds)
            else:
                model = seasonal.fit(history("y"))
        if rounds:
            final, _ = score(model, mapped("2x"), 1 - ty if flip else ty, rounds, threshold)
        else:
            final = model.evaluate(ty)
        if temporal:
            last = float(vy[-1])
            baseline_sse = rolling_sse = 0.0
            for i in range(0, len(ty), 65536):
                actual = ty[i : i + 65536].astype(float)
                baseline_sse += np.square(actual - last).sum()
                if horizon:
                    origins = (np.arange(i, i + len(actual)) // horizon) * horizon - 1
                    rolling_sse += np.square(
                        actual - np.where(origins < 0, last, ty[origins])
                    ).sum()
            baseline = round(float(np.sqrt(baseline_sse / len(ty))), 4)
        if classification:
            majority = np.bincount(ty.astype(int)).max() / len(ty)

        def save_model(name):
            dest = artifacts.get_path("models") / name
            dest.write_bytes(pickle.dumps(model))
            np.testing.assert_array_equal(
                pickle.loads(dest.read_bytes()).predict(frame.head()), model.predict(frame.head())
            )
            artifacts.register_artifact(ArtifactType.MODEL, dest, name)

        filename = "model_01_lightgbm.pkl" if rounds else "model_01_seasonal.pkl"
        save_model(filename)
        save_model("best_model.pkl")
        notify(f"[ML EXPERIMENT] Refitting deployment model on all {sum(counts):,} eligible rows")
        maps.close()
        for kind in "xy":
            with (root / f"0{kind}").open("ab") as out:
                for i in (1, 2):
                    part = root / f"{i}{kind}"
                    with part.open("rb") as src:
                        shutil.copyfileobj(src, out)
                    part.unlink()
        all_y = mapped("0y")
        if rounds:
            model.booster = train(mapped("0x"), 1 - all_y if flip else all_y, rounds)
        else:
            model.fit(all_y)
        save_model("full_refit.pkl")
    split = dict(
        source_rows=rows,
        train=counts[0],
        validation=counts[1],
        test=counts[2],
        missing_targets=rows - sum(counts),
        refit_rows=sum(counts),
    )
    state.scan_summary.update(split)
    name = f"LightGBM ({rounds} rounds)" if rounds else "SeasonalLevel"
    top = [
        dict(
            rank=1,
            model_name=name,
            metrics=validation,
            filename=filename,
            training_time=elapsed,
            selection_reason=f"Validation {metric}",
        )
    ]
    table = []
    for rank, (n, m, t) in enumerate(candidates, 1):
        title = f"LightGBM ({n} rounds)" if n else "SeasonalLevel"
        table.append(
            dict(rank=rank, model=title, training_time_seconds=elapsed, is_best=rank == 1, **m)
        )
        state.add_experiment(
            ExperimentRecord(
                experiment_id=f"{state.run_id}_{n}",
                model_name=title,
                metrics=m,
                is_best=rank == 1,
                hyperparameters={"rounds": n, "threshold": t},
            )
        )
    warning = ""
    if classification and final["accuracy"] <= majority:
        warning = (
            f"Accuracy does not exceed majority share {majority:.2%}. Review precision and recall."
        )
    positive = (
        f" Positive class {model.classes_[1]}, validation {metric.upper()} threshold {model.threshold}."
        if len(classes) == 2
        else ""
    )
    report = dict(
        metrics=final,
        split=split,
        model_name=name,
        warning=warning,
        summary=f"# {name} for {target}\n\nTraining {counts[0]:,}, validation {counts[1]:,}, test {counts[2]:,}. "
        f"Excluded {rows - sum(counts):,} invalid targets. Independent metrics {final}.{positive} {warning}\n\n"
        f"Use full_refit.pkl for deployment ({sum(counts):,} rows). Scores belong to the separate evaluated model. "
        "Both accept raw data frames. Repeated observations are retained.",
    )
    if temporal:
        report["baseline_rmse"] = baseline
        if final["rmse"] > baseline or final["r2"] < 0:
            report["warning"] = "Weak forecast. Review against persistence before use."
        report["summary"] += (
            f" Chronological test. Persistence RMSE {baseline}. {report['warning']}"
        )
        if horizon:
            future = pd.DataFrame(
                {timestamp: pd.date_range(previous, periods=horizon + 1, freq=frequency)[1:]}
            )
            future["prediction"] = model.predict(future)
            if not np.isfinite(future.prediction).all():
                raise ValueError("Non-finite forecast")
            output = artifacts.get_path("reports") / "future_forecast.csv"
            future.to_csv(output, index=False)
            artifacts.register_artifact(
                ArtifactType.REPORT, output, "Future predictions from full refit"
            )
            report["forecast"] = dict(
                frequency=frequency,
                horizon=horizon,
                time_column=timestamp,
                file="08_Reports/future_forecast.csv",
            )
            # Forecast parameters are frozen, so block and fixed-origin predictions coincide.
            report["rolling"] = dict(
                horizon=horizon,
                windows=(counts[2] + horizon - 1) // horizon,
                rmse=final["rmse"],
                baseline_rmse=round(float(np.sqrt(rolling_sse / counts[2])), 4),
            )
    manifest = dict(
        top_models=[dict(top[0], model=name, validation_metrics=validation, test_metrics=final)],
        features=features,
        selection_metric=metric,
        threshold=threshold,
        split=split,
        classes=model.classes_.tolist() if classification else None,
        deployment="full_refit.pkl",
    )
    for folder, file, obj in [
        ("metadata", "split.json", split),
        ("models", "model_comparison.json", table),
        ("models", "model_metadata.json", manifest),
        ("reports", "model_report.json", report),
    ]:
        dest = artifacts.get_path(folder) / file
        dest.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf8")
        artifacts.register_artifact(
            ArtifactType.REPORT if folder == "reports" else ArtifactType.METADATA, dest, file
        )
    for stage in (
        "cleaning",
        "split",
        "feature_engineering",
        "preprocessing",
        "ml_experiment",
        "evaluation",
    ):
        state.mark_phase_complete(stage)
    return top, report, metric

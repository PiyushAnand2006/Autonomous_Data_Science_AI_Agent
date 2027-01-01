"""Bounded training, time alignment, artifact replay and split isolation."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from aads.agents.orchestrator import AADSOrchestrator
from aads.core.config import AADSConfig
from aads.tools.ml.forecast import HistoryForecaster, rolling_predictions
from aads.tools.processing.streaming import event_counts


def test_ordered_regression(tmp_path):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(70000, 2))
    df = pd.DataFrame(x, columns=["a", "b"])
    df["outcome"] = x[:, 0] ** 2 + x[:, 1] + rng.normal(size=len(x)) * 0.02
    df.loc[5, "outcome"] = np.nan
    df.loc[200, "a"] = np.nan
    source = tmp_path / "trips.csv"
    df.to_csv(source, index=False)
    config = AADSConfig(stream_features=["a", "b"])
    result = AADSOrchestrator(config, tmp_path).run_pipeline(source, "Regression", "outcome")
    root = Path(result["run_dir"])
    split = json.loads((root / "10_Metadata/split.json").read_text())
    n = split["train"]
    assert n + split["test"] + split["validation"] == len(df) - 1
    assert result["best_model_name"] == "QuadraticRegression"
    model = pickle.loads((root / "06_Models/model_01_quadraticregression.pkl").read_bytes())
    valid = df.dropna(subset=["outcome"])
    x = valid[["a", "b"]].to_numpy()
    ref = LinearRegression(fit_intercept=False).fit(
        model[:-1].transform(x[:n]), valid.outcome.iloc[:n]
    )
    np.testing.assert_allclose(model.predict(x), ref.predict(model[:-1].transform(x)), atol=1e-9)
    test = valid.tail(split["test"])
    err = test.outcome - model.predict(test[["a", "b"]])
    assert round(float(np.sqrt(np.mean(err**2))), 4) == result["test_metrics"]["rmse"]
    assert (root / "07_Visualizations/model_evaluation/residuals.png").is_file()
    assert json.loads((root / "05_Notebook/notebook_validation.json").read_text())["success"]


@pytest.mark.parametrize("ext", ["csv", "parquet"])
def test_events(tmp_path, ext):
    path = tmp_path / ("events." + ext)
    df = pd.DataFrame({"when": ["2022-01-01 03:00", "2022-01-01 01:02", "2022-01-01 01:50"]})
    getattr(df, "to_" + ext)(path, index=False)
    assert event_counts(path, "when", "h").event_count.to_list() == [2, 0, 1]
    assert event_counts(path, "when", "D").event_count.to_list() == [3]


def test_origin_isolation():
    recent = np.arange(80.0)
    test = np.arange(12.0)
    future = pd.DataFrame({"step": test})
    for kind in [
        "SeasonalMean",
        "SeasonalMedian",
        "RecentSeasonal",
        "ScaledSeasonal",
        "DampedSeasonal",
        "AutoRidge",
        "LocalLevel",
        "LastValue",
    ]:
        model = HistoryForecaster(
            kind,
            7
            if kind
            in ("SeasonalMean", "SeasonalMedian", "RecentSeasonal", "ScaledSeasonal", "DampedSeasonal", "AutoRidge")
            else 1,
        ).fit(None, recent)
        before, baseline = rolling_predictions(model, recent, future, test, 4)
        changed = test.copy()
        changed[5:] += 100
        after, _ = rolling_predictions(model, recent, future, changed, 4)
        np.testing.assert_allclose(before[:8], after[:8])
        assert list(baseline[::4]) == [79, 3, 7]


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_full_refit_includes_every_label(tmp_path, task):
    rng = np.random.default_rng(81)
    n = 68000
    signal = rng.normal(size=n)
    labels = np.where(signal > 2.6, "alert", "normal") if task == "classification" else signal**2
    df = pd.DataFrame({"x": signal, "group": rng.choice(["A", "B"], n), "label": labels})
    if task == "classification":
        df["event_time"] = pd.date_range("2020", periods=48, freq="h").take(np.arange(n) % 48)
    df.loc[13, "label"] = None
    path = tmp_path / "input.parquet"
    df.to_parquet(path, index=False)
    config = AADSConfig(large_file_bytes=1, working_rows=150, min_rare_recall=0.8)
    result = AADSOrchestrator(config, tmp_path).run_pipeline(path, task, "label")
    folder = Path(result["run_dir"])
    counts = json.loads((folder / "10_Metadata/split.json").read_text())
    assert sum(counts[k] for k in ("train", "validation", "test")) == counts["refit_rows"] == n - 1
    assert counts["missing_targets"] == 1
    for filename, expected in [
        ("model_01_lightgbm.pkl", counts["train"]),
        ("full_refit.pkl", n - 1),
    ]:
        fitted = pickle.loads((folder / "06_Models" / filename).read_bytes())
        for tree in fitted.booster.dump_model()["tree_info"]:
            root = tree["tree_structure"]
            assert root.get("internal_count", root.get("leaf_count")) == expected
        assert fitted.predict(df.head()).shape == (5,)
    if task == "classification":
        assert fitted.classes_[1] == "alert"
        assert fitted.ordered_hours and fitted.min_recall == 0.8
        assert result["test_metrics"]["f1"] > 0.7
    else:
        assert result["test_metrics"]["r2"] > 0.85

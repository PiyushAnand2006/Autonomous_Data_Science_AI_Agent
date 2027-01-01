import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyRegressor

from aads.tools.ml.forecast import HistoryForecaster, rolling_predictions
from aads.tools.processing.large import large_source, scan


@pytest.mark.parametrize("extension", ["csv", "parquet", "xlsx"])
def test_temporal_scan(tmp_path, extension):
    path = tmp_path / ("history." + extension)
    frame = pd.DataFrame({"date": pd.date_range("2020", periods=100)[::-1], "n": range(100)})
    getattr(frame, "to_" + ("excel" if extension == "xlsx" else extension))(path, index=False)
    assert large_source(path, 1)
    sample, audit = scan(path, 42, 50, temporal=True)
    assert list(sample.n) == list(reversed(range(50)))
    assert audit["columns"]["n"]["mean"] == 49.5


def test_multiple_batches(tmp_path):
    path = tmp_path / "large.parquet"
    df = pd.DataFrame({"id": range(70000), "value": np.ones(70000)})
    df.loc[1, "value"] = np.inf
    df.loc[69999, "value"] = np.nan
    df.to_parquet(path)
    assert large_source(path, path.stat().st_size + 1)
    sample, stats = scan(path, 17, 200)
    json.dumps(stats, allow_nan=False)
    assert stats["source_rows"] == 70000 and stats["working_rows"] == 200
    assert stats["columns"]["value"] == dict(missing=2, min=1, max=1, mean=1)
    assert sample.id.min() < 32768 and sample.id.max() > 65536
    pd.testing.assert_frame_equal(sample, scan(path, 17, 200)[0])
    assert not sample.equals(scan(path, 18, 200)[0])


def test_calendar_anchor():
    x = pd.DataFrame({"x": range(8)})
    model = HistoryForecaster("LocalLevel", calendar=DummyRegressor(), horizon=2)
    y = [0] * 6 + [10, 10]
    model = clone(model).fit(x, y)
    predicted = pickle.loads(pickle.dumps(model)).predict(x)
    np.testing.assert_array_equal(predicted[:2], [10, 10])
    # The calendar predicts 2.5 and the last two blocks average 5.
    assert predicted[-1] == pytest.approx((1 - np.exp(-3)) * (5 - 2.5 * np.exp(-3)) + 10 * np.exp(-3))
    rolling, _ = rolling_predictions(model, y, x, np.arange(8), 2)
    np.testing.assert_array_equal(rolling, [10, 10, 0.5, 0.5, 2.5, 2.5, 4.5, 4.5])


def test_damped_seasonality_tracks_recent_drift():
    season = np.array([10.0, 15.0, 19.0, 24.0, 21.0, 16.0, 8.0])
    history = np.concatenate([season + i for i in range(10)])
    expected = np.tile(season + 11, 4)
    forecast = HistoryForecaster("DampedSeasonal", 7).fit(None, history).predict(expected)
    baseline = HistoryForecaster("SeasonalMean", 7).fit(None, history).predict(expected)
    assert np.mean((forecast - expected) ** 2) < np.mean((baseline - expected) ** 2)
    assert np.isfinite(
        HistoryForecaster("DampedSeasonal", 7).fit(None, history).predict(range(4096))
    ).all()


def test_rare_class_first_alphabetically():
    from aads.core.schemas import TaskType
    from aads.tools.ml.trainer import train_and_evaluate_model

    x = pd.DataFrame({"signal": np.arange(200)})
    y = pd.Series(np.where(x.signal < 8, "alert", "normal"))
    model, scores, predicted, _ = train_and_evaluate_model(
        "LogisticRegression", x, y, x, y, TaskType.CLASSIFICATION
    )
    assert model.aads_classes_.tolist() == ["normal", "alert"]
    assert model.estimator.class_weight == "balanced"
    assert predicted[0] == "alert"
    assert scores["recall"] == 1


def test_recall_cutoff_is_frozen_for_test():
    from aads.tools.ml.threshold import binary_scores

    counts = np.zeros((2, 10001), dtype=int)
    counts[0, [10, 3000, 9000]] = [990, 10, 0]
    counts[1, [10, 3000, 9000]] = [0, 4, 6]
    default, _ = binary_scores(counts)
    rare, threshold = binary_scores(counts, rare=True)
    assert rare["recall"] > default["recall"]
    assert rare["f1"] >= 0.8 * default["f1"]
    constrained, _ = binary_scores(counts, rare=True, min_recall=0.6)
    assert constrained["precision"] == 1 and constrained["recall"] == 0.6
    assert binary_scores(counts, rare=True, min_recall=0.61)[0]["recall"] == 1
    counts[0, 3000] = 300
    test, cutoff = binary_scores(counts, threshold, rare=True)
    assert cutoff == threshold
    assert test["precision"] < rare["precision"]


def test_robust_and_recent_profiles():
    history = np.tile([5.0, 10.0], 8)
    scaled = HistoryForecaster("ScaledSeasonal", 2).fit(None, [1, 2, 4, 8])
    np.testing.assert_allclose(scaled.predict(range(4)), [4, 8, 4, 8])
    history[0] = 500
    med = HistoryForecaster("SeasonalMedian", 2).fit(None, history)
    np.testing.assert_array_equal(med.predict(range(4)), [5, 10, 5, 10])
    history[-2:] += 10
    recent = HistoryForecaster("RecentSeasonal", 2).fit(None, history)
    assert recent.predict(range(1))[0] > 7.5


def test_elapsed_time_replays_raw_timestamps():
    from aads.agents.full_fit import BatchModel

    dates = pd.date_range("2022-12-31 23:00", periods=2, freq="h")
    frame = pd.DataFrame({"start": dates, "end": dates + pd.Timedelta(seconds=37)})
    model = BatchModel(frame, list(frame))
    model.elapsed_time = True
    np.testing.assert_array_equal(model.encode(frame.astype(str))[:, -1], [37, 37])
    model.ordered_hours = True
    encoded = model.encode(frame.astype(str))
    np.testing.assert_array_equal(encoded[1, -2:] - encoded[0, -2:], [1, 1])

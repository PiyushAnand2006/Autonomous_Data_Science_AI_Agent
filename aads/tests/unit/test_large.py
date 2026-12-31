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
    assert 2.5 < predicted[-1] < 3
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
    assert model.class_weight == "balanced"
    assert predicted[0] == "alert"
    assert scores["recall"] == 1

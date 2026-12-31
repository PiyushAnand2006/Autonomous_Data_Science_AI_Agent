"""Offline end-to-end checks against observed data shipped with sklearn and Matplotlib."""
import io
import json
import time
from pathlib import Path
import zipfile

import matplotlib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris

from aads.api import server


def dataset(task):
    if task == "classification":
        return load_breast_cancer(as_frame=True).frame, "target"
    if task == "regression":
        return load_diabetes(as_frame=True).frame, "target"
    if task in ("descriptive", "clustering", "anomaly"):
        return load_iris(as_frame=True).data, None
    stocks = pd.read_csv(matplotlib.get_data_path() + "/sample_data/Stocks.csv", comment="#", parse_dates=["Date"])
    monthly = stocks.loc[stocks.Date.dt.is_month_start, ["Date", "IBM"]].dropna()
    return monthly, "IBM"


@pytest.mark.parametrize("task,engine", [("classification", "polars"), ("regression", "duckdb"), ("forecasting", "pandas"),
    ("descriptive", "polars"), ("clustering", "duckdb"), ("anomaly", "pandas")])
def test_real_data(tmp_path, monkeypatch, task, engine):
    monkeypatch.setattr(server, "_PROJECT_ROOT", tmp_path)
    if task in ("clustering", "anomaly"):
        monkeypatch.setenv("AADS_LARGE_FILE_BYTES", "1")
        monkeypatch.setenv("AADS_WORKING_ROWS", "80")
        engine = "duckdb"
    df, target = dataset(task)
    with TestClient(server.app) as client:
        upload = client.post("/api/upload", files={"file": ("observations.csv", df.to_csv(index=False))}).json()
        assert client.get("/api/preview", params={"path": upload["path"]}).json()["columns"] == list(df)
        req = dict(data_path=upload["path"], user_objective="Describe observations" if task == "descriptive" else task, engine=engine,
                   target_column=target, forecast_horizon=12)
        uid = client.post("/api/pipeline/run", json=req).json()["run_id"]
        url = f"/api/pipeline/{uid}"
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            data = client.get(url + "/result").json()
            if data["status"] in ("completed", "error"):
                break
            time.sleep(.25)
        assert data["status"] == "completed", data
        result = data["result"]
        assert result["task_type"] == task
        archive = zipfile.ZipFile(io.BytesIO(client.get(url + "/zip").content))
        assert archive.testzip() is None
        def read(path):
            return archive.read("AI_Data_Science_Project/" + path)
        assert json.loads(read("10_Metadata/run_state.json"))["dataset_meta"]["execution_engine"] == engine
        assert json.loads(read("05_Notebook/notebook_validation.json"))["success"]
        if target is None:
            assert read("08_Reports/executive_summary.md")
            if task != "descriptive":
                assert result["scan_summary"]["working_rows"] == 80
                assert len(pd.read_csv(io.BytesIO(read("09_Experiments/assignments.csv")))) <= 80
                all_rows = pd.read_parquet(io.BytesIO(read("09_Experiments/source_assignments.parquet")))
                assert list(all_rows.source_row) == list(range(len(df)))
            return
        assert result["test_metrics"] and all(np.isfinite(v) for v in result["test_metrics"].values())
        assert json.loads(read("08_Reports/model_report.json"))["metrics"] == result["test_metrics"]
        if task == "forecasting":
            assert result["baseline_rmse"] > 0
            assert result["rolling"]["calendar_rmse"] > 0
            assert "Calendar comparison RMSE" in result["executive_summary"]
            backtest = pd.read_csv(io.BytesIO(read("08_Reports/rolling_forecast.csv")))
            assert round(np.mean((backtest.actual - backtest.forecast)**2)**.5, 4) == result["rolling"]["rmse"]
            if result["test_metrics"]["r2"] < 0:
                assert result["warning"]
            future = pd.read_csv(io.BytesIO(read("08_Reports/future_forecast.csv")), parse_dates=["Date"])
            assert len(future) == 12 and future.Date.min().tz_localize(None) > df.Date.max()
            assert np.isfinite(future.prediction).all()
        print(task, len(df), result["best_model_name"], result["test_metrics"])


def test_long_forecast_from_recent_window(tmp_path):
    from aads.agents.orchestrator import AADSOrchestrator
    from aads.core.config import AADSConfig

    data, target = dataset("forecasting")
    path = tmp_path / "monthly.parquet"
    data.sample(frac=1, random_state=42).to_parquet(path, index=False)
    config = AADSConfig(large_file_bytes=1, working_rows=300, forecast_horizon=480, time_column="Date")
    result = AADSOrchestrator(config=config, storage_root=tmp_path / "runs").run_pipeline(
        data_path=path, user_objective="Forecast monthly observations", target_column=target
    )
    assert result["state"].scan_summary["working_rows"] == 300
    assert result["state"].scan_summary["refit_rows"] == len(data)
    assert result["rolling"]["windows"] == 1
    assert result["rolling"]["rmse"] == result["test_metrics"]["rmse"]
    output = Path(result["run_dir"]) / result["forecast"]["file"]
    future = pd.read_csv(output, parse_dates=["Date"])
    assert len(future) == 480 and np.isfinite(future.prediction).all()
    assert future.Date.min().tz_localize(None) > data.Date.max()

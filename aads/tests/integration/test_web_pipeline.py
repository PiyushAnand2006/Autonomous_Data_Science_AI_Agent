"""Exercise the real upload, approvals, training, persistence and downloads."""

import io
import json
import pickle
import time
import zipfile
from unittest.mock import Mock

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from aads.api import server


def test_web_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_PROJECT_ROOT", tmp_path)
    provider = Mock(side_effect=AssertionError("unexpected provider access"))
    monkeypatch.setattr("aads.agents.planner.get_llm", provider)
    with TestClient(server.app) as client, TestClient(server.app) as stranger:
        sample = client.post("/api/sample-data").json()
        df = pd.read_csv(tmp_path / "data" / sample["path"])
        df.churn = df.churn.astype(float)
        data = df.to_csv(index=False, sep=";")
        upload = client.post("/api/upload", files={"file": ("sample.csv", data)}).json()
        params = {"path": upload["path"]}
        assert client.get("/api/preview", params=params).json()["columns"] == list(df.columns)
        assert stranger.get("/api/preview", params=params).status_code == 404
        assert client.get("/api/settings").json()["settings"] == {}
        payload = dict(data_path=upload["path"], target_column="churn",
                       user_objective="Classify churn", autonomy="manual_approval")
        run_id = client.post("/api/pipeline/run", json=payload).json()["run_id"]
        url = "/api/pipeline/" + run_id
        assert stranger.get(url + "/result").status_code == 404
        approved = set()
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            status = client.get(url + "/result").json()
            if status["status"] in ("completed", "error"):
                break
            if status["status"] == "waiting" and status["checkpoint"] not in approved:
                assert stranger.post(url + "/approval?accepted=true").status_code == 404
                assert client.post(url + "/approval?accepted=true").is_success
                approved.add(status["checkpoint"])
            time.sleep(.2)
        assert status["status"] == "completed", status.get("error")
        assert len(approved) == 2
        provider.assert_not_called()
        result = status["result"]
        assert result["task_type"] == "classification"
        assert stranger.get(url + "/zip").status_code == 404
        archive = zipfile.ZipFile(io.BytesIO(client.get(url + "/zip").content))

        def artifact(name):
            return archive.read("AI_Data_Science_Project/" + name)

        metadata = json.loads(artifact("06_Models/model_metadata.json"))
        assert len(metadata["training_cross_validation"]["folds"]) == 3
        winner = metadata["top_models"][0]
        assert result["test_metrics"] == winner["test_metrics"]
        assert result["test_metrics"] == json.loads(artifact("08_Reports/model_report.json"))["metrics"]
        assert result["data_quality_score"] == json.loads(artifact("10_Metadata/data_quality_report.json"))["overall_score"]
        assert str(result["data_quality_score"]) + " / 100" in result["executive_summary"]
        assert json.loads(artifact("05_Notebook/notebook_validation.json"))["success"]
        assert len([n for n in archive.namelist() if "/model_" in n and n.endswith(".pkl")]) == 4
        for model in metadata["top_models"]:
            response = client.get(url + f"/models/{model['rank']}/download")
            assert response.content == artifact("06_Models/" + model["filename"])
        pipeline = pickle.loads(artifact("06_Models/preprocessing_pipeline.pkl"))
        features = pd.read_parquet(io.BytesIO(artifact("03_Feature_Engineered_Data/X_train_fe.parquet")))
        encoded = pd.read_parquet(io.BytesIO(artifact("04_ML_Ready_Data/X_train_encoded.parquet")))
        np.testing.assert_allclose(pipeline.transform(features), encoded)
        test_features = pd.read_parquet(io.BytesIO(artifact("04_ML_Ready_Data/X_test_encoded.parquet")))
        from sklearn.model_selection import train_test_split
        _, raw_test = train_test_split(df, test_size=0.2, stratify=df.churn, random_state=42)
        replay = pipeline.transform_raw(raw_test.drop(columns="churn"))
        np.testing.assert_allclose(replay, test_features, atol=1e-8)
        model = pickle.loads(artifact("06_Models/" + winner["filename"]))
        predicted = model.aads_classes_[model.predict(replay).astype(int)]
        assert round(float((predicted == raw_test.churn.values).mean()), 4) == result["test_metrics"]["accuracy"]
        assert all(not m["test_metrics"] for m in metadata["top_models"][1:])
        assert len(pd.read_csv(io.BytesIO(artifact("04_ML_Ready_Data/ml_ready_dataset.csv")))) == len(df)
        # Every result request now reads the durable snapshot.
        assert client.get(url + "/result").json()["result"] == result
        assert client.get("/api/pipeline/latest").json()["result"] == result
        assert stranger.get(url + "/result").status_code == 404

"""Run two concurrent full-source workflows on a NYC TLC yellow taxi CSV."""

import hashlib
import statistics
import sys
import threading
import time
import zipfile
from pathlib import Path

import httpx
import psutil

from aads.scripts.deployment_smoke import main


def exercise(client, urls, password, root):
    source = Path(sys.argv[1])
    deadline = time.monotonic() + 180
    for url in urls:
        while True:
            try:
                client.get(url + "/api/health").raise_for_status()
                break
            except httpx.ConnectError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.5)
    a, b = urls
    client.post(
        a + "/api/login", json={"username": "test", "password": password}
    ).raise_for_status()
    started = time.monotonic()
    with source.open("rb") as file:
        uploaded = (
            client.post(a + "/api/upload", files={"file": ("trips.csv", file)})
            .raise_for_status()
            .json()
        )
    assert uploaded["size_bytes"] == source.stat().st_size
    print(
        "Upload bytes, seconds",
        source.stat().st_size,
        round(time.monotonic() - started, 2),
        flush=True,
    )
    data = uploaded["path"]
    client.get(b + "/api/preview", params={"path": data}).raise_for_status()
    spec = [
        dict(
            user_objective="Regression for taxi fare",
            target_column="fare_amount",
            stream_features=["trip_distance", "passenger_count"],
        ),
        dict(
            user_objective="Forecast trip demand",
            time_column="tpep_pickup_datetime",
            event_interval="h",
            forecast_horizon=24,
        ),
    ]
    paths = []
    started = time.monotonic()
    for url, args in zip(urls, spec):
        run = (
            client.post(url + "/api/pipeline/run", json=dict(data_path=data, **args))
            .raise_for_status()
            .json()
        )
        paths.append("/api/pipeline/" + run["run_id"])

    peak, latency, errors = [], [], []
    stop = threading.Event()

    def monitor():
        process = psutil.Process()
        try:
            while not stop.wait(0.2):
                rss = 0
                for child in process.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                peak.append(rss)
                start = time.monotonic()
                client.get(urls[len(latency) % 2] + "/api/me").raise_for_status()
                latency.append(time.monotonic() - start)
        except Exception as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=monitor)
    thread.start()
    completed = set()
    both_active = False
    try:
        while len(completed) < 2:
            states = [
                client.get(url + path + "/result").raise_for_status().json()
                for url, path in zip(reversed(urls), paths)
            ]
            both_active |= all(s["status"] == "running" for s in states)
            for i, state in enumerate(states):
                if state["status"] == "error":
                    raise RuntimeError(state["error"])
                if i not in completed and state["status"] == "completed":
                    completed.add(i)
                    result = state["result"]
                    print(
                        "Completed",
                        result["task_type"],
                        round(time.monotonic() - started, 2),
                        result["best_model_name"],
                        result["test_metrics"],
                        result["baseline_rmse"],
                        result.get("rolling"),
                        flush=True,
                    )
            if time.monotonic() - started > 1200:
                raise TimeoutError("Workers did not complete")
            time.sleep(0.5)
    finally:
        stop.set()
        thread.join()
    print(
        "Concurrent",
        both_active,
        "peak child RSS MiB",
        round(max(peak) / 2**20, 1),
        "authenticated probes",
        len(latency),
        "p95 ms",
        round(statistics.quantiles(latency, n=100)[94] * 1000, 2),
        "errors",
        errors,
        flush=True,
    )
    assert both_active and not errors
    for i, path in enumerate(paths):

        def read(name):
            return client.get(a + path + "/files/" + name).raise_for_status().json()

        assert read("05_Notebook/notebook_validation.json")["success"]
        if i:
            future = client.get(
                a + path + "/files/08_Reports/future_forecast.csv"
            ).raise_for_status()
            assert len(future.text.splitlines()) == 25
        else:
            client.get(
                a + path + "/files/07_Visualizations/model_evaluation/residuals.png"
            ).raise_for_status()
        assert (
            read("08_Reports/model_report.json")["metrics"] == states[i]["result"]["test_metrics"]
        )
        client.get(b + path + "/models/1/download").raise_for_status()
        print(read("10_Metadata/" + ("events.json" if i else "split.json")), flush=True)
    verify_archive(client, b + paths[0], source, root)


def verify_archive(client, url, source, root):
    with (
        client.stream("GET", url + "/zip") as response,
        (root / "project.zip").open("wb") as out,
    ):
        response.raise_for_status()
        for chunk in response.iter_bytes():
            out.write(chunk)
    with zipfile.ZipFile(root / "project.zip") as archive:
        raw = [s for s in archive.namelist() if "/01_Raw_Data/" in s]
        assert len(raw) == 1
        with archive.open(raw[0]) as file, source.open("rb") as original:
            assert (
                hashlib.file_digest(file, "sha256").digest()
                == hashlib.file_digest(original, "sha256").digest()
            )
        print(
            "Archive validated",
            len(archive.namelist()),
            "members,",
            (root / "project.zip").stat().st_size,
            "bytes",
        )


if __name__ == "__main__":
    main(exercise)

"""TLC benchmark. Use --green for both fleets, --classification-only to check cutoffs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import ssl
import statistics
import sys
import threading
import time

import httpx
import psutil

from aads.scripts.deployment_smoke import main
from aads.scripts.load_test import verify_archive

SOAK = "--soak" in sys.argv
DUAL = "--green" in sys.argv
WORKFLOWS = (1,) if "--classification-only" in sys.argv else (1, 2, 0, 3, 4, 5, 6)
USERS = (
    ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")
    if SOAK or DUAL
    else ("alpha", "beta", "gamma")
)
N = len(USERS)
JOBS = [
    dict(user_objective="Regression for taxi fare", target_column="fare_amount"),
    dict(user_objective="Classify store and forward flag", target_column="store_and_fwd_flag"),
    dict(
        user_objective="Forecast hourly demand",
        time_column="tpep_pickup_datetime",
        event_interval="h",
        forecast_horizon=336,
    ),
    dict(user_objective="Cluster trips"),
    dict(user_objective="Anomaly detection"),
    dict(user_objective="Describe the dataset"),
    dict(
        user_objective="Regression for taxi fare",
        target_column="fare_amount",
        stream_features=["trip_distance", "passenger_count"],
    ),
]


def exercise(client, urls, password, root):
    source = Path(sys.argv[1])
    sources = [source, source.with_name("green.csv")] if DUAL else [source]
    if DUAL:
        assert all(10**9 <= path.stat().st_size <= 2 * 10**9 for path in sources)
    rows = [12672350, 11598224]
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
    context = ssl.create_default_context(cafile=str(root / "cert.pem"))
    with ExitStack() as stack, ThreadPoolExecutor(N) as pool:
        clients = [
            stack.enter_context(
                httpx.Client(
                    verify=context,
                    timeout=600,
                    trust_env=False,
                    limits=httpx.Limits(keepalive_expiry=2),
                )
            )
            for _ in USERS
        ]

        def upload(i):
            c = clients[i]
            url = urls[i % 2]
            c.post(
                url + "/api/login", json=dict(username=USERS[i], password=password)
            ).raise_for_status()
            source = sources[i % len(sources)]
            with source.open("rb") as f:
                result = (
                    c.post(url + "/api/upload", files={"file": ("trips.csv", f)})
                    .raise_for_status()
                    .json()
                )
            assert result["size_bytes"] == source.stat().st_size
            c.get(url + "/api/preview", params={"path": result["path"]}).raise_for_status()
            return result["path"]

        start = time.monotonic()
        uploads = list(pool.map(upload, range(N)))
        print("Uploaded files in", round(time.monotonic() - start, 2))
        for i, c in enumerate(clients):
            assert (
                c.get(urls[0] + "/api/preview", params={"path": uploads[i - 1]}).status_code == 404
            )
        stop = threading.Event()
        latency, errors, reconnects = [], [], []

        def read(c, url, **kwargs):
            try:
                return c.get(url, **kwargs)
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ReadTimeout, httpx.ConnectTimeout) as exc:
                reconnects.append(type(exc).__name__)
                print(
                    "Retrying interrupted GET",
                    type(exc).__name__,
                    round(time.monotonic() - started, 1),
                )
                return c.get(url, **kwargs)

        def monitor(i):
            n = 0
            while not stop.wait(0.6 if SOAK else 0.4):
                t = time.monotonic()
                try:
                    r = read(clients[i], urls[n % 2] + "/api/me", timeout=20).raise_for_status()
                    assert r.json()["user"] == USERS[i]
                    latency.append(time.monotonic() - t)
                except Exception as exc:
                    errors.append(str(exc))
                n += 1

        started = time.monotonic()
        threads = [pool.submit(monitor, i) for i in range(N)]
        process = psutil.Process()
        peak = running = 0
        pending = {}
        completed = elapsed = 0
        next_wave = 600
        previous = started
        duration = 7200 if SOAK else (1800 if DUAL else 180)

        def submit(job, user):
            spec = JOBS[job]
            if job == 1:
                # Set the validation floor before fitting. Test labels never choose a cutoff.
                spec = dict(spec, min_rare_recall=0.212 if DUAL and user % 2 else 0.136)
            if DUAL and user % 2 and job == 2:
                spec = dict(spec, time_column="lpep_pickup_datetime")
            run = (
                clients[user]
                .post(
                    urls[user % 2] + "/api/pipeline/run",
                    json=dict(data_path=uploads[user], **spec),
                )
                .raise_for_status()
                .json()
            )
            path = urls[1 - user % 2] + "/api/pipeline/" + run["run_id"]
            pending[path] = (job, user)
            assert read(clients[(user + 1) % N], path + "/result").status_code == 404
            return path

        try:
            archives = []
            for i in WORKFLOWS:
                for fleet in range(len(sources)):
                    user = (2 * i + fleet) % N if DUAL else i % N
                    path = submit(i, user)
                    if i == 0:
                        archives.append((user, path, sources[fleet]))
            while pending or elapsed < duration:
                now = time.monotonic()
                # A sleeping host must not count as active soak time.
                elapsed += min(now - previous, 5)
                previous = now
                if SOAK and next_wave < duration and elapsed >= next_wave:
                    wave = next_wave // 600
                    print(
                        "Wave",
                        wave,
                        "active seconds",
                        round(elapsed),
                        "probes",
                        len(latency),
                        "pending",
                        len(pending),
                    )
                    submit((0, 1, 2, 6)[wave % 4], wave % N)
                    submit((2, 6, 0, 1)[wave % 4], (wave + 1) % N)
                    next_wave += 600
                rss = active = 0
                for child in process.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, rss)
                for path, (i, user) in list(pending.items()):
                    c = clients[user]
                    fleet = user % len(sources)
                    expected = rows[fleet]
                    state = read(c, path + "/result").raise_for_status().json()
                    active += state["status"] == "running"
                    if state["status"] not in ("error", "completed"):
                        continue
                    del pending[path]
                    completed += 1
                    if state["status"] == "error":
                        print(i, state["error"])
                        errors.append(str(state["error"]))
                        continue
                    r = state["result"]
                    assert (
                        r["task_type"]
                        == (
                            "regression",
                            "classification",
                            "forecasting",
                            "clustering",
                            "anomaly",
                            "descriptive",
                            "regression",
                        )[i]
                    )
                    print(
                        sources[fleet].name,
                        i,
                        round(time.monotonic() - started, 1),
                        r["task_type"],
                        r.get("best_model_name"),
                        r.get("test_metrics"),
                        r.get("rolling"),
                        r.get("scan_summary"),
                        r.get("warning"),
                    )
                    try:
                        files = path + "/files/"
                        assert (
                            read(c, files + "05_Notebook/notebook_validation.json")
                            .raise_for_status()
                            .json()["success"]
                        )
                        read(c, files + "08_Reports/executive_summary.md").raise_for_status()
                        if i in (0, 1, 3, 4, 5):
                            scan = (
                                read(c, files + "10_Metadata/source_scan.json")
                                .raise_for_status()
                                .json()
                            )
                            assert scan["source_rows"] == expected
                        if i in (0, 1):
                            split = (
                                read(c, files + "10_Metadata/split.json").raise_for_status().json()
                            )
                            assert (
                                split["refit_rows"]
                                == split["train"] + split["validation"] + split["test"]
                            )
                            assert split["refit_rows"] + split["missing_targets"] == expected
                            assert split["train"] > expected * 0.55
                            read(c, files + "06_Models/full_refit.pkl").raise_for_status()
                        if i in (3, 4):
                            assert r["scan_summary"]["refit_rows"] == expected
                            import pyarrow.parquet as pq

                            local = root / "assignments.parquet"
                            with (
                                c.stream(
                                    "GET", files + "09_Experiments/source_assignments.parquet"
                                ) as resp,
                                local.open("wb") as f,
                            ):
                                resp.raise_for_status()
                                for chunk in resp.iter_bytes():
                                    f.write(chunk)
                            metadata = pq.read_metadata(local)
                            assert metadata.num_rows == expected
                            print(i, "verified assignments", metadata.num_rows)
                        if i in (0, 1, 2, 6):
                            read(c, path + "/models/1/download").raise_for_status()
                            assert (
                                read(c, files + "08_Reports/model_report.json")
                                .raise_for_status()
                                .json()["metrics"]
                                == r["test_metrics"]
                            )
                        if i == 2:
                            assert (
                                read(c, files + "10_Metadata/events.json")
                                .raise_for_status()
                                .json()["events"]
                                == expected
                            )
                            assert (
                                len(
                                    read(c, files + "08_Reports/future_forecast.csv")
                                    .raise_for_status()
                                    .text.splitlines()
                                )
                                == 337
                            )
                    except Exception as exc:
                        errors.append((i, repr(exc)))
                        print(errors[-1])
                running = max(active, running)
                if elapsed > duration + 3600:
                    raise TimeoutError(pending)
                time.sleep(1)
            for owner, archive, original in archives:
                try:
                    assert read(clients[(owner + 1) % N], archive + "/zip").status_code == 404
                    verify_archive(clients[owner], archive, original, root)
                except Exception as exc:
                    errors.append((original.name, repr(exc)))
        finally:
            stop.set()
            for thread in threads:
                thread.result()
            print(
                "completed",
                completed,
                "active",
                round(elapsed),
                "Seconds",
                round(time.monotonic() - started, 2),
                "concurrent jobs",
                running,
                "peak sampled child RSS MiB",
                round(peak / 2**20, 1),
                "probes",
                len(latency),
                "GET retries",
                len(reconnects),
                "first-attempt timeouts",
                sum(name.endswith("Timeout") for name in reconnects),
                "probes over 20 seconds including host suspension",
                sum(seconds > 20 for seconds in latency),
                "max probe seconds",
                round(max(latency, default=0), 2),
                "p95 ms",
                round(statistics.quantiles(latency, n=100)[94] * 1000, 2)
                if len(latency) > 1
                else None,
                "errors",
                errors[:10],
            )
        expected_jobs = len(WORKFLOWS) * len(sources) + (22 if SOAK else 0)
        assert running >= min(2, expected_jobs) and not errors and len(latency) >= (20000 if SOAK else 300)
        assert completed == expected_jobs


if __name__ == "__main__":
    main(exercise, USERS)

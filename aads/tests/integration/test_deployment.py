"""Exercise login isolation, concurrent consumers, interrupted jobs and retention."""
import json
import multiprocessing
import os
import threading
import time

import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient

from aads.api import jobs


def test_accounts(tmp_path, monkeypatch):
    from aads.api import server
    monkeypatch.setattr(server, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("AADS_ENV", "production")
    monkeypatch.delenv("AADS_ACCOUNTS", raising=False)
    with pytest.raises(RuntimeError, match="Accounts required"), TestClient(server.app):
        pass
    password = os.urandom(18).hex()
    encoded = PasswordHasher().hash(password)
    monkeypatch.setenv("AADS_ACCOUNTS", json.dumps({"alice": encoded, "bob": encoded}))
    with TestClient(server.app, base_url="https://testserver") as client:
        assert client.get("/api/settings").status_code == 401
        assert client.post("/api/login", json={"username": "alice", "password": "invalid"}).status_code == 401
        def login(user):
            response = client.post("/api/login", json={"username": user, "password": password})
            assert response.is_success and client.get("/api/me").json()["user"] == user
            assert "HttpOnly" in response.headers["set-cookie"] and "Secure" in response.headers["set-cookie"]
        login("alice")
        saved = client.cookies["aads_auth"]
        dataset = client.post("/api/upload", files={"file": ("a.csv", "x,y\n1,2")}).json()["path"]
        assert client.post("/api/logout").is_success
        client.cookies.set("aads_auth", saved)
        assert client.get("/api/me").status_code == 401
        client.cookies.clear()
        login("bob")
        assert client.get("/api/preview", params={"path": dataset}).status_code == 404
        login("alice")
        assert client.get("/api/preview", params={"path": dataset}).is_success
        assert client.post("/api/logout", headers={"Origin": "https://other.invalid"}).status_code == 403


def interrupted(root, owner, uid, payload, key, stop):
    path = root / "sessions" / owner / "runs" / ("Generated_Project_" + uid)
    path.mkdir(parents=True)
    os._exit(17)


def record(root, owner, uid, payload, key, stop):
    with (root / uid).open("x") as file:
        file.write(str(os.getpid()))
    time.sleep(.5)


def consume(root, callback):
    assert jobs.take_one(root, callback, {}, threading.Event())


def test_production_worker_isolates_training(tmp_path, monkeypatch):
    monkeypatch.setenv("AADS_ENV", "production")
    jobs.initialize(tmp_path)
    jobs.enqueue(tmp_path, "owner", "local", {"data_path": "data.csv", "execution_mode": "local"})
    stop = multiprocessing.get_context("spawn").Event()
    thread = threading.Thread(target=jobs.worker, args=(tmp_path, record, {}, stop))
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while jobs.get(tmp_path, "owner", "local")["status"] != "completed":
            assert time.monotonic() < deadline
            time.sleep(.1)
        assert int((tmp_path / "local").read_text()) != os.getpid()
    finally:
        stop.set()
        thread.join(10)
    assert not thread.is_alive()


def test_process_recovery_and_retention(tmp_path):
    jobs.initialize(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    def enqueue(uid):
        jobs.enqueue(tmp_path, "owner", uid, {"data_path": "data.csv", "execution_mode": "local"})
    enqueue("run_a")
    crashed = ctx.Process(target=consume, args=(tmp_path, interrupted))
    crashed.start()
    crashed.join(30)
    assert crashed.exitcode == 17
    enqueue("run_b")
    workers = [ctx.Process(target=consume, args=(tmp_path, record)) for _ in range(2)]
    for proc in workers:
        proc.start()
    for proc in workers:
        proc.join(30)
        assert proc.exitcode == 0
    assert (tmp_path / "run_a").read_text() != (tmp_path / "run_b").read_text()
    assert jobs.get(tmp_path, "owner", "run_a")["attempts"] == 2
    assert jobs.get(tmp_path, "owner", "run_a")["status"] == "completed"
    home = tmp_path / "sessions/owner"
    (home / "uploads").mkdir()
    upload = home / "uploads/data.csv"
    upload.touch()
    with jobs.database(tmp_path) as db:
        db.execute("UPDATE jobs SET updated=0")
        db.execute("INSERT INTO uploads VALUES ('owner','data.csv',0)")
    enqueue("run_c")
    jobs.cleanup(tmp_path, 1)
    assert upload.exists() and not list((home / "runs").iterdir())
    assert jobs.get(tmp_path, "owner", "run_a") is None
    jobs.update(tmp_path, "run_c", "error", "failed")
    jobs.cleanup(tmp_path, 1)
    assert not upload.exists()


def test_queue_limit_and_ai_recovery(tmp_path):
    jobs.initialize(tmp_path)
    for i in range(32):
        jobs.enqueue(tmp_path, "owner", str(i), {"data_path": "input", "execution_mode": "ai"})
    with pytest.raises(OverflowError):
        jobs.enqueue(tmp_path, "owner", "extra", {})
    with jobs.database(tmp_path) as db:
        db.execute("UPDATE jobs SET attempts=1 WHERE id='0'")
    assert jobs.take_one(tmp_path, record, {}, threading.Event())
    assert jobs.get(tmp_path, "owner", "0")["status"] == "error"
    assert not (tmp_path / "0").exists()


def test_ai_worker_affinity(tmp_path):
    jobs.initialize(tmp_path)
    keys = {}
    request = object()
    jobs.submit(tmp_path, "owner", "id", {"data_path": "input", "execution_mode": "ai"}, keys, request)
    assert not jobs.take_one(tmp_path, record, {}, threading.Event())
    seen = []
    def execute(root, owner, uid, payload, key, stop):
        seen.append(key)
    thread = threading.Thread(target=jobs.take_one, args=(tmp_path, execute, keys, threading.Event()))
    thread.start()
    thread.join(10)
    assert seen == [request] and not keys
    assert jobs.get(tmp_path, "owner", "id")["status"] == "completed"

"""Single-host durable queue. OS file locks release on worker death."""
import json
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
import shutil
import sqlite3
import time
from contextlib import contextmanager

from filelock import FileLock, Timeout

log = logging.getLogger(__name__)


@contextmanager
def database(root):
    db = sqlite3.connect(root / "jobs.sqlite3", timeout=15)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize(root):
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "initialize.lock"), database(root) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS jobs (
          id TEXT PRIMARY KEY, owner TEXT, payload TEXT, source TEXT,
          status TEXT, message TEXT, updated REAL, decision INTEGER, attempts INTEGER DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS pending ON jobs(status, updated);
        CREATE INDEX IF NOT EXISTS recent ON jobs(owner, updated DESC);
        CREATE TABLE IF NOT EXISTS uploads (owner TEXT, name TEXT PRIMARY KEY, created REAL);
        CREATE TABLE IF NOT EXISTS sessions (digest TEXT PRIMARY KEY, owner TEXT, expires REAL);
        """)


def enqueue(root, owner, uid, payload):
    with database(root) as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','running','waiting')").fetchone()[0] >= 32:
            raise OverflowError("Queue full. Retry later.")
        db.execute("INSERT INTO jobs (id, owner, payload, source, status, message, updated) VALUES (?,?,?,?,?,?,?)",
                   (uid, owner, json.dumps(payload), payload["data_path"], "queued", "Queued for training", time.time()))


def get(root, owner, uid):
    with database(root) as db:
        return db.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (uid, owner)).fetchone()


def update(root, uid, status, message):
    with database(root) as db:
        db.execute("UPDATE jobs SET status=?, message=?, updated=?, decision=NULL WHERE id=?",
                   (status, message, time.time(), uid))


def checkpoint(root, owner, uid, message, stop):
    update(root, uid, "waiting", message)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline and not stop.wait(.25):
        answer = get(root, owner, uid)["decision"]
        if answer is not None:
            update(root, uid, "running", "Checkpoint answered")
            return bool(answer)
    if stop.is_set():
        raise InterruptedError("Shutdown during approval")
    return False


def cleanup(root, days):
    # Only files registered by this queue qualify. Never prune legacy projects.
    cutoff = time.time() - days * 86400
    with database(root) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
        if days <= 0:
            return
        for row in db.execute("SELECT * FROM jobs WHERE status IN ('completed','error') AND updated < ? LIMIT 50", (cutoff,)).fetchall():
            folder = root / "sessions" / row["owner"] / "runs"
            for path in folder.glob("Generated_Project_" + row["id"] + "*"):
                if path.is_dir() and not path.is_symlink() and path.resolve().parent == folder.resolve():
                    shutil.rmtree(path)
            db.execute("DELETE FROM jobs WHERE id=?", (row["id"],))
            (root / (row["id"] + ".lock")).unlink(missing_ok=True)
        for row in db.execute("""SELECT * FROM uploads WHERE created < ? AND NOT EXISTS
                (SELECT 1 FROM jobs WHERE source=uploads.name AND status IN ('queued','running','waiting')) LIMIT 100""",
                              (cutoff,)).fetchall():
            (root / "sessions" / row["owner"] / "uploads" / row["name"]).unlink(missing_ok=True)
            db.execute("DELETE FROM uploads WHERE name=?", (row["name"],))


def submit(root, owner, uid, payload, keys, request):
    if request is None:
        return enqueue(root, owner, uid, payload)
    # Reserve the queued job on the process holding its credentials, even during long waits.
    reserved = FileLock(root / (uid + ".lock"), thread_local=False).acquire(timeout=0)
    keys[uid] = (request, reserved)
    try:
        enqueue(root, owner, uid, payload)
    except Exception:
        keys.pop(uid, None)
        with reserved:
            pass
        (root / (uid + ".lock")).unlink(missing_ok=True)
        raise


def take_one(root, execute, keys, stop, reserved_only=False):
    with database(root) as db:
        pending = db.execute("SELECT id FROM jobs WHERE status IN ('queued','running','waiting') ORDER BY updated").fetchall()
    for item in pending:
        uid = item["id"]
        if reserved_only and uid not in keys:
            continue
        try:
            with keys[uid][1] if uid in keys else FileLock(root / (uid + ".lock"), timeout=0):
                with database(root) as db:
                    row = db.execute("SELECT * FROM jobs WHERE id=?", (uid,)).fetchone()
                    if not row or row["status"] not in ("queued", "running", "waiting"):
                        continue
                    payload = json.loads(row["payload"])
                    ai = payload["execution_mode"] == "ai"
                    db.execute("UPDATE jobs SET attempts=attempts+1 WHERE id=?", (uid,))
                folder = root / "sessions" / row["owner"] / "runs" / ("Generated_Project_" + uid)
                try:
                    if not (folder / "10_Metadata/result.json").exists():
                        if ai and uid not in keys:
                            raise ValueError("Worker interrupted. Resubmit with your provider credentials.")
                        if row["attempts"] >= 3:
                            raise ValueError("Worker interrupted three times. Check memory and input size.")
                        if folder.exists():
                            folder.rename(folder.with_name(folder.name + ".partial" + str(row["attempts"])))
                        update(root, uid, "running", "Restarting interrupted run" if row["attempts"] else "Starting")
                        execute(root, row["owner"], uid, payload, keys.pop(uid)[0] if ai else None, stop)
                    update(root, uid, "completed", "Pipeline completed")
                except Exception as exc:
                    if stop.is_set() and not ai:
                        return True
                    if ai:
                        log.error("AI job %s failed (%s)", uid, type(exc).__name__)
                    else:
                        log.exception("Run %s failed", uid)
                    error = str(exc)[:500] if not ai else "AI run failed. Resubmit with provider credentials."
                    update(root, uid, "error", error)
                finally:
                    keys.pop(uid, None)
                return True
        except Timeout:
            continue
    return False


def _init_child(stop):
    global _stop
    _stop = stop


def _take_local(root, execute):
    return take_one(root, execute, {}, _stop)


def worker(root, execute, keys, stop):
    # Keep the job lock in the training process. Credentials stay in the API process.
    isolate = os.getenv("AADS_ENV", "development") != "development"
    pool = None
    next_cleanup = 0
    while not stop.is_set():
        try:
            if time.monotonic() >= next_cleanup:
                next_cleanup = time.monotonic() + 3600
                cleanup(root, int(os.getenv("AADS_RETENTION_DAYS", "0")))
            if not isolate or keys:
                taken = take_one(root, execute, keys, stop, reserved_only=isolate)
            else:
                if pool is None:
                    pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                                               initializer=_init_child, initargs=(stop,))
                taken = pool.submit(_take_local, root, execute).result()
            if taken:
                continue
        except Exception:
            if pool is not None:
                pool.shutdown(wait=False)
                pool = None
            log.exception("Queue maintenance failed")
        stop.wait(.5)
    if pool is not None:
        pool.shutdown()

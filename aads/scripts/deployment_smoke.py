"""Offline HTTPS smoke test with two independent workers and temporary storage."""
import ipaddress
import json
import os
import secrets
import socket
import ssl
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from argon2 import PasswordHasher
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519


def certificate(root):
    key = ed25519.Ed25519PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(hours=8))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
            .sign(key, None))
    (root / "cert.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (root / "key.pem").write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                    serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))


def check(client, urls, password, root):
    from sklearn.datasets import load_iris

    a, b = urls
    for url in urls:
        deadline = time.monotonic() + 120
        while True:
            try:
                assert client.get(url + "/api/me").status_code == 401
                break
            except httpx.ConnectError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(.5)
    client.post(a + "/api/login", json={"username": "test", "password": password}).raise_for_status()
    assert client.get(b + "/api/me").json()["user"] == "test"
    iris = load_iris(as_frame=True).frame.to_csv(index=False).encode()
    source = client.post(a + "/api/upload", files={"file": ("iris.csv", iris)}).raise_for_status().json()["path"]
    jobs = []
    for url in urls:
        payload = {"data_path": source, "user_objective": "Classify iris", "target_column": "target",
                   "autonomy": "semi_autonomous"}
        jobs.append("/api/pipeline/" + client.post(url + "/api/pipeline/run", json=payload).raise_for_status().json()["run_id"])
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        states = [client.get(url + path + "/result").json() for url, path in zip(urls, jobs)]
        assert all(s["status"] != "error" for s in states), states
        if all(s["status"] == "waiting" for s in states):
            break
        time.sleep(.5)
    else:
        raise TimeoutError("Workers did not reach concurrent checkpoints")
    for url, path in zip(reversed(urls), jobs):
        client.post(url + path + "/approval?accepted=true").raise_for_status()
    for url, path in zip(urls, jobs):
        with client.stream("GET", url + path + "/stream") as stream:
            stream.raise_for_status()
            events = [json.loads(line[6:]) for line in stream.iter_lines() if line.startswith("data: ")]
            assert events[-1]["type"] == "complete", events[-1]
        result = client.get(url + path + "/result").json()["result"]
        print("Iris", result["test_metrics"], flush=True)
        assert client.get(url + path + "/zip").content.startswith(b"PK")
    boundary = 2 * 1024 ** 3
    path = root / "upload.csv"
    with path.open("wb+") as file:
        file.write(iris)
        file.truncate(boundary)
        file.seek(0)
        upload = client.post(a + "/api/upload", files={"file": ("boundary.csv", file)}).raise_for_status().json()
        assert upload["size_bytes"] == boundary
        file.truncate(boundary + 1)
        file.seek(0)
        assert client.post(b + "/api/upload", files={"file": ("over.csv", file)}).status_code == 413
    client.post(b + "/api/logout").raise_for_status()
    assert client.get(a + "/api/me").status_code == 401
    print("HTTPS login, concurrent approvals, SSE, archives, 2 GiB and 2 GiB + 1 byte, logout passed")


def main(check=check, usernames=("test",)):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        certificate(root)
        password = secrets.token_urlsafe(32)
        env = dict(os.environ, TEMP=tmp, TMP=tmp, PYTHONIOENCODING="utf-8", AADS_ENV="production", AADS_WEB_STORAGE=str(root / "storage"),
                   AADS_ACCOUNTS=json.dumps({user: PasswordHasher().hash(password) for user in usernames}),
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        urls, procs = [], []
        try:
            for index in range(2):
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = str(sock.getsockname()[1])
                urls.append("https://127.0.0.1:" + port)
                command = [sys.executable, "-m", "uvicorn", "aads.api.server:app", "--host", "127.0.0.1",
                           "--timeout-keep-alive", "30", "--port", port, "--ssl-keyfile", str(root / "key.pem"), "--ssl-certfile", str(root / "cert.pem")]
                procs.append(subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL))
            context = ssl.create_default_context(cafile=str(root / "cert.pem"))
            with httpx.Client(verify=context, timeout=600, trust_env=False) as client:
                check(client, urls, password, root)
        finally:
            # Windows venv launchers can leave a child holding the job lock.
            import psutil
            for proc in procs:
                if proc.poll() is not None:
                    continue
                children = psutil.Process(proc.pid).children(recursive=True)
                for child in reversed(children):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                proc.terminate()
                proc.wait(timeout=20)
                psutil.wait_procs(children, timeout=20)


if __name__ == "__main__":
    main()

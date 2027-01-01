# Deploying AUDAS on one Linux host

Use the React build with FastAPI behind a TLS reverse proxy. Serve only the compiled frontend directory. Do not publish the repository, development server, Streamlit process, database or storage directory. The examples assume Python 3.11, a dedicated service account named `audas`, and code installed in `/opt/audas`.

## Install and provision

1. Create a virtual environment in `.venv` and install `requirements.txt`. Install the development extras for the tests with `.venv/bin/python -m pip install -e '.[dev]'`. Use `npm ci --prefix frontend` followed by `npm run build --prefix frontend`. Leave `VITE_API_URL` unset for this layout.
2. Run `.venv/bin/python -m aads.api.accounts` interactively for each operator-provisioned user. Put the resulting Argon2id hashes into a root-readable-only `/etc/audas.env`. Each username owns a persistent workspace. Never reassign an old username to a different person. Use the following format, replacing both placeholders with actual hashes.

```ini
AADS_ACCOUNTS='{"analyst":"<first hash>","reviewer":"<second hash>"}'
```

3. Review [the systemd service](../deploy/audas.service) and [the Nginx server block](../deploy/nginx.conf). Set your hostname and TLS certificate paths, choose the storage quota, size the memory limit and worker count for the machine, and confirm the retention period. Install the service in `/etc/systemd/system` and include the Nginx configuration in its HTTP context. Run `nginx -t` and `systemd-analyze verify /etc/systemd/system/audas.service` before activation. Serve one canonical HTTPS origin on port 443. Restrict the backend listener to the local proxy.
4. Start the service with `systemctl daemon-reload` and `systemctl enable --now audas`. Activate the verified proxy configuration. Check `/api/health` and confirm an anonymous request to `/api/me` receives 401. Sign in, upload a public fixture, launch a manual run, approve it, retrieve its archive, then sign out. A different account must receive 404 for the first user's result.

## Operations

- The supplied unit allows 30 seconds of HTTP keep-alive. The web client retries a failed GET once on network errors or a 30-second response timeout. It never retries a job submission. The supplied unit sets `AADS_ENV=production`. Startup fails without accounts. Sessions expire after eight hours. Restart every worker after account changes. Replacing a password hash invalidates existing sessions for that account. Never put provider credentials into this service environment or the built frontend. Previously used settings files and previously exposed credentials require separate removal and revocation by their owner.
- The service uses `AADS_WEB_STORAGE=/var/lib/audas`. Put it on a private, persistent local volume with reliable file locking. SQLite and per-job locks coordinate workers on this host. Avoid remote shares and multiple replicas with independent disks. Each API worker handles one training task at a time. Outside development, it dispatches local work to a separate spawned process so CPU-heavy Python code does not block the HTTP event loop. Include these processes when sizing memory. SQLite uses write-ahead logging. Keep the database and its sidecar files together. The shared limit is 32 active and queued jobs. Additional requests receive HTTP 429.
- Queue consumers reclaim interrupted local runs under the same ID, restarting from the source with a maximum of three attempts. Incomplete directories are retained separately. Approvals may be requested again. Only finished snapshots are downloadable. AI requests stay on the worker holding the credentials and need resubmission if that process dies. Account mode disables custom endpoints and local Ollama connections.
- The example service sets `AADS_RETENTION_DAYS=30`. Hourly cleanup permanently removes expired managed runs, including partial attempts, and expired uploads unused by active jobs. Set 0 to disable deletion, the default for development. Legacy directories are outside this policy. Stop workers and back up the entire volume together. Treat archives, logs and backups as sensitive. Test restoration before relying on backups.
- Monitor disk usage for proxy buffering, uploads, intermediate tables, plots, archives and temporary files. Check service logs, failed jobs, queue delay, HTTP 429 responses and memory pressure. The 8 GiB service limit is an example. Large or compressed datasets may exceed it. Only accept data from trusted account holders. Evaluate models against application-specific acceptance thresholds before using predictions.

## Repeat the checks

Run `python -m pytest -q` and `python -m aads.scripts.deployment_smoke` from the repository root in the project environment. The latter uses two temporary TLS servers on loopback, a disposable certificate and account, and up to several GiB of temporary disk space. It checks cross-worker login, concurrent jobs, approvals, progress streaming, downloads, logout and upload limits. It does not install or modify the system services.

See the [1.38 GB concurrent workload](load-test.md) for resource measurements, limitations and cleanup. Each job retains a raw snapshot in addition to the account upload. Budget disk per queued job and for proxy buffers, conversions and ZIP creation. Restart all workers together when deploying code changes. A worker that imports a module mid-run can otherwise mix versions.

The [real-data integration tests](../aads/tests/integration/test_real_data.py) use local copies distributed with scikit-learn and Matplotlib. The tests upload CSVs, run the actual agents, inspect notebook validation and archived outputs, and check independent test metrics where applicable.

| Data | Workflow | Observed result |
|---|---|---|
| Wisconsin breast cancer, 569 rows | Classification via Polars | Logistic regression, accuracy 0.9649, F1 0.9718 for label 1 (benign) |
| Diabetes, 442 rows | Regression via DuckDB | Ridge, RMSE 53.4546, R² 0.4607 |
| Matplotlib Stocks.csv, 390 month-start IBM observations | Forecasting via pandas | LocalLevel with calendar and recent level fallback, fixed-origin RMSE 13.1877 and R² −0.4933. Rolling RMSE 13.5647 across seven blocks. See the [forecast comparison](load-test.md#two-fleet-benchmark) |
| Iris, 150 rows | Descriptive, clustering and anomaly detection | Forced large-file mode for clustering and anomaly detection. 80 rows retained before cleaning and 150 assignments verified for each |

These are software verification fixtures. The forecast received a weak-performance warning. The unsupervised scores and flags do not establish ground-truth accuracy.

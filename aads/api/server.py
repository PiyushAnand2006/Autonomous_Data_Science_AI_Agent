"""
AUDAS REST API — FastAPI backend wrapping the existing AADSOrchestrator.

Run via:
    uvicorn aads.api.server:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import re
import tempfile
from contextvars import ContextVar
from fastapi import Request
from starlette.background import BackgroundTask
from aads.tools.loaders.registry import LoaderRegistry
import json
import math
import multiprocessing
import os
import time
from contextlib import asynccontextmanager
from aads.api import jobs, accounts
from pydantic import Field
import sys
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from aads.agents.orchestrator import AADSOrchestrator
from aads.core.config import AADSConfig
from aads.core.llm import DEFAULT_PROVIDER_MODELS, list_provider_models, test_llm_connection
from aads.core.paths import ensure_within, sanitize_filename
from aads.core.schemas import AutonomyMode, ExecutionEngine
from aads.scripts.generate_sample_data import generate_churn_dataset

# ──────────────────────────────────────────────────────────────────────────────
# App & CORS
# ──────────────────────────────────────────────────────────────────────────────
def storage():
    return Path(os.environ.get("AADS_WEB_STORAGE", _PROJECT_ROOT / "storage")).resolve()


_keys = {}


@asynccontextmanager
async def lifespan(app):
    app.state.accounts = accounts.configured()
    root = storage()
    jobs.initialize(root)
    stop = multiprocessing.get_context("spawn").Event() if app.state.accounts else threading.Event()
    thread = threading.Thread(target=jobs.worker, args=(root, execute, _keys, stop), daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        await asyncio.to_thread(thread.join, 2)


app = FastAPI(
    lifespan=lifespan,
    title="AUDAS API",
    description="Autonomous AI Data Scientist (AUDAS) — REST backend",
    version="1.0.0",
)

origins = os.getenv("AADS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173").split(",")
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True,
                   allow_methods=["GET", "POST", "PUT"], allow_headers=["Content-Type"])

_owner = ContextVar("owner")
MAX_UPLOAD = 2 * 1024 ** 3


@app.middleware("http")
async def session_scope(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and origin not in origins and origin != str(request.base_url).rstrip("/"):
        return JSONResponse({"detail": "Origin denied"}, status_code=403)
    if request.url.path == "/api/upload" and not request.headers.get("content-length", "").isdigit():
        return JSONResponse({"detail": "Content-Length required"}, status_code=411)
    if request.url.path == "/api/upload" and int(request.headers["content-length"]) > MAX_UPLOAD + 65536:
        return JSONResponse({"detail": "Maximum upload is 2 GiB"}, status_code=413)
    users = app.state.accounts
    if users:
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "Use the same origin"}, status_code=403)
        if request.url.scheme != "https":
            return JSONResponse({"detail": "HTTPS required"}, status_code=403)
        if request.url.path.startswith("/api/") and request.url.path not in ("/api/health", "/api/login"):
            token = request.cookies.get("aads_auth", "")
            user, owner, request.state.last = await asyncio.to_thread(
                accounts.authenticate, storage(), token, users, request.url.path == "/api/me"
            )
            if not user:
                return JSONResponse({"detail": "Login required"}, status_code=401)
            _owner.set(owner)
            request.state.user = user
        response = await call_next(request)
        response.headers["Cache-Control"] = "private, no-store"
        return response
    token = request.cookies.get("aads_session", "")
    new = not re.fullmatch("[a-f0-9]{64}", token)
    if new:
        token = secrets.token_hex(32)
    _owner.set(hashlib.sha256(token.encode()).hexdigest())
    response = await call_next(request)
    if new:
        secure = request.url.scheme == "https"
        response.set_cookie("aads_session", token, httponly=True, secure=secure,
                            samesite="none" if secure else "lax", max_age=86400 * 30)
    response.headers["Cache-Control"] = "private, no-store"
    return response


def _home():
    return storage() / "sessions" / _owner.get()


def _dataset(name):
    if name == "sample_churn.csv":
        return _PROJECT_ROOT / "data" / name
    if not re.fullmatch(r"[a-f0-9]{32}\.(csv|xlsx|parquet)", name):
        raise HTTPException(400, "Invalid dataset ID")
    path = _home() / "uploads" / name
    if not path.is_file():
        raise HTTPException(404, "Upload missing")
    return path


# ──────────────────────────────────────────────────────────────────────────────
@app.post("/api/login")
def login(body: accounts.Login, request: Request):
    return accounts.login(storage(), app.state.accounts, body, request.cookies.get("aads_auth", ""))


@app.post("/api/logout")
def logout(request: Request):
    with jobs.database(storage()) as db:
        db.execute("DELETE FROM sessions WHERE digest=?", (accounts.digest(request.cookies.get("aads_auth", "")),))
    response = JSONResponse({"ok": True})
    response.delete_cookie("aads_auth")
    return response


@app.get("/api/me")
def me(request: Request):
    if app.state.accounts:
        return {"user": request.state.user, "last_run": request.state.last}
    with jobs.database(storage()) as db:
        return {"user": None, "last_run": accounts.last_run(db, _owner.get())}


class PipelineRequest(BaseModel):
    data_path: str
    user_objective: str
    target_column: Optional[str] = None
    execution_mode: str = "local"
    autonomy: str = "fully_autonomous"
    engine: str = "pandas"
    random_seed: int = Field(default=42, ge=0, le=4294967295)
    stream_features: list[str] = Field(default_factory=list, max_length=32)
    event_interval: Optional[str] = None
    min_rare_recall: float | None = Field(default=None, gt=0, le=1)
    forecast_horizon: int = Field(default=7, ge=0, le=4096)
    time_column: Optional[str] = None
    storage_dir: str = ""
    # AI-mode fields
    llm_provider: str = "openrouter"
    llm_model: str = "anthropic/claude-3.5-sonnet"
    llm_api_key: Optional[str] = None
    custom_base_url: Optional[str] = None
    custom_provider_name: Optional[str] = None


class TestConnectionRequest(BaseModel):
    provider: str
    model: str
    api_key: str
    base_url: Optional[str] = None


class FetchModelsRequest(BaseModel):
    provider: str
    api_key: str
    base_url: Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────────
# Endpoints: Health
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {"status": "ok", "service": "aads-api"}


# ──────────────────────────────────────────────────────────────────────────────
# Endpoints: File Upload
# ──────────────────────────────────────────────────────────────────────────────
@app.post("/api/upload")
def upload_file(file: UploadFile = File(...)):
    temp_dir = _home() / "uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    original_name = sanitize_filename(file.filename or "uploaded_dataset")
    # Store under a server-generated name so no user text reaches the
    # filesystem path; the original name is echoed back for display only.
    suffix = Path(original_name).suffix.lower()
    if suffix not in (".csv", ".xlsx", ".parquet"):
        raise HTTPException(400, "Expected CSV, XLSX or Parquet")
    if file.size is None or file.size > MAX_UPLOAD:
        raise HTTPException(413, "Maximum upload is 2 GiB")
    clean_filename = f"{uuid.uuid4().hex}{suffix}"
    dest = ensure_within(temp_dir, temp_dir / clean_filename)
    
    import shutil
    if shutil.disk_usage(temp_dir).free < file.size * 2 + 64 * 1024**2:
        raise HTTPException(507, "Insufficient space for upload and run snapshot")
    try:
        with open(dest, "xb") as buffer:
            shutil.copyfileobj(file.file, buffer, length=1024**2)
        with jobs.database(storage()) as db:
            db.execute("INSERT INTO uploads VALUES (?,?,?)", (_owner.get(), clean_filename, time.time()))
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    size_bytes = dest.stat().st_size
    return {
        "filename": original_name,
        "path": clean_filename,
        "size_bytes": size_bytes,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Endpoints: Sample Data
# ──────────────────────────────────────────────────────────────────────────────
@app.post("/api/sample-data")
def create_sample_data():
    sample_dir = _PROJECT_ROOT / "data"
    sample_dir.mkdir(parents=True, exist_ok=True)
    data_path = sample_dir / "sample_churn.csv"
    if not data_path.exists():
        generate_churn_dataset(data_path, n_samples=500)
    return {"path": data_path.name, "filename": "sample_churn.csv", "rows": 500, "features": 9}


# ──────────────────────────────────────────────────────────────────────────────
# Endpoints: Pipeline — Launch
# ──────────────────────────────────────────────────────────────────────────────
def execute(root, owner, run_id, payload, key, stop):
    _owner.set(owner)
    req = key if key is not None else PipelineRequest(**payload)
    req.data_path = str(_dataset(req.data_path))

    def _on_progress(message):
        jobs.update(root, run_id, "running", message)

    def _approve(message):
        return jobs.checkpoint(root, owner, run_id, message, stop)

    autonomy_map = {
        "fully_autonomous": AutonomyMode.FULLY_AUTONOMOUS,
        "semi_autonomous": AutonomyMode.SEMI_AUTONOMOUS,
        "manual_approval": AutonomyMode.MANUAL_APPROVAL,
    }
    engine_map = {
        "pandas": ExecutionEngine.PANDAS,
        "polars": ExecutionEngine.POLARS,
        "duckdb": ExecutionEngine.DUCKDB,
    }

    cfg_kwargs: Dict[str, Any] = {
        "execution_mode": req.execution_mode,
        "random_seed": req.random_seed,
        "stream_features": req.stream_features, "event_interval": req.event_interval,
        "min_rare_recall": req.min_rare_recall,
        "forecast_horizon": req.forecast_horizon, "time_column": req.time_column,
        "default_engine": engine_map.get(req.engine, ExecutionEngine.PANDAS),
        "top_models_count": 4,
    }
    cfg_kwargs["storage_dir"] = str(_home() / "runs")
    if req.execution_mode == "ai":
        cfg_kwargs["llm_provider"] = req.llm_provider
        cfg_kwargs["llm_model"] = req.llm_model
        cfg_kwargs["llm_api_key"] = None
        if req.llm_api_key and req.llm_api_key.strip():
            cfg_kwargs["llm_api_key"] = req.llm_api_key.strip()
        if req.custom_base_url and req.custom_base_url.strip():
            cfg_kwargs["custom_base_url"] = req.custom_base_url.strip()
        if req.custom_provider_name and req.custom_provider_name.strip():
            cfg_kwargs["custom_provider_name"] = req.custom_provider_name.strip()

    config = AADSConfig(**cfg_kwargs)
    orchestrator = AADSOrchestrator(config=config, storage_root=config.storage_root)

    result = orchestrator.run_pipeline(
        run_id=run_id,
        data_path=req.data_path,
        user_objective=req.user_objective,
        target_column=req.target_column if req.target_column and req.target_column.strip() else None,
        autonomy_mode=autonomy_map.get(req.autonomy, AutonomyMode.FULLY_AUTONOMOUS),
        progress_callback=_on_progress,
        approval_callback=_approve,
    )

    serialized = _serialize_result(result)
    result_path = Path(result["run_dir"]) / "10_Metadata/result.json"
    temp = result_path.with_suffix(".tmp")
    temp.write_text(json.dumps(serialized, allow_nan=False), encoding="utf8")
    temp.replace(result_path)


def _find_run_dir(run_id: str) -> Optional[Path]:
    if not re.fullmatch("run_[0-9a-f]{32}", run_id):
        return None
    folder = _home() / "runs" / f"Generated_Project_{run_id}"
    return folder if (folder / "10_Metadata/result.json").is_file() else None


def sanitize_json(obj: Any) -> Any:
    """Recursively convert objects to JSON-compliant primitives (handling NaN, inf, numpy types, pydantic, paths)."""
    if obj is None:
        return None
    if isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    
    # Check for numpy types safely without hard dependency on numpy imports
    type_name = type(obj).__name__
    module_name = type(obj).__module__
    if "numpy" in module_name:
        if "int" in type_name:
            return int(obj)
        if "float" in type_name:
            val = float(obj)
            return None if (math.isnan(val) or math.isinf(val)) else val
        if "bool" in type_name:
            return bool(obj)
        if hasattr(obj, "tolist"):
            return sanitize_json(obj.tolist())
    
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if hasattr(obj, "model_dump"):
        return sanitize_json(obj.model_dump())
    if hasattr(obj, "dict"):
        try:
            return sanitize_json(obj.dict())
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        try:
            return sanitize_json(vars(obj))
        except Exception:
            pass
    return str(obj)


def _serialize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Convert pipeline result to JSON-safe dict."""
    run_dir_str = str(result.get("run_dir") or "")
    run_dir = Path(run_dir_str) if run_dir_str else None
    models_dir = run_dir / "06_Models" if run_dir and run_dir.exists() else None

    top_models = [{k: v for k, v in model.items() if k != "model"}
                  for model in result["top_models"]]
    state = result.get("state")
    dq = result.get("data_quality_report")
    if dq is None and state is not None:
        dq = getattr(state, "data_quality_report", None)

    dq_score = dq.overall_score
    serialized = {
        "run_id": str(result.get("run_id") or ""),
        "test_metrics": result["test_metrics"],
        "forecast": result.get("forecast"),
        "rolling": result.get("rolling"),
        "baseline_rmse": result.get("baseline_rmse"),
        "warning": result.get("warning"),
        "selection_metric": result["selection_metric"],
        "best_model_name": str(result.get("best_model_name") or ""),
        "best_metrics": sanitize_json(result.get("best_metrics", {})),
        "top_models": top_models,
        "total_artifacts": int(result.get("total_artifacts", 0)),
        "executive_summary": str(result.get("executive_summary") or ""),
        "data_quality_score": float(dq_score),
        "quality_label": result.get("quality_label", "Data Health Score"),
        "scan_summary": getattr(state, "scan_summary", {}),
        "task_type": None,
    }

    # Extract task type from state
    if state is not None:
        tt = getattr(state, "task_type", None)
        if tt is not None:
            serialized["task_type"] = str(tt.value if hasattr(tt, "value") else tt)

    # Extract EDA findings
    eda = result.get("eda_findings")
    if eda is not None:
        serialized["eda_findings"] = sanitize_json(eda)

    rows = json.loads((models_dir / "model_comparison.json").read_text(encoding="utf8")) if top_models else []
    for row in rows:
        row["training_time"] = row.pop("training_time_seconds")
    serialized["all_candidates"] = rows
    return sanitize_json(serialized)


@app.post("/api/pipeline/run")
def launch_pipeline(req: PipelineRequest):
    if req.storage_dir or req.engine not in ("pandas", "polars", "duckdb"):
        raise HTTPException(400, "Invalid engine or storage override")
    if req.execution_mode not in ("local", "ai") or req.autonomy not in ("fully_autonomous", "semi_autonomous", "manual_approval"):
        raise HTTPException(400, "Invalid run mode")
    if req.execution_mode == "ai" and req.llm_provider not in ("ollama", "custom") and not (req.llm_api_key or "").strip():
        raise HTTPException(400, "Enter a provider key for this session")
    if req.execution_mode == "local":
        req.custom_base_url = req.custom_provider_name = None
    elif app.state.accounts and (req.llm_provider not in DEFAULT_PROVIDER_MODELS or req.llm_provider in ("ollama", "custom")):
        raise HTTPException(400, "Choose a hosted provider")
    source = _dataset(req.data_path)
    if req.event_interval or req.stream_features:
        if req.execution_mode != "local" or source.suffix == ".xlsx":
            raise HTTPException(400, "Streaming requires local mode and CSV or Parquet")
        if req.event_interval and (req.event_interval not in ("h", "D") or not req.time_column or req.stream_features):
            raise HTTPException(400, "Choose a time column and hourly or daily event counts")
        if req.stream_features and not req.target_column:
            raise HTTPException(400, "Provide a numeric regression target")
    if source.suffix == ".xlsx" and req.engine != "pandas":
        raise HTTPException(400, "Excel requires pandas")
    run_id = f"run_{uuid.uuid4().hex}"
    ai = req.execution_mode == "ai"
    payload = ({"execution_mode": "ai", "data_path": req.data_path} if ai
               else req.model_dump(exclude={"llm_api_key", "llm_provider", "llm_model"}))
    try:
        jobs.submit(storage(), _owner.get(), run_id, payload, _keys, req if ai else None)
    except OverflowError as exc:
        raise HTTPException(429, str(exc)) from exc
    return {"run_id": run_id, "status": "queued"}


@app.post("/api/pipeline/{run_id}/approval")
def approve(run_id: str, accepted: bool):
    if not jobs.get(storage(), _owner.get(), run_id):
        raise HTTPException(404, "Unknown run")
    with jobs.database(storage()) as db:
        changed = db.execute("UPDATE jobs SET decision=? WHERE id=? AND owner=? AND status='waiting' AND decision IS NULL",
                             (accepted, run_id, _owner.get())).rowcount
    if not changed:
        raise HTTPException(409, "No pending checkpoint")
    return {"accepted": accepted}


@app.get("/api/pipeline/{run_id}/stream")
def pipeline_stream(run_id: str):
    root, owner = storage(), _owner.get()
    if not jobs.get(root, owner, run_id):
        raise HTTPException(404, "Unknown run")

    async def event_generator():
        last = None
        while True:
            row = await asyncio.to_thread(jobs.get, root, owner, run_id)
            if not row:
                return
            kind = {"completed": "complete", "error": "error", "waiting": "approval"}.get(row["status"], "progress")
            if row["updated"] != last:
                msg = {"type": kind, "message": row["message"]}
                yield f"data: {json.dumps(msg)}\n\n"
                last = row["updated"]
                if kind in ("complete", "error"):
                    return
            else:
                yield ": ping\n\n"
            await asyncio.sleep(.5)

    return StreamingResponse(event_generator(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no"})


@app.get("/api/pipeline/runs")
def list_all_pipeline_runs():
    runs = []
    files = (_home() / "runs").glob("Generated_Project_*/10_Metadata/result.json")
    for file in sorted(files, key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            result = json.loads(file.read_text(encoding="utf8"))
        except FileNotFoundError:
            continue
        runs.append({"run_id": result["run_id"], "best_model": result["best_model_name"],
                     "artifacts_count": result["total_artifacts"], "status": "completed"})
    return {"runs": runs}


@app.get("/api/pipeline/latest")
def get_latest_pipeline_result():
    runs = list_all_pipeline_runs()["runs"]
    return get_pipeline_result(runs[0]["run_id"]) if runs else {"status": "idle", "result": None}


@app.get("/api/pipeline/{run_id}/result")
def get_pipeline_result(run_id: str):
    entry = jobs.get(storage(), _owner.get(), run_id)
    if entry and entry["status"] != "completed":
        return {"status": entry["status"], "result": None,
                "error": entry["message"] if entry["status"] == "error" else None,
                "checkpoint": entry["message"] if entry["status"] == "waiting" else None}
    folder = _find_run_dir(run_id)
    if not folder:
        raise HTTPException(404, "Run unavailable")
    result = json.loads((folder / "10_Metadata/result.json").read_text(encoding="utf8"))
    return JSONResponse({"status": "completed", "result": result, "error": None})


@app.get("/api/pipeline/{run_id}/files")
def list_pipeline_files(run_id: str):
    run_dir = _find_run_dir(run_id)
    if not run_dir or not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run directory for {run_id} not found")

    folder_descriptions = {
        "01_Raw_Data": "Immutable original uploaded dataset copies",
        "02_Cleaned_Data": "Sanitized, deduplicated and type-validated data",
        "03_Feature_Engineered_Data": "Interaction, domain, and temporal engineered features",
        "04_ML_Ready_Data": "Imputed, scaled, and adaptively encoded ML matrices",
        "05_Notebook": "Self-contained, reproducible Jupyter Notebook",
        "06_Models": "Top serialized model artifacts (.pkl) and metadata",
        "07_Visualizations": "High-resolution EDA and model diagnostic plots",
        "08_Reports": "Executive business insights in PDF, Word (DOCX), Markdown & JSON",
        "09_Experiments": "Complete benchmark log of all evaluated algorithms",
        "10_Metadata": "Full agent execution state and dataset metadata",
    }

    folders = {}
    for p in sorted(run_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(run_dir).as_posix()
            top_folder = p.relative_to(run_dir).parts[0] if len(p.relative_to(run_dir).parts) > 1 else "Root"
            if top_folder not in folders:
                folders[top_folder] = {
                    "name": top_folder,
                    "description": folder_descriptions.get(top_folder, "Generated artifacts"),
                    "files": [],
                }
            folders[top_folder]["files"].append({
                "path": rel,
                "name": p.name,
                "size_kb": round(p.stat().st_size / 1024, 2),
            })

    return {"folders": folders}


@app.get("/api/pipeline/{run_id}/files/{file_path:path}")
def download_pipeline_file(run_id: str, file_path: str, download: bool = True):
    run_dir = _find_run_dir(run_id)
    if not run_dir or not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run directory for {run_id} not found")

    full_path = (run_dir / file_path).resolve()
    if not full_path.is_relative_to(run_dir.resolve()) or not full_path.is_file():
        raise HTTPException(404, "Unknown artifact")

    suffix = full_path.suffix.lower()
    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".svg": "image/svg+xml",
        ".webp": "image/webp",
        ".json": "application/json",
        ".csv": "text/csv",
        ".md": "text/markdown",
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".ipynb": "application/json",
        ".pkl": "application/octet-stream",
    }
    media_type = media_types.get(suffix, "application/octet-stream")

    if download:
        return FileResponse(
            full_path,
            media_type=media_type,
            filename=full_path.name,
            headers={"Content-Disposition": f'attachment; filename="{full_path.name}"'}
        )
    return FileResponse(full_path, media_type=media_type)


@app.get("/api/pipeline/{run_id}/zip")
def download_pipeline_zip(run_id: str):
    run_dir = _find_run_dir(run_id)
    if not run_dir or not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run directory for {run_id} not found")

    zip_buffer = tempfile.SpooledTemporaryFile(max_size=4 * 1024 ** 2)
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for fpath in run_dir.rglob("*"):
            if fpath.is_file():
                arcname = f"AI_Data_Science_Project/{fpath.relative_to(run_dir)}"
                zf.write(fpath, arcname)
    zip_buffer.seek(0)

    return StreamingResponse(
        iter(lambda: zip_buffer.read(65536), b""),
        background=BackgroundTask(zip_buffer.close),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="AI_Data_Science_Project_{run_id}.zip"'
        },
    )


@app.get("/api/pipeline/{run_id}/visualizations")
def get_pipeline_visualizations(run_id: str):
    run_dir = _find_run_dir(run_id)
    if not run_dir or not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run directory for {run_id} not found")

    viz_dir = run_dir / "07_Visualizations"
    if not viz_dir.exists():
        return {"run_id": run_id, "total": 0, "images": []}

    category_titles = {
        "distributions": "DISTRIBUTIONS",
        "correlations": "CORRELATIONS",
        "categorical": "CATEGORICAL",
        "outliers": "OUTLIERS",
        "model_evaluation": "MODEL_EVALUATION",
    }

    images = []
    for p in sorted(viz_dir.rglob("*.png")):
        if p.is_file():
            rel = p.relative_to(run_dir).as_posix()
            category_slug = p.parent.name.lower()
            category_name = category_titles.get(category_slug, p.parent.name.upper())
            images.append({
                "path": rel,
                "name": p.name,
                "category": category_name,
                "category_slug": category_slug,
                "url": f"/api/pipeline/{run_id}/files/{rel}",
            })

    return {"run_id": run_id, "total": len(images), "images": images}


@app.get("/api/pipeline/{run_id}/models/{rank}/download")
def download_ranked_model(run_id: str, rank: int):
    run_dir = _find_run_dir(run_id)
    if not run_dir or not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run directory for {run_id} not found")

    models_dir = run_dir / "06_Models"
    if not (models_dir / "model_metadata.json").exists():
        raise HTTPException(status_code=404, detail="Models directory not found")

    manifest = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf8"))
    model = next((m for m in manifest["top_models"] if m["rank"] == rank), None)
    if not model:
        raise HTTPException(404, "Rank unavailable")
    target_file = ensure_within(models_dir, models_dir / model["filename"])
    return FileResponse(
        target_file,
        filename=target_file.name,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{target_file.name}"'}
    )




# ──────────────────────────────────────────────────────────────────────────────
# Endpoints: Settings & LLM
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/api/settings")
def get_settings():
    return {"settings": {}, "default_models": DEFAULT_PROVIDER_MODELS, "hosted_only": bool(app.state.accounts)}


@app.post("/api/test-connection")
def test_connection(body: TestConnectionRequest):
    if app.state.accounts and (body.provider not in DEFAULT_PROVIDER_MODELS or body.provider in ("custom", "ollama")):
        raise HTTPException(400, "Choose a hosted provider")
    if body.provider not in ("ollama", "custom") and not body.api_key.strip():
        raise HTTPException(400, "Provider key required")
    ok, msg = test_llm_connection(body.provider, body.model, body.api_key, base_url=body.base_url)
    return {"success": ok, "message": msg}


@app.post("/api/fetch-models")
def fetch_models(body: FetchModelsRequest):
    if app.state.accounts and (body.provider not in DEFAULT_PROVIDER_MODELS or body.provider in ("custom", "ollama") or not body.api_key.strip()):
        raise HTTPException(400, "Choose a hosted provider and supply a key")
    models = list_provider_models(body.provider, body.api_key)
    return {"provider": body.provider, "models": models, "count": len(models)}


# ──────────────────────────────────────────────────────────────────────────────
# Endpoints: Dataset Preview
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/api/preview")
def preview_dataset(path: str, rows: int = 6):
    import pandas as pd

    rows = max(1, min(rows, 100))
    file_path = _dataset(path)
    try:
        if file_path.suffix == ".parquet":
            from pyarrow.parquet import ParquetFile
            parquet = ParquetFile(file_path)
            batch = next(parquet.iter_batches(batch_size=rows), None)
            df = batch.to_pandas() if batch else pd.DataFrame(columns=parquet.schema.names)
            total = parquet.metadata.num_rows
        else:
            df = LoaderRegistry().load(file_path, nrows=rows + 1)
            total = len(df) if len(df) <= rows else f"{rows}+"
    except Exception as exc:
        raise HTTPException(400, "Unable to preview dataset") from exc

    preview = df.head(rows)
    clean_rows = []
    for row in preview.values.tolist():
        clean_rows.append([None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v for v in row])

    return JSONResponse(content=sanitize_json({
        "columns": list(preview.columns),
        "rows": clean_rows,
        "total_rows": total,
        "total_columns": len(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }))

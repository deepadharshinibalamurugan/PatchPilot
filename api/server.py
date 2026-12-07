from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api.telemetry import TelemetryStore
from core.orchestrator import PatchOrchestrator
from core.runner import TestRunner

load_dotenv()

app = FastAPI(title="PatchPilot API", version="0.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UI_DIR = Path(__file__).resolve().parent.parent / "ui"
if UI_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

store = TelemetryStore()
_ACTIVE_RUNS: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()


class AuditRequest(BaseModel):
    target_repo: str = Field(default="demo_repo")
    max_retries: int = Field(default=3, ge=1, le=5)
    dry_run: bool = Field(default=False)
    auto_promote: bool = Field(default=False)
    model: str | None = Field(default=None)
    timeout: float = Field(default=60.0, gt=0)


class ApplyPatchRequest(BaseModel):
    target_repo: str = Field(default="demo_repo")
    max_retries: int = Field(default=3, ge=1, le=5)
    model: str | None = Field(default=None)


def _normalize_model(model: str | None) -> str | None:
    cleaned = (model or "").strip()
    if not cleaned or cleaned.lower() in {"string", "null", "none"}:
        return None
    return cleaned


def _resolve_target_repo(raw_target: str) -> tuple[Path, Path | None, bool]:
    """Resolve either a local directory or a public HTTPS GitHub repository URL."""
    target = (raw_target or "").strip()
    if target.startswith("https://github.com/"):
        tmp_dir = Path(tempfile.mkdtemp(prefix="patchpilot_gh_"))
        clone_dest = tmp_dir / "repo"
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", target, str(clone_dest)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0 or not clone_dest.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise HTTPException(
                status_code=400,
                detail=f"Git clone failed: {(proc.stderr or proc.stdout).strip()[:240]}",
            )
        return clone_dest, tmp_dir, True

    repo = Path(target).resolve()
    if not repo.is_dir():
        raise HTTPException(status_code=400, detail=f"Repository not found: {raw_target}")
    return repo, None, False


def _execute_audit(run_id: str, req: AuditRequest, repo_path: Path, cleanup_dir: Path | None) -> None:
    def on_progress(msg: str) -> None:
        with _LOCK:
            if run_id in _ACTIVE_RUNS:
                _ACTIVE_RUNS[run_id]["logs"].append(msg)

    try:
        orchestrator = PatchOrchestrator(
            repo_path,
            max_retries=req.max_retries,
            model=_normalize_model(req.model),
            auto_promote=req.auto_promote,
            dry_run=req.dry_run,
            runner=TestRunner(timeout=req.timeout),
            progress=on_progress,
        )
        report = orchestrator.run()
        saved = store.record_run(report, run_id=run_id)
        with _LOCK:
            _ACTIVE_RUNS[run_id]["state"] = "completed"
            _ACTIVE_RUNS[run_id]["result"] = saved
    except Exception as exc:
        with _LOCK:
            _ACTIVE_RUNS[run_id]["state"] = "error"
            _ACTIVE_RUNS[run_id]["error"] = str(exc)
    finally:
        if cleanup_dir is not None:
            shutil.rmtree(cleanup_dir, ignore_errors=True)


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    return FileResponse(UI_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/run-audit")
def run_audit(req: AuditRequest) -> dict[str, Any]:
    repo_path, cleanup_dir, is_remote = _resolve_target_repo(req.target_repo)

    run_id = uuid.uuid4().hex[:10]
    with _LOCK:
        _ACTIVE_RUNS[run_id] = {
            "run_id": run_id,
            "state": "running",
            "is_remote": is_remote,
            "logs": [f"Cloned {req.target_repo} into isolated workspace..."] if is_remote else [],
            "result": None,
            "error": None,
        }

    thread = threading.Thread(
        target=_execute_audit,
        args=(run_id, req, repo_path, cleanup_dir),
        daemon=True,
    )
    thread.start()
    return {"run_id": run_id, "state": "running", "is_remote": is_remote}


@app.get("/status")
def get_status(run_id: str | None = None) -> dict[str, Any]:
    if run_id:
        with _LOCK:
            if run_id in _ACTIVE_RUNS:
                return _ACTIVE_RUNS[run_id]
        saved = store.get_run(run_id)
        if saved:
            return {"run_id": run_id, "state": "completed", "logs": [], "result": saved, "error": None}
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")

    return {"recent_runs": store.list_runs(limit=10)}


@app.post("/apply-patch")
def apply_patch(req: ApplyPatchRequest) -> dict[str, Any]:
    """Run verified healing and promote patches to a local target_repo only if all tests pass."""
    if req.target_repo.strip().startswith("https://"):
        raise HTTPException(
            status_code=400,
            detail="Remote GitHub URLs run in sandbox-only mode. Download or clone locally to promote files.",
        )

    repo = Path(req.target_repo).resolve()
    if not repo.is_dir():
        raise HTTPException(status_code=400, detail=f"Repository not found: {req.target_repo}")

    orchestrator = PatchOrchestrator(
        repo,
        max_retries=req.max_retries,
        model=_normalize_model(req.model),
        auto_promote=True,
        dry_run=False,
    )
    report = orchestrator.run()
    saved = store.record_run(report)
    if not report.promoted or report.status != "healed" or not report.final_passed:
        raise HTTPException(
            status_code=409,
            detail=report.error or f"Patch not promoted (status={report.status})",
        )
    return saved
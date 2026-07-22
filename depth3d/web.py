"""Web UI for depth3d with a batch queue. Run: python -m depth3d.web

Upload one or many clips; they're queued and processed one at a time by a single
background worker that reuses the loaded depth model across jobs (fast + memory
safe on a laptop GPU). Watch per-job progress, cancel queued jobs, download each
finished SBS video. State is in-memory (single process).
"""
from __future__ import annotations

import os
import queue
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Form, UploadFile, File
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from .depth import DepthEstimator
from .pipeline import Settings, convert

APP_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = APP_DIR / "_jobs"
WORK_DIR.mkdir(exist_ok=True)
INDEX = APP_DIR / "web" / "index.html"

app = FastAPI(title="depth3d")

# job_id -> dict(status, filename, done, total, output, settings, error, ...)
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
WORK_QUEUE: "queue.Queue[str]" = queue.Queue()
# Cache one loaded model per (model, device) so the batch doesn't reload it.
_ESTIMATORS: dict[tuple, DepthEstimator] = {}


def _get_estimator(model: str, device: str) -> DepthEstimator:
    key = (model, device)
    est = _ESTIMATORS.get(key)
    if est is None:
        est = DepthEstimator(model=model, device=device)
        _ESTIMATORS[key] = est
    return est


def _worker() -> None:
    """Single consumer: process queued jobs sequentially, reusing the model."""
    while True:
        job_id = WORK_QUEUE.get()
        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if not job or job["status"] == "canceled":
            WORK_QUEUE.task_done()
            continue

        s: Settings = job["settings"]
        job["status"] = "running"
        job["started"] = time.time()
        try:
            est = _get_estimator(s.model, s.device)

            def progress(done: int, total: int, _j=job):
                _j["done"] = done
                _j["total"] = total

            convert(job["src"], job["output"], s, progress=progress, estimator=est)
            job["status"] = "done"
            job["finished"] = time.time()
        except Exception:
            job["status"] = "error"
            job["error"] = traceback.format_exc(limit=3)
        finally:
            WORK_QUEUE.task_done()


# Start the worker thread once, at import time.
threading.Thread(target=_worker, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX.read_text()


@app.post("/convert")
async def start_convert(
    files: List[UploadFile] = File(...),
    model: str = Form("small"),
    output_format: str = Form("sbs"),
    half_sbs: bool = Form(False),
    max_disparity: float = Form(24.0),
    convergence: float = Form(0.5),
    inpaint: str = Form("telea"),
    work_size: int = Form(0),
    smooth: float = Form(0.2),
    max_frames: int = Form(0),
    zoom: float = Form(1.0),
    fisheye: float = Form(0.0),
):
    settings = Settings(
        model=model, output_format=output_format, half_sbs=half_sbs,
        max_disparity=max_disparity, convergence=convergence, inpaint=inpaint,
        work_size=work_size or None, smooth=smooth, max_frames=max_frames or None,
        zoom=zoom, fisheye=fisheye,
    )
    created = []
    for file in files:
        job_id = uuid.uuid4().hex[:12]
        job_dir = WORK_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        src = str(job_dir / ("input" + Path(file.filename or "in.mp4").suffix))
        dst = str(job_dir / "output_3d.mp4")
        with open(src, "wb") as f:
            f.write(await file.read())
        with JOBS_LOCK:
            JOBS[job_id] = {
                "status": "queued", "filename": file.filename or "video",
                "done": 0, "total": 0, "src": src, "output": dst,
                "settings": settings, "added": time.time(),
            }
        WORK_QUEUE.put(job_id)
        created.append(job_id)
    return {"job_ids": created}


def _public(job_id: str, job: dict) -> dict:
    return {
        "id": job_id,
        "filename": job.get("filename"),
        "status": job.get("status"),
        "done": job.get("done", 0),
        "total": job.get("total", 0),
        "error": job.get("error"),
    }


@app.get("/jobs")
def jobs():
    with JOBS_LOCK:
        items = sorted(JOBS.items(), key=lambda kv: kv[1].get("added", 0))
        return {"jobs": [_public(jid, j) for jid, j in items]}


@app.post("/cancel/{job_id}")
def cancel(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return JSONResponse({"error": "unknown job"}, status_code=404)
        if job["status"] == "queued":
            job["status"] = "canceled"
            return {"ok": True}
        return JSONResponse({"error": f"cannot cancel ({job['status']})"}, status_code=409)


@app.post("/clear")
def clear():
    """Remove finished/canceled/errored jobs from the list."""
    with JOBS_LOCK:
        for jid in [k for k, v in JOBS.items() if v["status"] in ("done", "canceled", "error")]:
            JOBS.pop(jid, None)
    return {"ok": True}


@app.get("/download/{job_id}")
def download(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or job.get("status") != "done":
        return JSONResponse({"error": "not ready"}, status_code=404)
    name = "3d_" + Path(job.get("filename", "video")).stem + ".mp4"
    return FileResponse(job["output"], filename=name, media_type="video/mp4")


def main():
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()

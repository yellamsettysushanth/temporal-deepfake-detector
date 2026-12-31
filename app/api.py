"""Run with uvicorn app.api:app."""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
from fastapi import FastAPI, HTTPException, UploadFile

from src.inference.predictor import Predictor, Result


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.backend = os.getenv("BACKEND", "pytorch")
    app.state.engine = None
    try:
        app.state.engine = Predictor(
            Path(os.getenv("ARTIFACTS", "artifacts")), app.state.backend
        )
    except (OSError, ValueError, RuntimeError):
        logging.exception("event=model_load_failed")
    yield
    app.state.engine = None


app = FastAPI(title="Temporal Deepfake Detector", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    engine = app.state.engine
    return dict(
        device=str(engine.device) if engine else "unavailable",
        model_status="ready" if engine else "unavailable",
        backend=app.state.backend,
    )


@app.post("/analyze")
def analyze(file: UploadFile) -> Result:
    engine = app.state.engine
    if engine is None:
        raise HTTPException(503, "Model unavailable")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov"}:
        raise HTTPException(415, "Expected MP4, MOV or AVI")
    tmp = NamedTemporaryFile(delete=False, suffix=suffix)
    path = Path(tmp.name)
    try:
        with tmp:
            while chunk := file.file.read(1024 * 1024):
                if tmp.tell() + len(chunk) > 100 * 1024**2:
                    raise HTTPException(413, "100 MiB maximum")
                tmp.write(chunk)
        return engine.analyze(path)
    except (cv2.error, ValueError, OSError) as exc:
        raise HTTPException(422, "Unreadable clip or insufficient valid faces") from exc
    finally:
        path.unlink(missing_ok=True)

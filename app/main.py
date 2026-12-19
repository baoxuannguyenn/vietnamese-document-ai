#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""FastAPI backend for Vietnamese Document AI with MongoDB persistence."""

import asyncio
import gc
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from db.mongo import MongoDocumentStore
from pipeline.document_pipeline import DocumentPipeline

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = PROJECT_ROOT / "uploads"
STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}


class MetadataUpdate(BaseModel):
    loai_van_ban: Optional[str] = None
    so_ky_hieu: Optional[str] = None
    co_quan_ban_hanh: Optional[str] = None
    ngay_ban_hanh: Optional[str] = None
    trich_yeu: Optional[str] = None
    nguoi_ky: Optional[str] = None
    cong_bao: Optional[str] = None


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    store = MongoDocumentStore()
    store.ping()

    ocr_config = os.getenv("OCR_CONFIG_PATH", str(PROJECT_ROOT / "module/OCR/config/ocr.yaml"))
    lora_path = os.getenv("LORA_PATH", str(PROJECT_ROOT / "module/IE/checkpoint"))
    yolo_weight = os.getenv("YOLO_WEIGHT", str(PROJECT_ROOT / "module/OCR/weights/best_yolo_ep100.pt"))
    vietocr_weight = os.getenv("VIETOCR_WEIGHT", str(PROJECT_ROOT / "module/OCR/weights/vgg_transformer_best.pth"))
    load_in_4bit = _env_bool("LOAD_IN_4BIT", True)

    pipeline = DocumentPipeline(
        ocr_config_path=ocr_config,
        lora_path=lora_path,
        yolo_weight=yolo_weight,
        vietocr_weight=vietocr_weight,
        load_in_4bit=load_in_4bit,
    )

    app.state.store = store
    app.state.pipeline = pipeline
    app.state.gpu_lock = asyncio.Lock()
    app.state.jobs = {}
    try:
        yield
    finally:
        store.close()


app = FastAPI(
    title="Vietnamese Document AI API",
    description="End-to-end OCR + Information Extraction with MongoDB storage",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return {"message": "Vietnamese Document AI API is running. Visit /docs for Swagger UI."}
    return FileResponse(str(index_file))


@app.get("/health")
def health_check() -> Dict[str, Any]:
    try:
        app.state.store.ping()
        db_ok = True
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"MongoDB connection failed: {exc}")
    return {"status": "ok", "mongodb": db_ok, "pipeline_ready": hasattr(app.state, "pipeline")}


@app.post("/api/extract")
async def extract_document(
    file: UploadFile = File(...),
    save_raw_boxes: bool = Form(False),
) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    safe_name = f"{uuid.uuid4().hex[:10]}_{Path(file.filename).name}"
    dest_path = UPLOAD_DIR / safe_name

    with open(dest_path, "wb") as out:
        shutil.copyfileobj(file.file, out)

    async with app.state.gpu_lock:
        try:
            result = await run_in_threadpool(
                app.state.pipeline.process,
                dest_path,
                None,
                None,
                True,
            )
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    metadata = result.get("metadata", {})
    ocr_result = result.get("ocr_result")

    doc_id = app.state.store.save_document(
        filename=file.filename,
        metadata=metadata,
        ocr_result=ocr_result,
        save_raw_boxes=save_raw_boxes,
        file_path=str(dest_path.relative_to(PROJECT_ROOT)),
    )

    saved_doc = app.state.store.get_document(doc_id)
    return {"id": doc_id, "document": saved_doc}


async def _run_extract_job(
    job_id: str,
    filename: str,
    dest_path: Path,
    save_raw_boxes: bool,
) -> None:
    jobs = app.state.jobs

    def _on_progress(event: Dict[str, Any]) -> None:
        job = jobs.get(job_id)
        if job is not None:
            job.update({
                "stage": event.get("stage", "processing"),
                "progress": event.get("progress", 0),
                "message": event.get("message", ""),
                "current_page": event.get("current_page", 0),
                "total_pages": event.get("total_pages", 0),
                "elapsed_seconds": event.get("elapsed_seconds", 0.0),
            })

    jobs[job_id]["status"] = "queued"
    jobs[job_id]["message"] = "Đang chờ hàng đợi GPU..."

    async with app.state.gpu_lock:
        jobs[job_id]["status"] = "processing"
        try:
            result = await run_in_threadpool(
                app.state.pipeline.process,
                dest_path,
                None,
                None,
                True,
                _on_progress,
            )
            metadata = result.get("metadata", {})
            ocr_result = result.get("ocr_result")
            elapsed = result.get("elapsed_seconds", 0.0)

            doc_id = app.state.store.save_document(
                filename=filename,
                metadata=metadata,
                ocr_result=ocr_result,
                save_raw_boxes=save_raw_boxes,
                file_path=str(dest_path.relative_to(PROJECT_ROOT)),
            )
            saved_doc = app.state.store.get_document(doc_id)

            jobs[job_id].update({
                "status": "completed",
                "stage": "done",
                "progress": 100,
                "elapsed_seconds": elapsed,
                "message": f"Hoàn thành trong {elapsed}s",
                "doc_id": doc_id,
                "document": saved_doc,
            })
        except Exception as exc:
            jobs[job_id].update({
                "status": "failed",
                "stage": "error",
                "message": str(exc),
            })
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


@app.post("/api/extract/async")
async def extract_document_async(
    file: UploadFile = File(...),
    save_raw_boxes: bool = Form(False),
) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    safe_name = f"{uuid.uuid4().hex[:10]}_{Path(file.filename).name}"
    dest_path = UPLOAD_DIR / safe_name

    with open(dest_path, "wb") as out:
        shutil.copyfileobj(file.file, out)

    job_id = uuid.uuid4().hex
    app.state.jobs[job_id] = {
        "job_id": job_id,
        "filename": file.filename,
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "current_page": 0,
        "total_pages": 0,
        "elapsed_seconds": 0.0,
        "message": "Đã tải lên, chuẩn bị xử lý...",
        "doc_id": None,
        "document": None,
    }
    asyncio.create_task(_run_extract_job(job_id, file.filename, dest_path, save_raw_boxes))
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    job = app.state.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/api/documents")
def list_documents(
    loai_van_ban: Optional[str] = Query(None),
    so_ky_hieu: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    skip: int = Query(0, ge=0),
) -> Dict[str, Any]:
    items = app.state.store.list_documents(
        limit=limit,
        skip=skip,
        loai_van_ban=loai_van_ban,
        so_ky_hieu=so_ky_hieu,
    )
    return {"count": len(items), "items": items}


@app.get("/api/documents/{doc_id}")
def get_document(
    doc_id: str,
    include_ocr_pages: bool = Query(False),
) -> Dict[str, Any]:
    doc = app.state.store.get_document(doc_id, include_ocr_pages=include_ocr_pages)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@app.patch("/api/documents/{doc_id}")
def update_document_metadata(doc_id: str, payload: MetadataUpdate) -> Dict[str, Any]:
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    if not updates:
        raise HTTPException(status_code=400, detail="No metadata fields provided to update.")
    updated = app.state.store.update_metadata(doc_id, updates)
    if not updated:
        raise HTTPException(status_code=404, detail="Document not found.")
    return updated


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> Dict[str, Any]:
    deleted = app.state.store.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "id": doc_id}

# """
# REST API for PDF Ingestion Pipeline

# Provides endpoints for:
# - Job submission (upload PDFs)
# - Job status checking
# - Results retrieval
# - Health checks
# """

from asyncio.log import logger
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, List
import uvicorn
import shutil
from pathlib import Path
import json
from datetime import datetime
import asyncio

from pdf_ingest_main import PDFIngestionPipeline, JobManifest

import pytesseract
from dataclasses import dataclass, asdict
from typing import Optional
from enum import Enum

# Initialize FastAPI app
app = FastAPI(
    title="Map Comparison PDF Ingestion API",
    description="API for automated PDF ingestion and coordinate extraction",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize pipeline
pipeline = PDFIngestionPipeline(output_base_dir="./jobs", target_dpi=150)

# In-memory job tracking
job_status_store: Dict[str, Dict] = {}

class PageType(Enum):
    """Classification of page content type"""
    VECTOR = "vector"
    RASTER = "raster"
    MIXED = "mixed"
    UNKNOWN = "unknown"

@dataclass
class TextBlock:
    """Represents a text block with coordinates"""
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float = 1.0
    font_size: Optional[float] = None
    font_name: Optional[str] = None

def extract_text_with_coordinates(page):
    """
    Extract text with coordinates from a PDF page
    
    Returns:
        Tuple of (PageType, List of TextBlocks, has_vector_text)
    """
    text_blocks = []
    has_vector = False
    
    try:
        # Extract text blocks with detailed information
        blocks = page.get_text("dict")["blocks"]
        
        for block in blocks:
            if block.get("type") == 0:  # Text block
                has_vector = True
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if text:
                            bbox = span.get("bbox", [0, 0, 0, 0])
                            text_blocks.append(TextBlock(
                                text=text,
                                x0=bbox[0],
                                y0=bbox[1],
                                x1=bbox[2],
                                y1=bbox[3],
                                confidence=1.0,
                                font_size=span.get("size"),
                                font_name=span.get("font")
                            ))
        
        # Determine page type
        if has_vector:
            # Check if there's significant image content
            image_list = page.get_images()
            if len(image_list) > 0:
                page_type = PageType.MIXED
            else:
                page_type = PageType.VECTOR
        else:
            # No vector text, likely raster
            page_type = PageType.RASTER
            
    except Exception as e:
        logger.warning(f"Error extracting text: {str(e)}")
        page_type = PageType.UNKNOWN
    
    return page_type, text_blocks, has_vector

def apply_ocr_to_image(image_path: Path, page_width: float, page_height: float):
    """
    Apply OCR to extract text from raster content
    
    Returns:
        List of TextBlocks with OCR results
    """
    import cv2
    import numpy as np
    
    ocr_blocks = []
    
    try:
        # Load image
        img = cv2.imread(str(image_path))
        
        # Run Tesseract OCR with detailed output
        ocr_data = pytesseract.image_to_data(
            img, 
            output_type=pytesseract.Output.DICT,
            config='--psm 6'  # Assume uniform text block
        )
        
        # Calculate scale factor (image DPI to PDF points)
        scale_x = page_width / img.shape[1]
        scale_y = page_height / img.shape[0]
        
        # Extract text blocks with coordinates
        for i in range(len(ocr_data['text'])):
            text = ocr_data['text'][i].strip()
            conf = int(ocr_data['conf'][i])
            
            if text and conf > 0:  # Valid text with confidence
                # Convert image coordinates to PDF coordinates
                x = ocr_data['left'][i] * scale_x
                y = ocr_data['top'][i] * scale_y
                w = ocr_data['width'][i] * scale_x
                h = ocr_data['height'][i] * scale_y
                
                ocr_blocks.append(TextBlock(
                    text=text,
                    x0=x,
                    y0=y,
                    x1=x + w,
                    y1=y + h,
                    confidence=conf / 100.0  # Normalize to 0-1
                ))
        
        logger.info(f"    OCR extracted {len(ocr_blocks)} text blocks")
        
    except Exception as e:
        logger.warning(f"OCR processing failed: {str(e)}")
    
    return ocr_blocks

class JobSubmissionResponse(BaseModel):
    """Response model for job submission"""
    job_id: str
    job_name: str
    status: str
    message: str
    estimated_time_seconds: Optional[float] = None


class JobStatusResponse(BaseModel):
    """Response model for job status"""
    job_id: str
    job_name: str
    status: str
    progress_percentage: Optional[float] = None
    created_at: str
    updated_at: str
    manifest: Optional[Dict] = None
    errors: List[str] = []


@app.get("/")
async def root():
    """Root endpoint - API information"""
    return {
        "service": "Map Comparison PDF Ingestion API",
        "version": "1.0.0",
        "status": "operational",
        "endpoints": {
            "submit_job": "/api/v1/jobs/submit",
            "job_status": "/api/v1/jobs/{job_id}/status",
            "job_results": "/api/v1/jobs/{job_id}/results",
            "download_manifest": "/api/v1/jobs/{job_id}/manifest",
            "list_jobs": "/api/v1/jobs",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "pdf-ingestion-pipeline"
    }


@app.post("/api/v1/jobs/submit", response_model=JobSubmissionResponse)
async def submit_job(
    background_tasks: BackgroundTasks,
    before_pdf: UploadFile = File(..., description="Before PDF file"),
    after_pdf: UploadFile = File(..., description="After PDF file"),
    job_name: Optional[str] = None
):
    """
    Submit a new job for processing
    
    Args:
        before_pdf: Before PDF file
        after_pdf: After PDF file
        job_name: Optional custom job name
        
    Returns:
        Job submission response with job_id
    """
    try:
        # Validate file types
        if not before_pdf.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Before file must be a PDF")
        if not after_pdf.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="After file must be a PDF")
        
        # Generate job name if not provided
        if job_name is None:
            job_name = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Create temporary directory for uploaded files
        temp_dir = Path("./temp_uploads") / job_name
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Save uploaded files
        before_path = temp_dir / "before.pdf"
        after_path = temp_dir / "after.pdf"
        
        with open(before_path, "wb") as f:
            shutil.copyfileobj(before_pdf.file, f)
        
        with open(after_path, "wb") as f:
            shutil.copyfileobj(after_pdf.file, f)
        
        # Generate preliminary job ID
        temp_job_id = f"temp_{datetime.now().timestamp()}"
        
        # Initialize job status
        job_status_store[temp_job_id] = {
            "job_name": job_name,
            "status": "queued",
            "progress": 0,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "before_pdf": before_pdf.filename,
            "after_pdf": after_pdf.filename,
            "errors": []
        }
        
        # Add processing task to background
        background_tasks.add_task(
            process_job_background,
            temp_job_id,
            str(before_path),
            str(after_path),
            job_name
        )
        
        return JobSubmissionResponse(
            job_id=temp_job_id,
            job_name=job_name,
            status="queued",
            message="Job submitted successfully and queued for processing",
            estimated_time_seconds=30.0  # Rough estimate
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error submitting job: {str(e)}")


async def process_job_background(temp_job_id: str, before_path: str, after_path: str, job_name: str):
    """
    Background task to process the job
    """
    try:
        # Update status to processing
        job_status_store[temp_job_id]["status"] = "processing"
        job_status_store[temp_job_id]["progress"] = 10
        job_status_store[temp_job_id]["updated_at"] = datetime.now().isoformat()
        
        # Process the job
        job_id, manifest = pipeline.process_job(
            before_pdf_path=before_path,
            after_pdf_path=after_path,
            job_name=job_name
        )
        
        # Update job status store with actual job_id
        job_data = job_status_store.pop(temp_job_id)
        job_status_store[job_id] = {
            **job_data,
            "status": "completed",
            "progress": 100,
            "updated_at": datetime.now().isoformat(),
            "manifest": manifest
        }
        
        # Clean up temp files
        temp_dir = Path(before_path).parent
        shutil.rmtree(temp_dir, ignore_errors=True)
        
    except Exception as e:
        # Update status to failed
        job_status_store[temp_job_id]["status"] = "failed"
        job_status_store[temp_job_id]["errors"].append(str(e))
        job_status_store[temp_job_id]["updated_at"] = datetime.now().isoformat()


@app.get("/api/v1/jobs/{job_id}/status", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """
    Get the status of a specific job
    
    Args:
        job_id: Job identifier
        
    Returns:
        Job status information
    """
    if job_id not in job_status_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    job_data = job_status_store[job_id]
    
    return JobStatusResponse(
        job_id=job_id,
        job_name=job_data["job_name"],
        status=job_data["status"],
        progress_percentage=job_data["progress"],
        created_at=job_data["created_at"],
        updated_at=job_data["updated_at"],
        manifest=job_data.get("manifest"),
        errors=job_data.get("errors", [])
    )


@app.get("/api/v1/jobs")
async def list_jobs(status: Optional[str] = None, limit: int = 50):
    """
    List all jobs, optionally filtered by status
    
    Args:
        status: Filter by status (queued, processing, completed, failed)
        limit: Maximum number of jobs to return
        
    Returns:
        List of jobs
    """
    jobs = []
    
    for job_id, job_data in list(job_status_store.items())[:limit]:
        if status is None or job_data["status"] == status:
            jobs.append({
                "job_id": job_id,
                "job_name": job_data["job_name"],
                "status": job_data["status"],
                "created_at": job_data["created_at"],
                "updated_at": job_data["updated_at"]
            })
    
    return {
        "total": len(jobs),
        "jobs": jobs
    }


@app.get("/api/v1/jobs/{job_id}/manifest")
async def download_manifest(job_id: str):
    """
    Download the manifest.json for a completed job
    
    Args:
        job_id: Job identifier
        
    Returns:
        manifest.json file
    """
    if job_id not in job_status_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    job_data = job_status_store[job_id]
    
    if job_data["status"] != "completed":
        raise HTTPException(
            status_code=400, 
            detail=f"Job is not completed. Current status: {job_data['status']}"
        )
    
    # Find manifest file
    manifest = job_data.get("manifest")
    if not manifest:
        raise HTTPException(status_code=404, detail="Manifest not found")
    
    # Locate manifest file on disk
    job_name = job_data["job_name"]
    manifest_path = Path("./jobs") / f"{job_id}_{job_name}" / "manifest.json"
    
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Manifest file not found on disk")
    
    return FileResponse(
        path=manifest_path,
        filename=f"manifest_{job_id}.json",
        media_type="application/json"
    )


@app.get("/api/v1/jobs/{job_id}/results")
async def get_job_results(job_id: str):
    """
    Get complete results for a job
    
    Args:
        job_id: Job identifier
        
    Returns:
        Complete job results including file paths
    """
    if job_id not in job_status_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    job_data = job_status_store[job_id]
    
    if job_data["status"] != "completed":
        raise HTTPException(
            status_code=400, 
            detail=f"Job is not completed. Current status: {job_data['status']}"
        )
    
    # Build file paths
    job_name = job_data["job_name"]
    job_dir = Path("./jobs") / f"{job_id}_{job_name}"
    
    before_pages = list((job_dir / "before" / "pages").glob("*.png"))
    after_pages = list((job_dir / "after" / "pages").glob("*.png"))
    
    return {
        "job_id": job_id,
        "job_name": job_name,
        "status": job_data["status"],
        "manifest": job_data.get("manifest"),
        "output_directory": str(job_dir),
        "files": {
            "before_pages": [str(p) for p in sorted(before_pages)],
            "after_pages": [str(p) for p in sorted(after_pages)],
            "manifest": str(job_dir / "manifest.json"),
            "audit_log": str(job_dir / "audit_log.json")
        }
    }


@app.delete("/api/v1/jobs/{job_id}")
async def delete_job(job_id: str):
    """
    Delete a job and its associated files
    
    Args:
        job_id: Job identifier
        
    Returns:
        Deletion confirmation
    """
    if job_id not in job_status_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    job_data = job_status_store[job_id]
    job_name = job_data["job_name"]
    job_dir = Path("./jobs") / f"{job_id}_{job_name}"
    
    # Delete files
    if job_dir.exists():
        shutil.rmtree(job_dir)
    
    # Remove from store
    del job_status_store[job_id]
    
    return {
        "message": f"Job {job_id} deleted successfully",
        "job_id": job_id
    }

import zipfile
import io
from typing import List
from fastapi.responses import StreamingResponse

@app.post("/api/v1/preview/batch-from-directories")
async def batch_preview_from_directories(
    background_tasks: BackgroundTasks,
    before_dir: str,
    after_dir: str
):
    """
    Generate preview images from the first page of all PDFs in before/after directories
    
    Args:
        before_dir: Path to directory containing before PDFs
        after_dir: Path to directory containing after PDFs
        
    Returns:
        Job ID for tracking the preview generation
    """
    try:
        # Validate directories
        before_path = Path(before_dir)
        after_path = Path(after_dir)
        
        if not before_path.exists() or not before_path.is_dir():
            raise HTTPException(status_code=400, detail=f"Before directory not found: {before_dir}")
        
        if not after_path.exists() or not after_path.is_dir():
            raise HTTPException(status_code=400, detail=f"After directory not found: {after_dir}")
        
        # Find all PDFs
        before_pdfs = sorted(list(before_path.glob("*.pdf")))
        after_pdfs = sorted(list(after_path.glob("*.pdf")))
        
        if not before_pdfs:
            raise HTTPException(status_code=400, detail=f"No PDF files found in before directory: {before_dir}")
        
        if not after_pdfs:
            raise HTTPException(status_code=400, detail=f"No PDF files found in after directory: {after_dir}")
        
        total_files = len(before_pdfs) + len(after_pdfs)
        
        # Generate job ID
        preview_job_id = f"preview_{datetime.now().timestamp()}"
        
        # Initialize job status
        job_status_store[preview_job_id] = {
            "job_name": f"batch_preview_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "status": "queued",
            "progress": 0,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "total_files": total_files,
            "before_count": len(before_pdfs),
            "after_count": len(after_pdfs),
            "processed_files": 0,
            "errors": [],
            "type": "preview"
        }
        
        # Add background task
        background_tasks.add_task(
            process_batch_preview_from_dirs,
            preview_job_id,
            before_pdfs,
            after_pdfs
        )
        
        return {
            "job_id": preview_job_id,
            "status": "queued",
            "message": f"Batch preview job submitted",
            "before_pdfs": len(before_pdfs),
            "after_pdfs": len(after_pdfs),
            "total_files": total_files,
            "estimated_time_seconds": total_files * 2
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error submitting batch preview: {str(e)}")


async def process_batch_preview_from_dirs(
    preview_job_id: str, 
    before_pdfs: List[Path], 
    after_pdfs: List[Path]
):
    """
    Enhanced background task to generate previews AND extract text from first pages
    """
    import fitz
    
    try:
        # Update status
        job_status_store[preview_job_id]["status"] = "processing"
        job_status_store[preview_job_id]["updated_at"] = datetime.now().isoformat()
        
        # Create output directory
        output_dir = Path("./preview_results") / preview_job_id
        before_output = output_dir / "before"
        after_output = output_dir / "after"
        
        before_output.mkdir(parents=True, exist_ok=True)
        after_output.mkdir(parents=True, exist_ok=True)
        
        results = {
            "before": [],
            "after": []
        }
        
        processed = 0
        total = len(before_pdfs) + len(after_pdfs)
        
        # Process Before PDFs
        for pdf_path in before_pdfs:
            try:
                # Open PDF
                doc = fitz.open(pdf_path)
                
                if len(doc) == 0:
                    job_status_store[preview_job_id]["errors"].append(
                        f"Before - {pdf_path.name}: PDF has no pages"
                    )
                    doc.close()
                    continue
                
                # Get first page
                page = doc[0]
                page_rect = page.rect
                page_width, page_height = page_rect.width, page_rect.height
                
                # Render at 150 DPI for preview
                zoom = 150 / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False, colorspace=fitz.csRGB)
                
                # Output filename
                output_filename = f"{pdf_path.stem}_page_1.png"
                output_path = before_output / output_filename
                
                # Save image
                pix.save(str(output_path))
                
                # Extract text with coordinates
                logger.info(f"  Extracting text from: {pdf_path.name}")
                page_type, text_blocks, has_vector = extract_text_with_coordinates(page)
                
                # Apply OCR if needed
                ocr_applied = False
                if not has_vector or page_type in [PageType.RASTER, PageType.MIXED]:
                    logger.info(f"    Applying OCR to {pdf_path.name}")
                    ocr_blocks = apply_ocr_to_image(output_path, page_width, page_height)
                    if ocr_blocks:
                        text_blocks.extend(ocr_blocks)
                        ocr_applied = True
                
                # Save text blocks to JSON
                text_json_filename = f"{pdf_path.stem}_page_1.text.json"
                text_json_path = before_output / text_json_filename
                
                text_data = {
                    "pdf_name": pdf_path.name,
                    "page_number": 1,
                    "page_type": page_type.value,
                    "has_vector_text": has_vector,
                    "ocr_applied": ocr_applied,
                    "page_dimensions": {
                        "width": page_width,
                        "height": page_height
                    },
                    "text_block_count": len(text_blocks),
                    "text_blocks": [asdict(tb) for tb in text_blocks]
                }
                
                with open(text_json_path, 'w') as f:
                    json.dump(text_data, f, indent=2)
                
                results["before"].append({
                    "original_pdf": pdf_path.name,
                    "preview_image": output_filename,
                    "text_json": text_json_filename,
                    "image_path": str(output_path),
                    "text_json_path": str(text_json_path),
                    "dimensions": f"{pix.width}x{pix.height}",
                    "page_type": page_type.value,
                    "has_vector_text": has_vector,
                    "ocr_applied": ocr_applied,
                    "text_block_count": len(text_blocks),
                    "file_size_kb": round(output_path.stat().st_size / 1024, 2)
                })
                
                doc.close()
                
                # Update progress
                processed += 1
                progress = (processed / total) * 100
                job_status_store[preview_job_id]["progress"] = round(progress, 2)
                job_status_store[preview_job_id]["processed_files"] = processed
                job_status_store[preview_job_id]["updated_at"] = datetime.now().isoformat()
                
            except Exception as e:
                job_status_store[preview_job_id]["errors"].append(
                    f"Before - {pdf_path.name}: {str(e)}"
                )
                logger.error(f"Error processing {pdf_path.name}: {str(e)}")
        
        # Process After PDFs
        for pdf_path in after_pdfs:
            try:
                # Open PDF
                doc = fitz.open(pdf_path)
                
                if len(doc) == 0:
                    job_status_store[preview_job_id]["errors"].append(
                        f"After - {pdf_path.name}: PDF has no pages"
                    )
                    doc.close()
                    continue
                
                # Get first page
                page = doc[0]
                page_rect = page.rect
                page_width, page_height = page_rect.width, page_rect.height
                
                # Render at 150 DPI for preview
                zoom = 150 / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False, colorspace=fitz.csRGB)
                
                # Output filename
                output_filename = f"{pdf_path.stem}_page_1.png"
                output_path = after_output / output_filename
                
                # Save image
                pix.save(str(output_path))
                
                # Extract text with coordinates
                logger.info(f"  Extracting text from: {pdf_path.name}")
                page_type, text_blocks, has_vector = extract_text_with_coordinates(page)
                
                # Apply OCR if needed
                ocr_applied = False
                if not has_vector or page_type in [PageType.RASTER, PageType.MIXED]:
                    logger.info(f"    Applying OCR to {pdf_path.name}")
                    ocr_blocks = apply_ocr_to_image(output_path, page_width, page_height)
                    if ocr_blocks:
                        text_blocks.extend(ocr_blocks)
                        ocr_applied = True
                
                # Save text blocks to JSON
                text_json_filename = f"{pdf_path.stem}_page_1.text.json"
                text_json_path = after_output / text_json_filename
                
                text_data = {
                    "pdf_name": pdf_path.name,
                    "page_number": 1,
                    "page_type": page_type.value,
                    "has_vector_text": has_vector,
                    "ocr_applied": ocr_applied,
                    "page_dimensions": {
                        "width": page_width,
                        "height": page_height
                    },
                    "text_block_count": len(text_blocks),
                    "text_blocks": [asdict(tb) for tb in text_blocks]
                }
                
                with open(text_json_path, 'w') as f:
                    json.dump(text_data, f, indent=2)
                
                results["after"].append({
                    "original_pdf": pdf_path.name,
                    "preview_image": output_filename,
                    "text_json": text_json_filename,
                    "image_path": str(output_path),
                    "text_json_path": str(text_json_path),
                    "dimensions": f"{pix.width}x{pix.height}",
                    "page_type": page_type.value,
                    "has_vector_text": has_vector,
                    "ocr_applied": ocr_applied,
                    "text_block_count": len(text_blocks),
                    "file_size_kb": round(output_path.stat().st_size / 1024, 2)
                })
                
                doc.close()
                
                # Update progress
                processed += 1
                progress = (processed / total) * 100
                job_status_store[preview_job_id]["progress"] = round(progress, 2)
                job_status_store[preview_job_id]["processed_files"] = processed
                job_status_store[preview_job_id]["updated_at"] = datetime.now().isoformat()
                
            except Exception as e:
                job_status_store[preview_job_id]["errors"].append(
                    f"After - {pdf_path.name}: {str(e)}"
                )
                logger.error(f"Error processing {pdf_path.name}: {str(e)}")
        
        # Calculate statistics
        total_text_blocks = sum(item["text_block_count"] for item in results["before"] + results["after"])
        vector_pages = len([item for item in results["before"] + results["after"] if item["has_vector_text"]])
        ocr_pages = len([item for item in results["before"] + results["after"] if item["ocr_applied"]])
        
        # Save results manifest
        results_manifest = {
            "job_id": preview_job_id,
            "created_at": job_status_store[preview_job_id]["created_at"],
            "completed_at": datetime.now().isoformat(),
            "total_files": total,
            "processed_files": processed,
            "before_count": len(results["before"]),
            "after_count": len(results["after"]),
            "statistics": {
                "total_text_blocks_extracted": total_text_blocks,
                "pages_with_vector_text": vector_pages,
                "pages_with_ocr": ocr_pages,
                "average_text_blocks_per_page": round(total_text_blocks / max(1, processed), 2)
            },
            "results": results,
            "output_directories": {
                "before": str(before_output),
                "after": str(after_output)
            },
            "errors": job_status_store[preview_job_id]["errors"]
        }
        
        manifest_path = output_dir / "preview_manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump(results_manifest, f, indent=2)
        
        # Update job status
        job_status_store[preview_job_id]["status"] = "completed"
        job_status_store[preview_job_id]["progress"] = 100
        job_status_store[preview_job_id]["results"] = results
        job_status_store[preview_job_id]["statistics"] = results_manifest["statistics"]
        job_status_store[preview_job_id]["manifest_path"] = str(manifest_path)
        job_status_store[preview_job_id]["output_directory"] = str(output_dir)
        job_status_store[preview_job_id]["updated_at"] = datetime.now().isoformat()
        
        logger.info(f"\nBatch preview completed: {preview_job_id}")
        logger.info(f"  Processed: {processed}/{total} PDFs")
        logger.info(f"  Text blocks extracted: {total_text_blocks}")
        logger.info(f"  Pages with vector text: {vector_pages}")
        logger.info(f"  Pages with OCR: {ocr_pages}")
        
    except Exception as e:
        job_status_store[preview_job_id]["status"] = "failed"
        job_status_store[preview_job_id]["errors"].append(f"Processing failed: {str(e)}")
        job_status_store[preview_job_id]["updated_at"] = datetime.now().isoformat()
        logger.error(f"Batch preview failed: {str(e)}", exc_info=True)

@app.get("/api/v1/preview/{job_id}/results")
async def get_preview_results(job_id: str):
    """
    Get results from batch preview job
    
    Args:
        job_id: Preview job identifier
        
    Returns:
        Preview results with image paths
    """
    if job_id not in job_status_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    job_data = job_status_store[job_id]
    
    if job_data.get("type") != "preview":
        raise HTTPException(status_code=400, detail="This is not a preview job")
    
    if job_data["status"] != "completed":
        return {
            "job_id": job_id,
            "status": job_data["status"],
            "progress": job_data["progress"],
            "processed_files": job_data["processed_files"],
            "total_files": job_data["total_files"],
            "message": "Job still processing..."
        }
    
    return {
        "job_id": job_id,
        "status": job_data["status"],
        "completed_at": job_data["updated_at"],
        "total_files": job_data["total_files"],
        "processed_files": job_data["processed_files"],
        "before_count": len(job_data["results"]["before"]),
        "after_count": len(job_data["results"]["after"]),
        "results": job_data["results"],
        "manifest_path": job_data.get("manifest_path"),
        "output_directory": job_data.get("output_directory"),
        "errors": job_data.get("errors", [])
    }


@app.get("/api/v1/preview/{job_id}/download")
async def download_preview_images(job_id: str):
    """
    Download all preview images as a ZIP file
    
    Args:
        job_id: Preview job identifier
        
    Returns:
        ZIP file containing all preview images organized by before/after
    """
    if job_id not in job_status_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    job_data = job_status_store[job_id]
    
    if job_data["status"] != "completed":
        raise HTTPException(status_code=400, detail="Job not completed")
    
    output_dir = Path(job_data["output_directory"])
    
    if not output_dir.exists():
        raise HTTPException(status_code=404, detail="Output directory not found")
    
    # Create ZIP in memory
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add before images
        before_dir = output_dir / "before"
        if before_dir.exists():
            for png_file in before_dir.glob("*.png"):
                zip_file.write(png_file, arcname=f"before/{png_file.name}")
        
        # Add after images
        after_dir = output_dir / "after"
        if after_dir.exists():
            for png_file in after_dir.glob("*.png"):
                zip_file.write(png_file, arcname=f"after/{png_file.name}")
        
        # Add manifest
        manifest_path = output_dir / "preview_manifest.json"
        if manifest_path.exists():
            zip_file.write(manifest_path, arcname="preview_manifest.json")
    
    zip_buffer.seek(0)
    
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename=preview_{job_id}.zip"
        }
    )


@app.get("/api/v1/preview/{job_id}/image/{pdf_type}/{filename}")
async def get_preview_image(job_id: str, pdf_type: str, filename: str):
    """
    Get a specific preview image
    
    Args:
        job_id: Preview job identifier
        pdf_type: "before" or "after"
        filename: Image filename (e.g., document_01_page_1.png)
        
    Returns:
        PNG image file
    """
    if job_id not in job_status_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    job_data = job_status_store[job_id]
    
    if job_data["status"] != "completed":
        raise HTTPException(status_code=400, detail="Job not completed")
    
    if pdf_type not in ["before", "after"]:
        raise HTTPException(status_code=400, detail="pdf_type must be 'before' or 'after'")
    
    output_dir = Path(job_data["output_directory"])
    image_path = output_dir / pdf_type / filename
    
    if not image_path.exists():
        raise HTTPException(status_code=404, detail=f"Image {filename} not found in {pdf_type}")
    
    return FileResponse(
        path=image_path,
        media_type="image/png",
        filename=filename
    )

# # Run server
if __name__ == "__main__":
    uvicorn.run(
        "pdf_ingest_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )



# # curl -X POST "http://localhost:8000/api/v1/preview/batch-from-directories?before_dir=before&after_dir=after"
# # python3 pdf_ingest_api.py
# # # curl -X POST "http://localhost:8000/api/v1/jobs/submit" \
# #   -F "before_pdf=@before/4124458_HS-SO CAL NORTH-HRBHCAAG-MB034A_BEFORE_COAX.pdf" \                                  
# #   -F "after_pdf=@after/4124458_HS-SO CAL NORTH-HRBHCAAG-MB034A_AFTER_COAX.pdf" \
                      
# #   -F "job_name=my_job"


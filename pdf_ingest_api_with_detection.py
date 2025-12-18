"""
Enhanced REST API with Symbol Detection and Comparison
Integrates Roboflow detection with existing PDF pipeline
"""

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

# Import your existing modules
from symbol_detection_service import RoboflowSymbolDetector, process_pdf_page_with_detection
from before_after_comparison import BeforeAfterComparator, compare_before_after_maps

# Initialize FastAPI app
app = FastAPI(
    title="Map Comparison PDF Ingestion API with Detection",
    description="API for PDF ingestion, symbol detection, and before-after comparison",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
ROBOFLOW_API_KEY = "IkWxvblb45hY3NrtrvpS"  # Your API key
ROBOFLOW_MODEL_ID = "network-map-symbols/2"
CONFIDENCE_THRESHOLD = 0.25

# In-memory job tracking
job_status_store: Dict[str, Dict] = {}

@app.get("/")
async def root():
    """Root endpoint - API information"""
    return {
        "service": "Map Comparison PDF Ingestion API with Detection",
        "version": "2.0.0",
        "status": "operational",
        "endpoints": {
            "preview_batch": "/api/v1/preview/batch-from-directories",
            "detect_symbols": "/api/v1/detect/{job_id}/symbols",
            "compare_maps": "/api/v1/compare/{job_id}",
            "get_results": "/api/v1/jobs/{job_id}/results",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "pdf-ingestion-detection-api",
        "roboflow_configured": bool(ROBOFLOW_API_KEY)
    }

@app.post("/api/v1/preview/batch-from-directories")
async def batch_preview_from_directories(
    background_tasks: BackgroundTasks,
    before_dir: str,
    after_dir: str,
    auto_detect: bool = True
):
    """
    Generate preview images from PDFs and optionally run detection
    
    Args:
        before_dir: Path to directory containing before PDFs
        after_dir: Path to directory containing after PDFs
        auto_detect: Automatically run symbol detection after preview generation
        
    Returns:
        Job ID for tracking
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
            raise HTTPException(status_code=400, detail=f"No PDF files found in before directory")
        
        if not after_pdfs:
            raise HTTPException(status_code=400, detail=f"No PDF files found in after directory")
        
        # Generate job ID
        job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Initialize job status
        job_status_store[job_id] = {
            "job_name": job_id,
            "status": "queued",
            "stage": "preview_generation",
            "progress": 0,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "before_pdfs": [str(p) for p in before_pdfs],
            "after_pdfs": [str(p) for p in after_pdfs],
            "total_files": len(before_pdfs) + len(after_pdfs),
            "auto_detect": auto_detect,
            "errors": []
        }
        
        # Add background task
        background_tasks.add_task(
            process_complete_pipeline,
            job_id,
            before_pdfs,
            after_pdfs,
            auto_detect
        )
        
        return {
            "job_id": job_id,
            "status": "queued",
            "message": "Job submitted successfully",
            "before_pdfs": len(before_pdfs),
            "after_pdfs": len(after_pdfs),
            "auto_detect": auto_detect,
            "estimated_time_seconds": (len(before_pdfs) + len(after_pdfs)) * 3
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error submitting job: {str(e)}")

async def process_complete_pipeline(
    job_id: str,
    before_pdfs: List[Path],
    after_pdfs: List[Path],
    auto_detect: bool
):
    """
    Complete processing pipeline: Preview → Detection → Comparison
    """
    import fitz
    
    try:
        # Stage 1: Preview Generation
        job_status_store[job_id]["status"] = "processing"
        job_status_store[job_id]["stage"] = "preview_generation"
        job_status_store[job_id]["updated_at"] = datetime.now().isoformat()
        
        # Create output directories
        output_dir = Path("./jobs") / job_id
        before_output = output_dir / "before"
        after_output = output_dir / "after"
        
        before_output.mkdir(parents=True, exist_ok=True)
        after_output.mkdir(parents=True, exist_ok=True)
        
        preview_results = {
            "before": [],
            "after": []
        }
        
        processed = 0
        total = len(before_pdfs) + len(after_pdfs)
        
        # Process Before PDFs
        print(f"\n[{job_id}] Processing {len(before_pdfs)} before PDFs...")
        for pdf_path in before_pdfs:
            try:
                doc = fitz.open(pdf_path)
                if len(doc) == 0:
                    continue
                
                page = doc[0]
                page_rect = page.rect
                page_width, page_height = page_rect.width, page_rect.height
                
                # Render at 150 DPI
                zoom = 150 / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False, colorspace=fitz.csRGB)
                
                output_filename = f"{pdf_path.stem}_page_1.png"
                output_path = before_output / output_filename
                pix.save(str(output_path))
                
                # Extract text (from your existing code)
                from pdf_ingest_api import extract_text_with_coordinates, apply_ocr_to_image
                page_type, text_blocks, has_vector = extract_text_with_coordinates(page)
                
                ocr_applied = False
                if not has_vector:
                    ocr_blocks = apply_ocr_to_image(output_path, page_width, page_height)
                    if ocr_blocks:
                        text_blocks.extend(ocr_blocks)
                        ocr_applied = True
                
                # Save text JSON
                text_json_filename = f"{pdf_path.stem}_page_1.text.json"
                text_json_path = before_output / text_json_filename
                
                from dataclasses import asdict
                text_data = {
                    "pdf_name": pdf_path.name,
                    "page_number": 1,
                    "page_type": page_type.value,
                    "has_vector_text": has_vector,
                    "ocr_applied": ocr_applied,
                    "page_dimensions": {"width": page_width, "height": page_height},
                    "text_block_count": len(text_blocks),
                    "text_blocks": [asdict(tb) for tb in text_blocks]
                }
                
                with open(text_json_path, 'w') as f:
                    json.dump(text_data, f, indent=2)
                
                preview_results["before"].append({
                    "pdf_name": pdf_path.name,
                    "image_path": str(output_path),
                    "text_json_path": str(text_json_path)
                })
                
                doc.close()
                
                processed += 1
                progress = (processed / total) * 30  # Preview = 30% of total
                job_status_store[job_id]["progress"] = round(progress, 2)
                job_status_store[job_id]["updated_at"] = datetime.now().isoformat()
                
            except Exception as e:
                job_status_store[job_id]["errors"].append(f"Before - {pdf_path.name}: {str(e)}")
        
        # Process After PDFs (same logic)
        print(f"[{job_id}] Processing {len(after_pdfs)} after PDFs...")
        for pdf_path in after_pdfs:
            try:
                doc = fitz.open(pdf_path)
                if len(doc) == 0:
                    continue
                
                page = doc[0]
                page_rect = page.rect
                page_width, page_height = page_rect.width, page_rect.height
                
                zoom = 150 / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False, colorspace=fitz.csRGB)
                
                output_filename = f"{pdf_path.stem}_page_1.png"
                output_path = after_output / output_filename
                pix.save(str(output_path))
                
                from pdf_ingest_api import extract_text_with_coordinates, apply_ocr_to_image
                page_type, text_blocks, has_vector = extract_text_with_coordinates(page)
                
                ocr_applied = False
                if not has_vector:
                    ocr_blocks = apply_ocr_to_image(output_path, page_width, page_height)
                    if ocr_blocks:
                        text_blocks.extend(ocr_blocks)
                        ocr_applied = True
                
                text_json_filename = f"{pdf_path.stem}_page_1.text.json"
                text_json_path = after_output / text_json_filename
                
                from dataclasses import asdict
                text_data = {
                    "pdf_name": pdf_path.name,
                    "page_number": 1,
                    "page_type": page_type.value,
                    "has_vector_text": has_vector,
                    "ocr_applied": ocr_applied,
                    "page_dimensions": {"width": page_width, "height": page_height},
                    "text_block_count": len(text_blocks),
                    "text_blocks": [asdict(tb) for tb in text_blocks]
                }
                
                with open(text_json_path, 'w') as f:
                    json.dump(text_data, f, indent=2)
                
                preview_results["after"].append({
                    "pdf_name": pdf_path.name,
                    "image_path": str(output_path),
                    "text_json_path": str(text_json_path)
                })
                
                doc.close()
                
                processed += 1
                progress = (processed / total) * 30
                job_status_store[job_id]["progress"] = round(progress, 2)
                job_status_store[job_id]["updated_at"] = datetime.now().isoformat()
                
            except Exception as e:
                job_status_store[job_id]["errors"].append(f"After - {pdf_path.name}: {str(e)}")
        
        job_status_store[job_id]["preview_results"] = preview_results
        
        # Stage 2: Symbol Detection (if auto_detect)
        if auto_detect:
            await run_detection_stage(job_id, preview_results)
        
        # Mark as completed
        job_status_store[job_id]["status"] = "completed"
        job_status_store[job_id]["progress"] = 100
        job_status_store[job_id]["updated_at"] = datetime.now().isoformat()
        
        print(f"\n[{job_id}] Pipeline completed successfully!")
        
    except Exception as e:
        job_status_store[job_id]["status"] = "failed"
        job_status_store[job_id]["errors"].append(f"Pipeline failed: {str(e)}")
        job_status_store[job_id]["updated_at"] = datetime.now().isoformat()
        print(f"[{job_id}] Pipeline failed: {str(e)}")

async def run_detection_stage(job_id: str, preview_results: Dict):
    """Run symbol detection on all images"""
    try:
        job_status_store[job_id]["stage"] = "symbol_detection"
        job_status_store[job_id]["progress"] = 30
        
        detector = RoboflowSymbolDetector(
            api_key=ROBOFLOW_API_KEY,
            model_id=ROBOFLOW_MODEL_ID,
            conf_threshold=CONFIDENCE_THRESHOLD
        )
        
        detection_results = {
            "before": [],
            "after": []
        }
        
        total_images = len(preview_results["before"]) + len(preview_results["after"])
        processed = 0
        
        # Detect in Before images
        print(f"[{job_id}] Running detection on {len(preview_results['before'])} before images...")
        for item in preview_results["before"]:
            try:
                symbols = detector.detect(item["image_path"])
                
                # Load text and associate
                with open(item["text_json_path"], 'r') as f:
                    text_data = json.load(f)
                text_blocks = text_data.get('text_blocks', [])
                
                symbols = detector.associate_text_with_symbols(symbols, text_blocks)
                
                # Save detection results
                detection_json_path = Path(item["image_path"]).parent / f"{Path(item['image_path']).stem}.detections.json"
                detector.save_results(symbols, str(detection_json_path))
                
                # Save visualization
                viz_path = Path(item["image_path"]).parent / f"{Path(item['image_path']).stem}.viz.png"
                detector.visualize_detections(item["image_path"], symbols, str(viz_path))
                
                detection_results["before"].append({
                    "pdf_name": item["pdf_name"],
                    "detections_path": str(detection_json_path),
                    "visualization_path": str(viz_path),
                    "symbol_count": len(symbols)
                })
                
                processed += 1
                progress = 30 + (processed / total_images) * 50  # Detection = 50% of total
                job_status_store[job_id]["progress"] = round(progress, 2)
                
            except Exception as e:
                job_status_store[job_id]["errors"].append(f"Detection failed for {item['pdf_name']}: {str(e)}")
        
        # Detect in After images
        print(f"[{job_id}] Running detection on {len(preview_results['after'])} after images...")
        for item in preview_results["after"]:
            try:
                symbols = detector.detect(item["image_path"])
                
                with open(item["text_json_path"], 'r') as f:
                    text_data = json.load(f)
                text_blocks = text_data.get('text_blocks', [])
                
                symbols = detector.associate_text_with_symbols(symbols, text_blocks)
                
                detection_json_path = Path(item["image_path"]).parent / f"{Path(item['image_path']).stem}.detections.json"
                detector.save_results(symbols, str(detection_json_path))
                
                viz_path = Path(item["image_path"]).parent / f"{Path(item['image_path']).stem}.viz.png"
                detector.visualize_detections(item["image_path"], symbols, str(viz_path))
                
                detection_results["after"].append({
                    "pdf_name": item["pdf_name"],
                    "detections_path": str(detection_json_path),
                    "visualization_path": str(viz_path),
                    "symbol_count": len(symbols)
                })
                
                processed += 1
                progress = 30 + (processed / total_images) * 50
                job_status_store[job_id]["progress"] = round(progress, 2)
                
            except Exception as e:
                job_status_store[job_id]["errors"].append(f"Detection failed for {item['pdf_name']}: {str(e)}")
        
        job_status_store[job_id]["detection_results"] = detection_results
        
        # Stage 3: Comparison
        await run_comparison_stage(job_id, detection_results)
        
    except Exception as e:
        job_status_store[job_id]["errors"].append(f"Detection stage failed: {str(e)}")

async def run_comparison_stage(job_id: str, detection_results: Dict):
    """Run before-after comparison"""
    try:
        job_status_store[job_id]["stage"] = "comparison"
        job_status_store[job_id]["progress"] = 80
        
        comparator = BeforeAfterComparator(matching_threshold=50.0)
        
        comparison_results = []
        
        # Compare each before-after pair
        num_pairs = min(len(detection_results["before"]), len(detection_results["after"]))
        
        print(f"[{job_id}] Comparing {num_pairs} before-after pairs...")
        for i in range(num_pairs):
            try:
                before_item = detection_results["before"][i]
                after_item = detection_results["after"][i]
                
                # Load detection JSONs
                with open(before_item["detections_path"], 'r') as f:
                    before_data = json.load(f)
                with open(after_item["detections_path"], 'r') as f:
                    after_data = json.load(f)
                
                before_symbols = before_data['symbols']
                after_symbols = after_data['symbols']
                
                # Run comparison
                changes = comparator.apply_callout_rules(before_symbols, after_symbols)
                
                # Save comparison report
                output_dir = Path("./jobs") / job_id / "comparisons"
                output_dir.mkdir(parents=True, exist_ok=True)
                
                report_path = output_dir / f"comparison_{i+1}.json"
                report = comparator.generate_report(changes, str(report_path))
                
                comparison_results.append({
                    "before_pdf": before_item["pdf_name"],
                    "after_pdf": after_item["pdf_name"],
                    "report_path": str(report_path),
                    "total_changes": len(changes),
                    "changes_summary": report["changes_by_callout"]
                })
                
            except Exception as e:
                job_status_store[job_id]["errors"].append(f"Comparison {i+1} failed: {str(e)}")
        
        job_status_store[job_id]["comparison_results"] = comparison_results
        job_status_store[job_id]["progress"] = 95
        
        print(f"[{job_id}] Comparison completed. Found changes in {len(comparison_results)} pairs.")
        
    except Exception as e:
        job_status_store[job_id]["errors"].append(f"Comparison stage failed: {str(e)}")

@app.get("/api/v1/jobs/{job_id}/status")
async def get_job_status(job_id: str):
    """Get job status"""
    if job_id not in job_status_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    return job_status_store[job_id]

@app.get("/api/v1/jobs/{job_id}/results")
async def get_job_results(job_id: str):
    """Get complete job results"""
    if job_id not in job_status_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    job_data = job_status_store[job_id]
    
    if job_data["status"] != "completed":
        return {
            "job_id": job_id,
            "status": job_data["status"],
            "message": "Job not completed yet"
        }
    
    return {
        "job_id": job_id,
        "status": job_data["status"],
        "preview_results": job_data.get("preview_results"),
        "detection_results": job_data.get("detection_results"),
        "comparison_results": job_data.get("comparison_results"),
        "errors": job_data.get("errors", [])
    }

@app.get("/api/v1/jobs")
async def list_jobs(status: Optional[str] = None, limit: int = 50):
    """List all jobs"""
    jobs = []
    
    for job_id, job_data in list(job_status_store.items())[:limit]:
        if status is None or job_data["status"] == status:
            jobs.append({
                "job_id": job_id,
                "status": job_data["status"],
                "stage": job_data.get("stage"),
                "progress": job_data.get("progress"),
                "created_at": job_data["created_at"],
                "updated_at": job_data["updated_at"]
            })
    
    return {
        "total": len(jobs),
        "jobs": jobs
    }

if __name__ == "__main__":
    uvicorn.run(
        "pdf_ingest_api_with_detection:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
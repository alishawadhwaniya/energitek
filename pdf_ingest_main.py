"""
Map Comparison System - Coordinate-Aware PDF Ingestion Pipeline
Task 1: Automated job-level ingestion with coordinate extraction

This module implements the core ingestion pipeline that:
- Accepts Before/After PDF pairs
- Extracts vector text with coordinates
- Renders high-quality images
- Provides OCR fallback for raster content
- Generates standardized output packages
"""

import os
import json
import logging
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum

import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image
import pytesseract

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PageType(Enum):
    """Classification of page content type"""
    VECTOR = "vector"
    RASTER = "raster"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class QualityScore(Enum):
    """Quality assessment levels"""
    EXCELLENT = "excellent"  # >95% confidence
    GOOD = "good"            # 80-95% confidence
    FAIR = "fair"            # 60-80% confidence
    POOR = "poor"            # <60% confidence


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


@dataclass
class PageMetadata:
    """Metadata for a single page"""
    page_number: int
    width: float
    height: float
    dpi: int
    page_type: str
    text_blocks: List[Dict]
    quality_score: str
    has_vector_text: bool
    has_raster_content: bool
    ocr_applied: bool
    processing_time_ms: float
    warnings: List[str]


@dataclass
class JobManifest:
    """Complete job manifest"""
    job_id: str
    job_name: str
    created_at: str
    before_pdf: str
    after_pdf: str
    total_pages_before: int
    total_pages_after: int
    pages_metadata: Dict[str, List[PageMetadata]]
    overall_quality: str
    warnings: List[str]
    errors: List[str]
    processing_time_seconds: float


class PDFIngestionPipeline:
    """
    Main ingestion pipeline for coordinate-aware PDF processing
    """
    
    def __init__(self, output_base_dir: str = "./jobs", target_dpi: int = 150):
        """
        Initialize the ingestion pipeline
        
        Args:
            output_base_dir: Base directory for job outputs
            target_dpi: Target DPI for image rendering (default: 300)
        """
        self.output_base_dir = Path(output_base_dir)
        self.target_dpi = target_dpi
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        
        # Quality thresholds
        self.vector_text_threshold = 0.1  # Min % of vector text to classify as vector
        self.ocr_confidence_threshold = 60  # Min OCR confidence for good quality
        
        logger.info(f"Initialized PDF Ingestion Pipeline - Output: {self.output_base_dir}")
    
    def process_job(self, 
                   before_pdf_path: str, 
                   after_pdf_path: str, 
                   job_name: Optional[str] = None) -> Tuple[str, JobManifest]:
        """
        Process a complete job (Before/After PDF pair)
        
        Args:
            before_pdf_path: Path to Before PDF
            after_pdf_path: Path to After PDF
            job_name: Optional job name (auto-generated if not provided)
            
        Returns:
            Tuple of (job_id, JobManifest)
        """
        start_time = datetime.now()
        
        # Validate inputs
        before_path = Path(before_pdf_path)
        after_path = Path(after_pdf_path)
        
        if not before_path.exists():
            raise FileNotFoundError(f"Before PDF not found: {before_pdf_path}")
        if not after_path.exists():
            raise FileNotFoundError(f"After PDF not found: {after_pdf_path}")
        
        # Generate job ID and name
        job_id = self._generate_job_id(before_path, after_path)
        if job_name is None:
            job_name = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"Processing job: {job_name} (ID: {job_id})")
        
        # Create job directory structure
        job_dir = self._create_job_directory(job_id, job_name)
        
        # Initialize audit log
        audit_log = []
        warnings = []
        errors = []
        
        try:
            # Process Before PDF
            logger.info(f"Processing Before PDF: {before_path.name}")
            before_metadata = self._process_pdf(
                before_path, 
                job_dir / "before", 
                "before",
                audit_log
            )
            
            # Process After PDF
            logger.info(f"Processing After PDF: {after_path.name}")
            after_metadata = self._process_pdf(
                after_path, 
                job_dir / "after", 
                "after",
                audit_log
            )
            
            # Collect warnings from both PDFs
            for meta in before_metadata + after_metadata:
                warnings.extend(meta.warnings)
            
            # Calculate overall quality
            overall_quality = self._calculate_overall_quality(
                before_metadata + after_metadata
            )
            
            # Create manifest
            manifest = JobManifest(
                job_id=job_id,
                job_name=job_name,
                created_at=datetime.now().isoformat(),
                before_pdf=str(before_path),
                after_pdf=str(after_path),
                total_pages_before=len(before_metadata),
                total_pages_after=len(after_metadata),
                pages_metadata={
                    "before": [asdict(m) for m in before_metadata],
                    "after": [asdict(m) for m in after_metadata]
                },
                overall_quality=overall_quality,
                warnings=list(set(warnings)),
                errors=errors,
                processing_time_seconds=(datetime.now() - start_time).total_seconds()
            )
            
            # Save manifest
            manifest_path = job_dir / "manifest.json"
            with open(manifest_path, 'w') as f:
                json.dump(asdict(manifest), f, indent=2)
            
            # Save audit log
            audit_log_path = job_dir / "audit_log.json"
            with open(audit_log_path, 'w') as f:
                json.dump(audit_log, f, indent=2)
            
            logger.info(f"Job processing complete: {job_name}")
            logger.info(f"  Before pages: {len(before_metadata)}")
            logger.info(f"  After pages: {len(after_metadata)}")
            logger.info(f"  Overall quality: {overall_quality}")
            logger.info(f"  Output directory: {job_dir}")
            
            return job_id, manifest
            
        except Exception as e:
            logger.error(f"Error processing job: {str(e)}", exc_info=True)
            errors.append(str(e))
            raise
    
    def _process_pdf(self, 
                    pdf_path: Path, 
                    output_dir: Path, 
                    pdf_type: str,
                    audit_log: List) -> List[PageMetadata]:
        """
        Process a single PDF file
        
        Args:
            pdf_path: Path to PDF file
            output_dir: Output directory for this PDF
            pdf_type: "before" or "after"
            audit_log: Audit log to append to
            
        Returns:
            List of PageMetadata objects
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        pages_dir = output_dir / "pages"
        pages_dir.mkdir(exist_ok=True)
        
        metadata_list = []
        
        try:
            doc = fitz.open(pdf_path)
            
            audit_log.append({
                "timestamp": datetime.now().isoformat(),
                "event": "pdf_opened",
                "pdf_type": pdf_type,
                "path": str(pdf_path),
                "page_count": len(doc)
            })
            
            for page_num in range(len(doc)):
                page_start = datetime.now()
                page = doc[page_num]
                
                logger.info(f"  Processing page {page_num + 1}/{len(doc)}")
                
                # Extract page dimensions
                rect = page.rect
                width, height = rect.width, rect.height
                
                # Classify page type and extract text
                page_type, text_blocks, has_vector = self._extract_text_with_coordinates(
                    page
                )
                
                # Render page to high-quality image
                image_path = pages_dir / f"page_{page_num + 1:03d}.png"
                self._render_page_to_image(page, image_path, self.target_dpi)
                
                # Apply OCR if needed
                ocr_applied = False
                if not has_vector or page_type in [PageType.RASTER, PageType.MIXED]:
                    ocr_blocks = self._apply_ocr(image_path, width, height)
                    if ocr_blocks:
                        text_blocks.extend(ocr_blocks)
                        ocr_applied = True
                
                # Calculate quality score
                quality_score = self._assess_page_quality(
                    page_type, 
                    text_blocks, 
                    has_vector
                )
                
                # Detect warnings
                warnings = []
                if quality_score == QualityScore.POOR.value:
                    warnings.append("Low quality page detected - manual review recommended")
                if page_type == PageType.RASTER:
                    warnings.append("Fully raster page - OCR applied")
                if not text_blocks:
                    warnings.append("No text detected on page")
                
                # Save text blocks to JSON
                text_json_path = pages_dir / f"page_{page_num + 1:03d}.text.json"
                with open(text_json_path, 'w') as f:
                    json.dump([asdict(tb) for tb in text_blocks], f, indent=2)
                
                # Create metadata
                processing_time = (datetime.now() - page_start).total_seconds() * 1000
                page_meta = PageMetadata(
                    page_number=page_num + 1,
                    width=width,
                    height=height,
                    dpi=self.target_dpi,
                    page_type=page_type.value,
                    text_blocks=[asdict(tb) for tb in text_blocks],
                    quality_score=quality_score,
                    has_vector_text=has_vector,
                    has_raster_content=(page_type in [PageType.RASTER, PageType.MIXED]),
                    ocr_applied=ocr_applied,
                    processing_time_ms=processing_time,
                    warnings=warnings
                )
                
                metadata_list.append(page_meta)
                
                audit_log.append({
                    "timestamp": datetime.now().isoformat(),
                    "event": "page_processed",
                    "pdf_type": pdf_type,
                    "page_number": page_num + 1,
                    "page_type": page_type.value,
                    "text_blocks_count": len(text_blocks),
                    "quality": quality_score,
                    "processing_time_ms": processing_time
                })
            
            doc.close()
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {str(e)}")
            audit_log.append({
                "timestamp": datetime.now().isoformat(),
                "event": "error",
                "pdf_type": pdf_type,
                "error": str(e)
            })
            raise
        
        return metadata_list
    
    def _extract_text_with_coordinates(self, page) -> Tuple[PageType, List[TextBlock], bool]:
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
    
    def _render_page_to_image(self, page, output_path: Path, dpi: int):
        """
        Render PDF page to high-quality PNG image
        Extracts image exactly as it appears in the PDF with no modifications
        """
        try:
            # Calculate zoom factor for target DPI
            zoom = dpi / 72.0  # PDF default is 72 DPI
            mat = fitz.Matrix(zoom, zoom)
            
            # Render page exactly as-is with no modifications
            # alpha=False ensures no transparency, preserving original colors
            pix = page.get_pixmap(matrix=mat, alpha=False)
            
            # Save as PNG with no modifications
            pix.save(str(output_path))
            
            # NO normalization, NO color changes, NO image processing
            # Image is extracted exactly as it appears in the PDF
            
        except Exception as e:
            logger.error(f"Error rendering page: {str(e)}")
            raise
    
    def _apply_ocr(self, image_path: Path, page_width: float, page_height: float) -> List[TextBlock]:
        """
        Apply OCR to extract text from raster content
        
        Returns:
            List of TextBlocks with OCR results
        """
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
            # Return empty list on OCR failure
        
        return ocr_blocks
    
    def _assess_page_quality(self, 
                            page_type: PageType, 
                            text_blocks: List[TextBlock],
                            has_vector: bool) -> str:
        """
        Assess overall page quality
        """
        if not text_blocks:
            return QualityScore.POOR.value
        
        # Calculate average confidence
        avg_confidence = sum(tb.confidence for tb in text_blocks) / len(text_blocks)
        
        if page_type == PageType.VECTOR and has_vector:
            return QualityScore.EXCELLENT.value
        elif avg_confidence > 0.8:
            return QualityScore.GOOD.value
        elif avg_confidence > 0.6:
            return QualityScore.FAIR.value
        else:
            return QualityScore.POOR.value
    
    def _calculate_overall_quality(self, all_metadata: List[PageMetadata]) -> str:
        """
        Calculate overall quality across all pages
        """
        if not all_metadata:
            return QualityScore.POOR.value
        
        quality_scores = [m.quality_score for m in all_metadata]
        
        # Count quality levels
        excellent = quality_scores.count(QualityScore.EXCELLENT.value)
        good = quality_scores.count(QualityScore.GOOD.value)
        fair = quality_scores.count(QualityScore.FAIR.value)
        poor = quality_scores.count(QualityScore.POOR.value)
        
        total = len(quality_scores)
        
        # Determine overall quality
        if excellent / total > 0.8:
            return QualityScore.EXCELLENT.value
        elif (excellent + good) / total > 0.7:
            return QualityScore.GOOD.value
        elif poor / total < 0.3:
            return QualityScore.FAIR.value
        else:
            return QualityScore.POOR.value
    
    def _generate_job_id(self, before_path: Path, after_path: Path) -> str:
        """
        Generate unique job ID based on file paths and timestamp
        """
        content = f"{before_path.name}_{after_path.name}_{datetime.now().isoformat()}"
        return hashlib.md5(content.encode()).hexdigest()[:12]
    
    def _create_job_directory(self, job_id: str, job_name: str) -> Path:
        """
        Create standardized job directory structure
        
        Structure:
        jobs/
          {job_id}_{job_name}/
            before/
              pages/
                page_001.png
                page_001.text.json
            after/
              pages/
                page_001.png
                page_001.text.json
            manifest.json
            audit_log.json
        """
        job_dir = self.output_base_dir / f"{job_id}_{job_name}"
        job_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (job_dir / "before" / "pages").mkdir(parents=True, exist_ok=True)
        (job_dir / "after" / "pages").mkdir(parents=True, exist_ok=True)
        
        return job_dir


# Example usage
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = PDFIngestionPipeline(output_base_dir="./jobs", target_dpi=150)
    
    # Process a job
    try:
        job_id, manifest = pipeline.process_job(
            before_pdf_path="path/to/before.pdf",
            after_pdf_path="path/to/after.pdf",
            job_name="example_job"
        )
        
        print(f"\n{'='*60}")
        print(f"Job Processing Complete!")
        print(f"{'='*60}")
        print(f"Job ID: {job_id}")
        print(f"Job Name: {manifest.job_name}")
        print(f"Before Pages: {manifest.total_pages_before}")
        print(f"After Pages: {manifest.total_pages_after}")
        print(f"Overall Quality: {manifest.overall_quality}")
        print(f"Processing Time: {manifest.processing_time_seconds:.2f}s")
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"Error: {e}")
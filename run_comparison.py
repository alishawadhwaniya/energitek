"""
Simple runner to compare two PDFs and generate callouts
Usage: python run_comparison.py before.pdf after.pdf
"""

import sys
import asyncio
from pathlib import Path
import shutil
import json

# Import your modules
from symbol_detection_service import RoboflowSymbolDetector, process_pdf_page_with_detection
from before_after_comparison import BeforeAfterComparator
from callout_generator import generate_after_pdf_with_callouts
from improved_comparison_rules import ImprovedComparator

# Configuration
ROBOFLOW_API_KEY = "IkWxvblb45hY3NrtrvpS"
ROBOFLOW_MODEL_ID = "network-map-symbols/2"
CONFIDENCE_THRESHOLD = 0.15  # Lowered for better detection

def extract_pdf_to_image(pdf_path: str, output_dir: Path) -> tuple:
    """Extract first page of PDF to image and text"""
    import fitz
    from pdf_ingest_api import extract_text_with_coordinates, apply_ocr_to_image
    from dataclasses import asdict
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    doc = fitz.open(pdf_path)
    if len(doc) == 0:
        raise ValueError(f"PDF {pdf_path} has no pages")
    
    page = doc[0]
    page_rect = page.rect
    page_width, page_height = page_rect.width, page_rect.height
    
    # Render at 150 DPI
    zoom = 150 / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False, colorspace=fitz.csRGB)
    
    # Save image
    pdf_name = Path(pdf_path).stem
    image_path = output_dir / f"{pdf_name}.png"
    pix.save(str(image_path))
    
    # Extract text
    page_type, text_blocks, has_vector = extract_text_with_coordinates(page)
    
    ocr_applied = False
    if not has_vector:
        ocr_blocks = apply_ocr_to_image(image_path, page_width, page_height)
        if ocr_blocks:
            text_blocks.extend(ocr_blocks)
            ocr_applied = True
    
    # Save text JSON
    text_json_path = output_dir / f"{pdf_name}.text.json"
    text_data = {
        "pdf_name": Path(pdf_path).name,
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
    
    doc.close()
    
    return str(image_path), str(text_json_path), (page_width, page_height)

def run_detection(image_path: str, text_json_path: str, output_dir: Path) -> str:
    """Run symbol detection"""
    detector = RoboflowSymbolDetector(
        api_key=ROBOFLOW_API_KEY,
        model_id=ROBOFLOW_MODEL_ID,
        conf_threshold=CONFIDENCE_THRESHOLD
    )
    
    print(f"  Running detection...")
    symbols = detector.detect(image_path)
    
    # Load text blocks
    with open(text_json_path, 'r') as f:
        text_data = json.load(f)
    text_blocks = text_data.get('text_blocks', [])
    
    # Associate text
    symbols = detector.associate_text_with_symbols(symbols, text_blocks)
    
    # Save results
    detections_path = output_dir / "detections.json"
    detector.save_results(symbols, str(detections_path))
    
    # Save visualization
    viz_path = output_dir / "detections_viz.png"
    detector.visualize_detections(image_path, symbols, str(viz_path))
    
    print(f"  Found {len(symbols)} symbols")
    return str(detections_path)

def run_comparison(before_detections: str, after_detections: str, output_dir: Path) -> dict:
    """Run comparison between before and after"""
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(before_detections, 'r') as f:
        before_data = json.load(f)
    with open(after_detections, 'r') as f:
        after_data = json.load(f)
    
    before_symbols = before_data['symbols']
    after_symbols = after_data['symbols']
    
    print(f"  Comparing {len(before_symbols)} before vs {len(after_symbols)} after symbols...")
    
    # Use improved comparator with larger threshold
    comparator = ImprovedComparator(matching_threshold=200.0)
    changes = comparator.apply_callout_rules(before_symbols, after_symbols)
    
    # Generate report
    report_path = output_dir / "comparison_report.json"
    report = comparator.generate_report(changes, str(report_path))
    
    print(f"  Found {len(changes)} changes")
    return report, changes

def main():
    if len(sys.argv) != 3:
        print("Usage: python run_comparison.py <before.pdf> <after.pdf>")
        print("\nExample:")
        print("  python run_comparison.py before_fiber.pdf after_coax.pdf")
        sys.exit(1)
    
    before_pdf = sys.argv[1]
    after_pdf = sys.argv[2]
    
    # Validate inputs
    if not Path(before_pdf).exists():
        print(f"Error: Before PDF not found: {before_pdf}")
        sys.exit(1)
    
    if not Path(after_pdf).exists():
        print(f"Error: After PDF not found: {after_pdf}")
        sys.exit(1)
    
    print("=" * 60)
    print("PDF COMPARISON WITH CALLOUT GENERATION")
    print("=" * 60)
    
    # Create output directories
    output_base = Path("./comparison_output")
    before_dir = output_base / "before"
    after_dir = output_base / "after"
    comparison_dir = output_base / "comparison"
    
    # Ensure all directories exist
    before_dir.mkdir(parents=True, exist_ok=True)
    after_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n[1/5] Extracting Before PDF...")
    before_image, before_text_json, before_dims = extract_pdf_to_image(before_pdf, before_dir)
    print(f"  ✓ Saved to: {before_image}")
    
    print("\n[2/5] Extracting After PDF...")
    after_image, after_text_json, after_dims = extract_pdf_to_image(after_pdf, after_dir)
    print(f"  ✓ Saved to: {after_image}")
    
    print("\n[3/5] Detecting symbols in Before PDF...")
    before_detections = run_detection(before_image, before_text_json, before_dir)
    
    print("\n[4/5] Detecting symbols in After PDF...")
    after_detections = run_detection(after_image, after_text_json, after_dir)
    
    print("\n[5/5] Comparing and generating callouts...")
    report, changes = run_comparison(before_detections, after_detections, comparison_dir)
    
    # Generate final PDF with callouts
    print("\n[6/6] Generating final PDF with callouts...")
    output_pdf = comparison_dir / "after_with_callouts.pdf"
    
    generate_after_pdf_with_callouts(
        original_pdf_path=after_pdf,
        changes=changes,
        output_path=str(output_pdf)
    )
    
    print("\n" + "=" * 60)
    print("COMPARISON COMPLETE!")
    print("=" * 60)
    print(f"\n📊 Summary:")
    print(f"  Total changes detected: {len(changes)}")
    print(f"\n  Changes by callout type:")
    for callout, count in report['changes_by_callout'].items():
        print(f"    • {callout}: {count}")
    
    print(f"\n📁 Output files:")
    print(f"  • Comparison report: {comparison_dir / 'comparison_report.json'}")
    print(f"  • Final PDF with callouts: {output_pdf}")
    print(f"  • Before detection viz: {before_dir / 'detections_viz.png'}")
    print(f"  • After detection viz: {after_dir / 'detections_viz.png'}")
    print("\n✓ Done!")

if __name__ == "__main__":
    main()
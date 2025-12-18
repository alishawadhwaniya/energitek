"""
Compare Generated Annotations with Reference
Shows side-by-side comparison of original callouts vs generated ones
"""

import sys
import fitz
from PIL import Image, ImageDraw
import io

def pdf_page_to_image(pdf_path, page_num=0, dpi=200):
    """Convert PDF page to PIL Image"""
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img

def create_comparison(reference_pdf, generated_pdf, output_path):
    """Create side-by-side comparison"""
    print("Loading PDFs...")
    
    # Load both PDFs
    ref_img = pdf_page_to_image(reference_pdf, page_num=0, dpi=200)
    gen_img = pdf_page_to_image(generated_pdf, page_num=0, dpi=200)
    
    # Resize if needed to match heights
    if ref_img.height != gen_img.height:
        ratio = ref_img.height / gen_img.height
        new_width = int(gen_img.width * ratio)
        gen_img = gen_img.resize((new_width, ref_img.height), Image.Resampling.LANCZOS)
    
    # Create side-by-side image
    total_width = ref_img.width + gen_img.width + 20  # 20px gap
    comparison = Image.new('RGB', (total_width, ref_img.height), (255, 255, 255))
    
    # Paste images
    comparison.paste(ref_img, (0, 0))
    comparison.paste(gen_img, (ref_img.width + 20, 0))
    
    # Add labels
    draw = ImageDraw.Draw(comparison)
    draw.text((10, 10), "REFERENCE (Original Callouts)", fill=(255, 0, 0))
    draw.text((ref_img.width + 30, 10), "GENERATED (Pipeline Output)", fill=(0, 128, 0))
    
    # Save
    comparison.save(output_path, quality=95)
    print(f"✓ Comparison saved to: {output_path}")
    print(f"  Image size: {comparison.size}")
    print(f"\nOpen the image to visually compare the callouts!")

def extract_callout_stats(pdf_path):
    """Try to extract callout count from PDF"""
    doc = fitz.open(pdf_path)
    page = doc[0]
    
    # Count annotations
    annot_count = 0
    for annot in page.annots():
        annot_count += 1
    
    # Count text instances of common callouts
    text = page.get_text()
    
    callout_patterns = ['J\n', ' A ', ' E ', ' G ', ' H ', 'UPGRADE', 'SPLICE']
    matches = {}
    for pattern in callout_patterns:
        count = text.count(pattern)
        if count > 0:
            matches[pattern.strip()] = count
    
    doc.close()
    
    return annot_count, matches

def main():
    if len(sys.argv) < 3:
        print("Usage: python compare_annotations.py <reference_with_callouts.pdf> <generated.pdf> [output.png]")
        print("\nExample:")
        print("  python compare_annotations.py after.pdf annotated_output.pdf comparison.png")
        sys.exit(1)
    
    reference_pdf = sys.argv[1]
    generated_pdf = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "comparison.png"
    
    print("=" * 70)
    print("ANNOTATION COMPARISON TOOL")
    print("=" * 70)
    
    # Create visual comparison
    create_comparison(reference_pdf, generated_pdf, output_path)
    
    # Extract stats
    print("\nExtracting statistics...")
    ref_annots, ref_matches = extract_callout_stats(reference_pdf)
    gen_annots, gen_matches = extract_callout_stats(generated_pdf)
    
    print(f"\nReference PDF:")
    print(f"  Annotations: {ref_annots}")
    if ref_matches:
        print(f"  Detected callouts:")
        for pattern, count in ref_matches.items():
            print(f"    {pattern}: {count}")
    
    print(f"\nGenerated PDF:")
    print(f"  Annotations: {gen_annots}")
    if gen_matches:
        print(f"  Detected callouts:")
        for pattern, count in gen_matches.items():
            print(f"    {pattern}: {count}")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()
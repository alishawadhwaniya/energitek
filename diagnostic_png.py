"""
PNG Diagnostic Tool - Identify issues with generated PNG files
"""

import struct
from pathlib import Path
from PIL import Image
import cv2

def diagnose_png(png_path: str):
    """
    Comprehensive diagnosis of PNG file issues
    """
    path = Path(png_path)
    
    print(f"Diagnosing: {path.name}")
    print("="*60)
    
    # 1. Check file exists and size
    if not path.exists():
        print("❌ File does not exist!")
        return
    
    file_size = path.stat().st_size
    print(f"✓ File exists: {file_size:,} bytes")
    
    # 2. Check PNG signature
    with open(path, 'rb') as f:
        signature = f.read(8)
        expected = b'\x89PNG\r\n\x1a\n'
        if signature == expected:
            print("✓ Valid PNG signature")
        else:
            print(f"❌ Invalid PNG signature: {signature.hex()}")
            print(f"   Expected: {expected.hex()}")
            return
    
    # 3. Try reading with PIL
    try:
        img = Image.open(path)
        print(f"✓ PIL can open: {img.size}, mode={img.mode}, format={img.format}")
        
        # Check for palette/indexed color
        if img.mode == 'P':
            print("  ⚠️  Image is palette/indexed color mode")
        
        # Try to load the image data
        img.load()
        print("✓ PIL can load image data")
        
        # Check for corruption by trying to get pixel data
        img.getpixel((0, 0))
        print("✓ Can read pixel data")
        
    except Exception as e:
        print(f"❌ PIL cannot open: {e}")
    
    # 4. Try reading with OpenCV
    try:
        img_cv = cv2.imread(str(path))
        if img_cv is not None:
            print(f"✓ OpenCV can open: {img_cv.shape}")
        else:
            print("❌ OpenCV cannot open (returns None)")
    except Exception as e:
        print(f"❌ OpenCV error: {e}")
    
    # 5. Check PNG chunks
    try:
        with open(path, 'rb') as f:
            f.read(8)  # Skip signature
            chunks = []
            while True:
                length_bytes = f.read(4)
                if len(length_bytes) < 4:
                    break
                length = struct.unpack('>I', length_bytes)[0]
                chunk_type = f.read(4).decode('ascii', errors='ignore')
                chunks.append((chunk_type, length))
                f.seek(length + 4, 1)  # Skip data and CRC
                if chunk_type == 'IEND':
                    break
            
            print(f"✓ PNG chunks found: {', '.join(c[0] for c in chunks)}")
            
            # Check for required chunks
            chunk_types = [c[0] for c in chunks]
            if 'IHDR' not in chunk_types:
                print("❌ Missing IHDR chunk!")
            if 'IDAT' not in chunk_types:
                print("❌ Missing IDAT chunk!")
            if 'IEND' not in chunk_types:
                print("⚠️  Missing IEND chunk!")
                
    except Exception as e:
        print(f"⚠️  Could not parse chunks: {e}")
    
    # 6. Try alternative save method
    print("\n" + "="*60)
    print("Testing alternative save methods:")
    try:
        img = Image.open(path)
        
        # Save with PIL (re-encode)
        test_path = path.parent / f"test_pil_{path.name}"
        img.save(test_path, 'PNG')
        print(f"✓ PIL re-save successful: {test_path.name}")
        
        # Convert to RGB if needed
        if img.mode not in ('RGB', 'RGBA'):
            img_rgb = img.convert('RGB')
            test_path_rgb = path.parent / f"test_rgb_{path.name}"
            img_rgb.save(test_path_rgb, 'PNG')
            print(f"✓ RGB conversion successful: {test_path_rgb.name}")
            
    except Exception as e:
        print(f"❌ Alternative save failed: {e}")
    
    print("="*60)


def test_pymupdf_render():
    """
    Test PyMuPDF rendering with different options
    """
    import fitz
    
    print("\nTesting PyMuPDF rendering options:")
    print("="*60)
    
    # Create a simple test PDF
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 50), "Test Page", fontsize=20)
    
    test_pdf = Path("test_render.pdf")
    doc.save(str(test_pdf))
    
    # Re-open and test rendering
    doc = fitz.open(str(test_pdf))
    page = doc[0]
    
    # Method 1: Original method
    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        path1 = Path("test_method1.png")
        pix.save(str(path1))
        print(f"✓ Method 1 (original): {path1.name}")
        print(f"  Colorspace: {pix.colorspace}, n={pix.n if pix.colorspace else 'None'}")
    except Exception as e:
        print(f"❌ Method 1 failed: {e}")
    
    # Method 2: Force RGB
    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False, colorspace=fitz.csRGB)
        path2 = Path("test_method2_rgb.png")
        pix.save(str(path2))
        print(f"✓ Method 2 (force RGB): {path2.name}")
    except Exception as e:
        print(f"❌ Method 2 failed: {e}")
    
    # Method 3: Via PIL
    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        path3 = Path("test_method3_pil.png")
        img.save(path3)
        print(f"✓ Method 3 (via PIL): {path3.name}")
    except Exception as e:
        print(f"❌ Method 3 failed: {e}")
    
    doc.close()
    test_pdf.unlink()
    
    print("="*60)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Diagnose specific file
        diagnose_png(sys.argv[1])
    else:
        print("Usage: python diagnose.py <path_to_png>")
        print("\nOr run test rendering:")
        test_pymupdf_render()
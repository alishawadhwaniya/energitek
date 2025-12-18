"""
Symbol Detection Debugger - Enhanced Version
Visualize what symbols are detected and where
"""

import sys
import os
import base64
import requests
import io
from PIL import Image, ImageDraw, ImageFont
import fitz
import time

ROBOFLOW_API_KEY = "IkWxvblb45hY3NrtrvpS"
ROBOFLOW_MODEL = "network-map-symbols/2"
CONFIDENCE = 0.20

def pdf_to_image(pdf_path, page_num=0, dpi=150):
    """Convert PDF page to image - using lower DPI to avoid huge images"""
    print(f"  Converting at {dpi} DPI...")
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img

def resize_for_api(image, max_dimension=1920):
    """Resize image if too large for API"""
    width, height = image.size
    
    if width > max_dimension or height > max_dimension:
        print(f"  Resizing from {width}x{height}...", end=" ")
        
        if width > height:
            new_width = max_dimension
            new_height = int(height * (max_dimension / width))
        else:
            new_height = max_dimension
            new_width = int(width * (max_dimension / height))
        
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        print(f"to {new_width}x{new_height}")
    
    return image

def detect_symbols(image, verbose=True):
    """Detect symbols with Roboflow"""
    try:
        # Resize if needed
        original_size = image.size
        image_for_api = resize_for_api(image.copy(), max_dimension=1920)
        
        if verbose:
            print(f"  Sending {image_for_api.size[0]}x{image_for_api.size[1]} image to API...")
        
        # Convert to base64
        buffered = io.BytesIO()
        image_for_api.save(buffered, format="JPEG", quality=85)
        img_size_mb = len(buffered.getvalue()) / (1024 * 1024)
        
        if verbose:
            print(f"  Image size: {img_size_mb:.2f} MB")
        
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        # Call API
        url = f"https://detect.roboflow.com/{ROBOFLOW_MODEL}?api_key={ROBOFLOW_API_KEY}&confidence={CONFIDENCE}"
        
        if verbose:
            print(f"  Calling Roboflow API...")
        
        start_time = time.time()
        response = requests.post(
            url, 
            data=img_base64,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=60  # Increased timeout
        )
        elapsed = time.time() - start_time
        
        if verbose:
            print(f"  Response received in {elapsed:.2f}s (Status: {response.status_code})")
        
        if response.status_code == 200:
            result = response.json()
            
            # Scale coordinates back to original size if we resized
            if image_for_api.size != original_size:
                scale_x = original_size[0] / image_for_api.size[0]
                scale_y = original_size[1] / image_for_api.size[1]
                
                for pred in result.get('predictions', []):
                    pred['x'] *= scale_x
                    pred['y'] *= scale_y
                    pred['width'] *= scale_x
                    pred['height'] *= scale_y
            
            return result
        else:
            print(f"\n✗ API Error {response.status_code}: {response.text}")
            return None
            
    except requests.exceptions.Timeout:
        print("\n✗ Error: Request timed out. Image may be too large.")
        return None
    except requests.exceptions.RequestException as e:
        print(f"\n✗ Network error: {e}")
        return None
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

def visualize_detections(image, detections, output_path):
    """Draw bounding boxes on image"""
    draw = ImageDraw.Draw(image)
    
    # Try to load a font
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", 24)
            small_font = ImageFont.truetype("arial.ttf", 18)
        except:
            font = ImageFont.load_default()
            small_font = ImageFont.load_default()
    
    # Color mapping
    colors = {
        'amplifier': (255, 0, 0),      # Red
        'tap': (0, 255, 0),            # Green
        'equalizer': (0, 0, 255),      # Blue
        'node': (255, 255, 0),         # Yellow
        'splitter': (255, 0, 255),     # Magenta
        'power': (0, 255, 255),        # Cyan
        'terminator': (255, 128, 0),   # Orange
        'booster': (128, 0, 255),      # Purple
    }
    
    predictions = detections.get('predictions', [])
    
    for idx, pred in enumerate(predictions):
        class_name = pred['class'].lower()
        confidence = pred['confidence']
        
        # Get color
        color = (255, 128, 0)  # Default orange
        for key, col in colors.items():
            if key in class_name:
                color = col
                break
        
        # Calculate bbox
        x = pred['x'] - pred['width'] / 2
        y = pred['y'] - pred['height'] / 2
        x2 = x + pred['width']
        y2 = y + pred['height']
        
        # Draw box
        draw.rectangle([x, y, x2, y2], outline=color, width=4)
        
        # Draw center point
        center_x = pred['x']
        center_y = pred['y']
        draw.ellipse([center_x-5, center_y-5, center_x+5, center_y+5], fill=color)
        
        # Draw label
        label = f"{class_name[:15]} {confidence:.2f}"
        
        # Calculate text size
        bbox = draw.textbbox((0, 0), label, font=small_font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        # Draw background
        draw.rectangle([x, y-text_height-8, x+text_width+10, y], fill=color)
        draw.text((x+5, y-text_height-5), label, fill=(255, 255, 255), font=small_font)
        
        # Draw index
        draw.text((center_x+10, center_y), f"#{idx+1}", fill=color, font=small_font)
    
    # Resize for saving if too large
    if image.width > 4000 or image.height > 4000:
        print(f"  Resizing output image for saving...")
        max_dim = 4000
        if image.width > image.height:
            new_width = max_dim
            new_height = int(image.height * (max_dim / image.width))
        else:
            new_height = max_dim
            new_width = int(image.width * (max_dim / image.height))
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    image.save(output_path, quality=90)
    print(f"✓ Saved visualization to: {output_path}")
    print(f"  Output image size: {image.size}")

def test_api_connection():
    """Test if we can connect to Roboflow API"""
    print("\nTesting API connection...")
    try:
        # Create a small test image
        test_img = Image.new('RGB', (100, 100), color='white')
        buffered = io.BytesIO()
        test_img.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        url = f"https://detect.roboflow.com/{ROBOFLOW_MODEL}?api_key={ROBOFLOW_API_KEY}"
        response = requests.post(
            url,
            data=img_base64,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=10
        )
        
        if response.status_code == 200:
            print("✓ API connection successful")
            result = response.json()
            print(f"  Model: {result.get('model', 'unknown')}")
            print(f"  Predictions: {len(result.get('predictions', []))}")
            return True
        else:
            print(f"✗ API returned status {response.status_code}")
            print(f"  Response: {response.text[:200]}")
            return False
            
    except Exception as e:
        print(f"✗ Connection test failed: {e}")
        return False

def main():
    if len(sys.argv) < 2:
        print("Usage: python debug_detection.py <pdf_file> [dpi]")
        print("\nThis will show you what symbols Roboflow detects")
        print("\nExamples:")
        print("  python debug_detection.py before.pdf")
        print("  python debug_detection.py before.pdf 200")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    dpi = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    
    if not os.path.exists(pdf_path):
        print(f"Error: File not found: {pdf_path}")
        sys.exit(1)
    
    print("=" * 70)
    print("SYMBOL DETECTION DEBUGGER")
    print("=" * 70)
    
    # Test API first
    if not test_api_connection():
        print("\n⚠ API connection test failed. Check your API key and internet connection.")
        print("Continuing anyway...\n")
    
    print(f"\nProcessing: {pdf_path}")
    print("Converting PDF to image...")
    image = pdf_to_image(pdf_path, page_num=0, dpi=dpi)
    print(f"✓ Loaded image: {image.size[0]}x{image.size[1]} pixels")
    
    print("\nDetecting symbols with Roboflow...")
    result = detect_symbols(image, verbose=True)
    
    if result:
        predictions = result.get('predictions', [])
        print(f"\n" + "=" * 70)
        print(f"✓ Detected {len(predictions)} symbols")
        print("=" * 70)
        
        if len(predictions) == 0:
            print("\n⚠ No symbols detected!")
            print("\nPossible reasons:")
            print("  1. Roboflow model not trained on your symbol types")
            print("  2. Confidence threshold too high (currently {:.2f})".format(CONFIDENCE))
            print("  3. Image resolution too low/high")
            print("  4. Symbols too small in the image")
            print("\nTry:")
            print("  - Lower confidence: Edit CONFIDENCE in script")
            print("  - Different DPI: python debug_detection.py before.pdf 200")
            print("  - Check your Roboflow model is trained correctly")
        else:
            # Group by class
            by_class = {}
            for pred in predictions:
                class_name = pred['class']
                if class_name not in by_class:
                    by_class[class_name] = []
                by_class[class_name].append(pred['confidence'])
            
            print("\nDetections by class:")
            for class_name in sorted(by_class.keys()):
                confidences = by_class[class_name]
                avg_conf = sum(confidences) / len(confidences)
                min_conf = min(confidences)
                max_conf = max(confidences)
                print(f"  {class_name:20s}: {len(confidences):3d} detections")
                print(f"    └─ confidence: avg={avg_conf:.2f}, min={min_conf:.2f}, max={max_conf:.2f}")
            
            # Visualize
            print("\nGenerating visualization...")
            output_path = pdf_path.replace('.pdf', '_detections.png')
            visualize_detections(image.copy(), result, output_path)
            
            print(f"\n{'=' * 70}")
            print(f"✓ SUCCESS")
            print(f"{'=' * 70}")
            print(f"\nOpen this file to see detected symbols:")
            print(f"  {output_path}")
            print(f"\nEach symbol has:")
            print(f"  - Colored bounding box")
            print(f"  - Label with class name and confidence")
            print(f"  - Center point marked")
            print(f"  - Index number")
        
    else:
        print("\n" + "=" * 70)
        print("✗ DETECTION FAILED")
        print("=" * 70)
        print("\nTroubleshooting:")
        print("  1. Check internet connection")
        print("  2. Verify Roboflow API key is correct")
        print("  3. Ensure model 'network-map-symbols/2' exists in your Roboflow workspace")
        print("  4. Try with lower DPI: python debug_detection.py before.pdf 100")
        print("  5. Check Roboflow dashboard for API usage limits")

if __name__ == "__main__":
    main()
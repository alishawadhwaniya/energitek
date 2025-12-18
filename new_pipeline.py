#!/usr/bin/env python3
"""
Network Map Comparison & Annotation Pipeline (backend only)

Save as: pipeline.py

Requirements:
  pip install Pillow pymupdf opencv-python-headless numpy requests pytesseract easyocr
  (pytesseract requires tesseract binary installed on system; easyocr is optional)
  
Files you provided (examples used during development):
  - after.pdf:  :contentReference[oaicite:4]{index=4}
  - before.pdf: :contentReference[oaicite:5]{index=5}
  - dummy_befoer.pdf: :contentReference[oaicite:6]{index=6}
  - dummy_after.pdf:  :contentReference[oaicite:7]{index=7}

Usage:
  python pipeline.py before.pdf after.pdf annotated_output.pdf
"""

import os
import io
import re
import sys
import math
import json
import base64
import requests
from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple, Optional
from collections import defaultdict
import time
import traceback
import urllib.parse
from PIL import Image
import fitz  # PyMuPDF
import numpy as np
import cv2

# -----------------------
# Configuration
# -----------------------
ROBOFLOW_API_KEY = "IkWxvblb45hY3NrtrvpS"  # replace if needed
ROBOFLOW_MODEL = "network-map-symbols/2"
ROBOFLOW_API_URL = f"https://detect.roboflow.com/{ROBOFLOW_MODEL}"
CONFIDENCE_THRESHOLD = 0.25
MAX_IMAGE_DIMENSION = 4096

# symbol mapping (variants -> canonical)
SYMBOL_MAPPINGS = {
    'amplifier': ['amplifier', 'amp', 'booster', 'line_extender', 'dual_amplifier'],
    'tap': ['tap', '2port', '4port', '8port', 'circle', 'square', 'hexagon'],
    'equalizer': ['equalizer', 'eq', 'eqz'],
    'node': ['node', '2x2', '4x4', '3x3', '1x4'],
    'splitter': ['splitter', '2way', '3way', 'two_way_splitter'],
    'power_supply': ['power', 'ps', 'power_supply', '60v', '90v'],
    'terminator': ['terminator', 'term'],
    'splice_block': ['splice', 'splice_block'],
    'dc_power': ['dc8', 'dc12', 'dc16', 'dc']
}

# -----------------------
# Data models
# -----------------------
@dataclass
class BoundingBox:
    x: float
    y: float
    width: float
    height: float

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    @property
    def x1(self): return self.x
    @property
    def y1(self): return self.y
    @property
    def x2(self): return self.x + self.width
    @property
    def y2(self): return self.y + self.height

    def scale(self, factor: float) -> 'BoundingBox':
        return BoundingBox(self.x * factor, self.y * factor, self.width * factor, self.height * factor)

@dataclass
class DetectedSymbol:
    symbol_type: str
    confidence: float
    bbox: BoundingBox
    value: Optional[str] = None
    shape: Optional[str] = None
    model_name: Optional[str] = None
    voltage: Optional[float] = None
    current: Optional[float] = None
    is_eol: bool = False

@dataclass
class SymbolChange:
    symbol_type: str
    before_symbol: Optional[DetectedSymbol]
    after_symbol: Optional[DetectedSymbol]
    change_type: str
    callout_text: str
    location: Tuple[float, float]

# -----------------------
# Utilities
# -----------------------
def resize_image_for_api(image: Image.Image, max_dim: int = MAX_IMAGE_DIMENSION) -> Tuple[Image.Image, float]:
    w, h = image.size
    if w <= max_dim and h <= max_dim:
        return image, 1.0
    scale = min(max_dim / w, max_dim / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    print(f"    Resized image {w}x{h} -> {new_w}x{new_h}, scale={scale:.4f}")
    return resized, scale

def normalize_class_name(class_name: str) -> str:
    s = class_name.lower().strip()
    for std, variants in SYMBOL_MAPPINGS.items():
        for v in variants:
            if v in s:
                return std
    return 'unknown'

# -----------------------
# Roboflow detector (binary POST)
# -----------------------
class SymbolDetector:
    def __init__(self, api_key: str = ROBOFLOW_API_KEY, api_url: str = ROBOFLOW_API_URL):
        self.api_key = api_key
        self.api_url = api_url

    def detect_with_roboflow(self, image: Image.Image) -> List[DetectedSymbol]:
        """
        Robust Roboflow detection with retries and multiple encodings.
        Returns list of DetectedSymbol (may be empty on persistent failure).
        """
        max_attempts = 3
        # Start with reasonable reductions to be safe
        trial_qualities = [90, 80, 70]
        trial_dims = [4096, 3000, 2000]  # progressively smaller max dims

        symbols = []
        last_exception = None

        for attempt in range(max_attempts):
            quality = trial_qualities[min(attempt, len(trial_qualities)-1)]
            max_dim = trial_dims[min(attempt, len(trial_dims)-1)]

            try:
                # Resize safely
                resized, scale = resize_image_for_api(image, max_dim)

                # Try binary POST first (recommended)
                buf = io.BytesIO()
                resized.save(buf, format="JPEG", quality=quality)
                body = buf.getvalue()

                params = {'api_key': self.api_key, 'confidence': str(CONFIDENCE_THRESHOLD)}
                url = self.api_url  # e.g. https://detect.roboflow.com/model/version
                headers = {'Content-Type': 'application/octet-stream'}

                print(f"    Roboflow attempt #{attempt+1} (binary) - dims {resized.size}, q={quality}, bytes={len(body)}")
                resp = requests.post(url, params=params, data=body, headers=headers, timeout=30)

                print(f"    Response status: {resp.status_code}")
                if resp.status_code == 200:
                    j = resp.json()
                    for pred in j.get('predictions', []):
                        conf = float(pred.get('confidence', 0))
                        if conf < CONFIDENCE_THRESHOLD:
                            continue
                        # Roboflow returns center x,y,width,height in resized coords
                        x = pred['x'] - pred['width'] / 2.0
                        y = pred['y'] - pred['height'] / 2.0
                        w = pred['width']
                        h = pred['height']
                        bbox = BoundingBox(x, y, w, h).scale(1.0 / scale)
                        stype = normalize_class_name(pred.get('class', 'unknown'))
                        symbols.append(DetectedSymbol(symbol_type=stype, confidence=conf, bbox=bbox))
                    return symbols
                else:
                    # Debug info
                    body_text = resp.text[:1000] if resp.text else "<no body>"
                    print(f"    Roboflow returned {resp.status_code}: {body_text}")
                    # if it's a 5xx, we'll retry after a backoff; for 4xx likely a credentials/usage issue
                    if 400 <= resp.status_code < 500:
                        # Client error: show message and don't try binary->base64 in same attempt, but continue attempts for different sizes
                        print("    Client error (4xx). Verify API key, model name, and permissions in Roboflow dashboard.")
                    # fall through to try base64 in the same attempt below
            except Exception as e:
                last_exception = e
                print(f"    Exception during binary POST: {e}")
                traceback.print_exc()

            # If binary failed, try base64-encoded body (mimic your working curl)
            try:
                print(f"    Attempting base64 POST (attempt #{attempt+1})")
                buf2 = io.BytesIO()
                # reuse the resized from above (or re-create)
                resized.save(buf2, format="JPEG", quality=quality)
                b64 = base64.b64encode(buf2.getvalue()).decode('utf-8')
                # Roboflow accepts raw base64 in body when using curl -d @- (no header), but let's set form content-type
                url_b64 = f"{self.api_url}?api_key={urllib.parse.quote_plus(self.api_key)}&confidence={CONFIDENCE_THRESHOLD}"
                headers_b64 = {'Content-Type': 'application/x-www-form-urlencoded'}  # mimic curl -d
                # Some users call it by sending the raw base64 as body, so we do the same:
                resp2 = requests.post(url_b64, data=b64.encode('utf-8'), headers=headers_b64, timeout=30)

                print(f"    Base64 response status: {resp2.status_code}")
                if resp2.status_code == 200:
                    j = resp2.json()
                    for pred in j.get('predictions', []):
                        conf = float(pred.get('confidence', 0))
                        if conf < CONFIDENCE_THRESHOLD:
                            continue
                        x = pred['x'] - pred['width'] / 2.0
                        y = pred['y'] - pred['height'] / 2.0
                        w = pred['width']
                        h = pred['height']
                        bbox = BoundingBox(x, y, w, h).scale(1.0 / scale)
                        stype = normalize_class_name(pred.get('class', 'unknown'))
                        symbols.append(DetectedSymbol(symbol_type=stype, confidence=conf, bbox=bbox))
                    return symbols
                else:
                    print(f"    Base64 POST returned {resp2.status_code}: {resp2.text[:1000]}")
            except Exception as e:
                last_exception = e
                print(f"    Exception during base64 POST: {e}")
                traceback.print_exc()

            # exponential backoff between attempts
            backoff = (2 ** attempt) + (0.5 * attempt)
            print(f"    Waiting {backoff:.1f}s before next attempt...")
            time.sleep(backoff)

        # final fallback
        print("    Roboflow detection failed after retries. Falling back to template matching.")
        if last_exception:
            print("    Last exception:", last_exception)
        return []

    def detect_with_template_matching(self, image: Image.Image) -> List[DetectedSymbol]:
        # Simple Hough circle fallback for taps (circles)
        try:
            cv_img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
            gray = cv2.medianBlur(gray, 5)
            circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20,
                                       param1=50, param2=30, minRadius=6, maxRadius=80)
            found = []
            if circles is not None:
                circles = np.round(circles[0, :]).astype("int")
                for (x, y, r) in circles:
                    bbox = BoundingBox(x - r, y - r, 2*r, 2*r)
                    found.append(DetectedSymbol(symbol_type='tap', confidence=0.6, bbox=bbox, shape='circle'))
            return found
        except Exception as e:
            print("    Template matching error:", e)
            return []

# -----------------------
# OCR/Extraction
# -----------------------
class TextExtractor:
    @staticmethod
    def crop_for_bbox(image: Image.Image, bbox: BoundingBox, padding: int = 6) -> Image.Image:
        x1 = max(0, int(bbox.x1 - padding))
        y1 = max(0, int(bbox.y1 - padding))
        x2 = min(image.width, int(bbox.x2 + padding))
        y2 = min(image.height, int(bbox.y2 + padding))
        return image.crop((x1, y1, x2, y2))
    @staticmethod
    def extract_text(image: Image.Image, bbox: BoundingBox) -> str:
        crop = TextExtractor.crop_for_bbox(image, bbox, padding=8)
        # try pytesseract
        try:
            import pytesseract
            txt = pytesseract.image_to_string(crop, config='--psm 6')
            return txt.strip()
        except Exception:
            pass
        # fallback to easyocr
        try:
            import easyocr
            reader = easyocr.Reader(['en'], gpu=False)
            res = reader.readtext(np.array(crop))
            txt = " ".join([r[1] for r in res])
            return txt.strip()
        except Exception:
            return ""

    @staticmethod
    def extract_tap_value(text: str) -> Optional[str]:
        if not text:
            return None
        # common tap numbers (can be extended)
        candidates = re.findall(r'\b\d+\b', text)
        return candidates[0] if candidates else None

    @staticmethod
    def determine_tap_shape(bbox: BoundingBox) -> str:
        if bbox.height == 0:
            return "unknown"
        ar = bbox.width / bbox.height
        if 0.85 <= ar <= 1.15:
            return "circle"
        elif 1.15 < ar <= 1.6:
            return "square"
        else:
            return "hexagon"

    @staticmethod
    def extract_voltage(text: str) -> Optional[float]:
        m = re.search(r'(\d+)\s*V', text, re.IGNORECASE)
        if m:
            return float(m.group(1))
        return None
    @staticmethod
    def extract_current(text: str) -> Optional[float]:
        m = re.search(r'(\d+\.?\d*)\s*A', text, re.IGNORECASE)
        if m:
            return float(m.group(1))
        return None

def enhance_symbols(symbols: List[DetectedSymbol], image: Image.Image) -> List[DetectedSymbol]:
    enhanced = []
    for s in symbols:
        txt = TextExtractor.extract_text(image, s.bbox)
        if 'tap' in s.symbol_type:
            s.value = TextExtractor.extract_tap_value(txt)
            s.shape = TextExtractor.determine_tap_shape(s.bbox)
        elif 'splitter' in s.symbol_type:
            s.value = TextExtractor.extract_tap_value(txt)
        elif 'node' in s.symbol_type:
            low = txt.lower()
            if '4x4' in low or '4 x 4' in low:
                s.value = '4x4'
            elif '3x3' in low:
                s.value = '3x3'
            elif '1x4' in low:
                s.value = '1x4'
            else:
                s.value = s.value or '2x2'
        elif 'power' in s.symbol_type or 'power_supply' in s.symbol_type:
            s.voltage = TextExtractor.extract_voltage(txt)
            s.current = TextExtractor.extract_current(txt)
            if s.voltage is None:
                if '60v' in s.symbol_type: s.voltage = 60.0
                if '90v' in s.symbol_type: s.voltage = 90.0
        enhanced.append(s)
    return enhanced

# -----------------------
# Matching and Callout rules
# -----------------------
def iou(b1: BoundingBox, b2: BoundingBox) -> float:
    x1 = max(b1.x1, b2.x1)
    y1 = max(b1.y1, b2.y1)
    x2 = min(b1.x2, b2.x2)
    y2 = min(b1.y2, b2.y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = b1.width * b1.height
    a2 = b2.width * b2.height
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0

def center_distance(b1: BoundingBox, b2: BoundingBox) -> float:
    c1 = b1.center
    c2 = b2.center
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])

def match_symbols(before: List[DetectedSymbol], after: List[DetectedSymbol],
                  iou_thresh: float = 0.2, dist_thresh: float = 120.0):
    matched = []
    removed = []
    added = list(after)
    for b in before:
        best_idx = -1
        best_score = 0.0
        for idx, a in enumerate(added):
            if b.symbol_type != a.symbol_type:
                continue
            sc = iou(b.bbox, a.bbox)
            dist = center_distance(b.bbox, a.bbox)
            if sc >= iou_thresh or dist < dist_thresh:
                score = sc + 1.0 / (1.0 + dist/100.0)
                if score > best_score:
                    best_score = score
                    best_idx = idx
        if best_idx >= 0:
            matched.append((b, added.pop(best_idx)))
        else:
            removed.append(b)
    return matched, removed, added

def is_end_of_line(sym: DetectedSymbol, all_syms: List[DetectedSymbol]) -> bool:
    cx, cy = sym.bbox.center
    for other in all_syms:
        if other is sym:
            continue
        ox, oy = other.bbox.center
        if ox > cx + 30 and abs(oy - cy) < 60:
            return False
    return True

def apply_callout_rules(before_symbols: List[DetectedSymbol], after_symbols: List[DetectedSymbol]) -> List[SymbolChange]:
    matched, removed, added = match_symbols(before_symbols, after_symbols)
    print(f"    Matched {len(matched)} / Removed {len(removed)} / Added {len(added)}")
    changes: List[SymbolChange] = []

    # Equalizer removed => J (if EOL) or J + ADD SPLICE BLOCK
    for b in removed:
        if 'equalizer' in b.symbol_type:
            eol = is_end_of_line(b, after_symbols)
            if eol:
                changes.append(SymbolChange('equalizer', b, None, 'removed', 'J', b.bbox.center))
            else:
                changes.append(SymbolChange('equalizer', b, None, 'removed', 'J\nADD SPLICE BLOCK', b.bbox.center))

    # Amplifiers in AFTER => A
    for a in after_symbols:
        if 'amplifier' in a.symbol_type:
            changes.append(SymbolChange('amplifier', None, a, 'present', 'A', a.bbox.center))

    # Tap value changes => E
    for b, a in matched:
        if 'tap' in b.symbol_type:
            if b.value and a.value and b.value != a.value:
                changes.append(SymbolChange('tap', b, a, 'modified', 'E', a.bbox.center))

    # Node consolidations => UPGRADE NODE
    for b, a in matched:
        if 'node' in b.symbol_type:
            bval = b.value or '2x2'
            aval = a.value or '2x2'
            if bval in ('3x3', '4x4') and aval in ('1x4', '2x2'):
                changes.append(SymbolChange('node', b, a, 'modified', 'UPGRADE NODE', a.bbox.center))

    # Splitter changes => G
    for b, a in matched:
        if 'splitter' in b.symbol_type:
            if b.value and a.value and b.value != a.value:
                changes.append(SymbolChange('splitter', b, a, 'modified', 'G', a.bbox.center))

    # Power supply upgrades => UPGRADE POWER SUPPLY
    for b, a in matched:
        if 'power' in b.symbol_type or 'power_supply' in b.symbol_type:
            if b.voltage and a.voltage and a.voltage > b.voltage:
                changes.append(SymbolChange('power_supply', b, a, 'upgraded', 'UPGRADE POWER SUPPLY', a.bbox.center))
    # Boosters added => H
    for a in added:
        if 'booster' in a.symbol_type:
            changes.append(SymbolChange('booster', None, a, 'added', 'H', a.bbox.center))

    return changes

# -----------------------
# PDF annotation
# -----------------------
def draw_callout_on_page(page: fitz.Page, change: SymbolChange):
    x, y = change.location
    # colors and sizes tuned to look like your example
    circle_radius = 12
    circle_rect = fitz.Rect(x - circle_radius, y - circle_radius, x + circle_radius, y + circle_radius)
    page.draw_oval(circle_rect, color=(1, 0, 0), width=1.8)

    leader_len = 55
    tx = x + leader_len
    ty = y - 10
    # leader line
    page.draw_line((x + circle_radius, y), (tx - 6, ty), color=(1, 0, 0), width=1.2)
    # text box background
    text_w = max(40, len(change.callout_text) * 6 + 6)
    text_h = 18 + (change.callout_text.count('\n') * 10)
    rect = fitz.Rect(tx - 6, ty - 12, tx - 6 + text_w, ty - 12 + text_h)
    page.draw_rect(rect, color=(1, 0, 0), fill=(1, 1, 0.92), width=1.2)
    # write text
    # fitz's insert_text is simplest; multi-line support achieved via newline splitting
    lines = change.callout_text.split('\n')
    for i, ln in enumerate(lines):
        page.insert_text((tx, ty + i*10), ln, fontsize=9, fontname="helv", color=(0, 0, 0))

def annotate_pdf(after_pdf_path: str, changes: List[SymbolChange], out_path: str):
    doc = fitz.open(after_pdf_path)
    if len(doc) == 0:
        raise RuntimeError("PDF has no pages")
    page = doc[0]
    print(f"    Annotating {len(changes)} callouts on page 1")
    for idx, ch in enumerate(changes):
        try:
            draw_callout_on_page(page, ch)
        except Exception as e:
            print("    Error drawing callout:", e)
    doc.save(out_path, garbage=4, deflate=True)
    doc.close()

# -----------------------
# PDF -> Image
# -----------------------
def pdf_first_page_to_image(pdf_path: str, dpi: int = 150) -> Image.Image:
    doc = fitz.open(pdf_path)
    page = doc[0]
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=mat)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    doc.close()
    return img

# -----------------------
# Pipeline
# -----------------------
class MapComparisonPipeline:
    def __init__(self, dpi: int = 150):
        self.dpi = dpi
        self.detector = SymbolDetector()

    def process(self, before_pdf: str, after_pdf: str, output_pdf: str):
        print("=== MAP COMPARISON PIPELINE ===")
        print("1) Converting PDFs to images (first page)")
        before_img = pdf_first_page_to_image(before_pdf, dpi=self.dpi)
        after_img = pdf_first_page_to_image(after_pdf, dpi=self.dpi)
        print(f"   before image: {before_img.size}, after image: {after_img.size}")

        print("2) Detecting symbols in BEFORE")
        before_symbols = self.detector.detect_with_roboflow(before_img)
        tm = self.detector.detect_with_template_matching(before_img)
        print(f"   roboflow detected: {len(before_symbols)}, template fallback: {len(tm)}")
        before_symbols = enhance_symbols(before_symbols + tm, before_img)

        print("2) Detecting symbols in AFTER")
        after_symbols = self.detector.detect_with_roboflow(after_img)
        tm2 = self.detector.detect_with_template_matching(after_img)
        print(f"   roboflow detected: {len(after_symbols)}, template fallback: {len(tm2)}")
        after_symbols = enhance_symbols(after_symbols + tm2, after_img)

        print("3) Applying callout rules")
        changes = apply_callout_rules(before_symbols, after_symbols)
        print(f"   Generated {len(changes)} callouts")

        print("4) Annotating AFTER PDF")
        annotate_pdf(after_pdf, changes, output_pdf)

        print("5) Summary")
        self.print_report(changes, before_symbols, after_symbols)
        print("Done. Output:", output_pdf)

    def print_report(self, changes, before_symbols, after_symbols):
        print("---- REPORT ----")
        print(f"Before symbols: {len(before_symbols)}")
        print(f"After symbols:  {len(after_symbols)}")
        btypes = defaultdict(int)
        atypes = defaultdict(int)
        for s in before_symbols: btypes[s.symbol_type] += 1
        for s in after_symbols: atypes[s.symbol_type] += 1
        all_types = set(btypes.keys()) | set(atypes.keys())
        for t in sorted(all_types):
            print(f"  {t:15s}: {btypes.get(t,0)} -> {atypes.get(t,0)}")
        print("Callouts:")
        counter = defaultdict(int)
        for c in changes:
            counter[c.callout_text] += 1
        for k in sorted(counter.keys()):
            print(f"  {k:20s}: {counter[k]}")

# -----------------------
# CLI
# -----------------------
def main():
    if len(sys.argv) < 3:
        print("Usage: python pipeline.py before.pdf after.pdf [output.pdf]")
        sys.exit(1)
    before_pdf = sys.argv[1]
    after_pdf = sys.argv[2]
    output_pdf = sys.argv[3] if len(sys.argv) >= 4 else "annotated_output.pdf"
    if not os.path.exists(before_pdf):
        print("Before PDF not found:", before_pdf); sys.exit(1)
    if not os.path.exists(after_pdf):
        print("After PDF not found:", after_pdf); sys.exit(1)

    p = MapComparisonPipeline(dpi=150)
    p.process(before_pdf, after_pdf, output_pdf)

if __name__ == "__main__":
    main()

"""
Symbol Detection Service for Network Map Comparison
Uses Roboflow API for YOLOv11 inference
"""

import requests
import base64
from pathlib import Path
from typing import List, Dict, Tuple
import json
import cv2
import numpy as np
from dataclasses import dataclass, asdict
from enum import Enum
import os

class SymbolType(Enum):
    """Network equipment symbol types"""
    AMPLIFIER_LE = "line_extender"
    AMPLIFIER_DUAL = "dual_amplifier"
    AMPLIFIER_THREE_WAY = "three_way_amplifier"
    BOOSTER = "booster"
    TAP_2PORT = "tap_2port"
    TAP_4PORT = "tap_4port"
    TAP_8PORT = "tap_8port"
    NODE_1X4 = "node_1x4"
    NODE_2X2 = "node_2x2"
    NODE_3X3 = "node_3x3"
    NODE_4X4 = "node_4x4"
    SPLITTER_2WAY = "splitter_2way"
    SPLITTER_3WAY = "splitter_3way"
    POWER_SUPPLY_60V = "power_supply_60v"
    POWER_SUPPLY_90V = "power_supply_90v"
    EQUALIZER = "equalizer"
    SPLICE_BLOCK = "splice_block"
    TERMINATOR = "terminator"
    UNKNOWN = "unknown"

@dataclass
class DetectedSymbol:
    """Represents a detected network equipment symbol"""
    symbol_type: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    center: Tuple[float, float]
    area: float
    associated_text: List[Dict] = None
    equipment_value: str = None
    
    def to_dict(self):
        return {
            "symbol_type": self.symbol_type,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "center": self.center,
            "area": self.area,
            "associated_text": self.associated_text or [],
            "equipment_value": self.equipment_value
        }

class RoboflowSymbolDetector:
    """Roboflow API-based symbol detection service"""
    
    def __init__(self, api_key: str, model_id: str = "network-map-symbols/2", conf_threshold: float = 0.25):
        """
        Initialize detector
        
        Args:
            api_key: Roboflow API key
            model_id: Model identifier (project/version)
            conf_threshold: Confidence threshold for detections
        """
        self.api_key = api_key
        self.model_id = model_id
        self.conf_threshold = conf_threshold
        self.api_url = f"https://detect.roboflow.com/{model_id}"
        
    def _encode_image(self, image_path: str) -> str:
        """Encode image to base64"""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def detect(self, image_path: str) -> List[DetectedSymbol]:
        """
        Run detection on an image using Roboflow API
        
        Args:
            image_path: Path to input image (PNG from PDF conversion)
            
        Returns:
            List of detected symbols
        """
        # Encode image
        encoded_image = self._encode_image(image_path)
        
        # Make API request
        response = requests.post(
            f"{self.api_url}?api_key={self.api_key}&confidence={int(self.conf_threshold * 100)}",
            data=encoded_image,
            headers={
                "Content-Type": "application/x-www-form-urlencoded"
            }
        )
        
        if response.status_code != 200:
            raise Exception(f"Roboflow API error: {response.status_code} - {response.text}")
        
        result = response.json()
        
        # Parse predictions
        detected_symbols = []
        
        for prediction in result.get('predictions', []):
            # Extract bounding box
            x_center = prediction['x']
            y_center = prediction['y']
            width = prediction['width']
            height = prediction['height']
            
            # Convert to x1, y1, x2, y2 format
            x1 = x_center - width / 2
            y1 = y_center - height / 2
            x2 = x_center + width / 2
            y2 = y_center + height / 2
            
            # Get confidence and class
            confidence = prediction['confidence']
            class_name = prediction['class']
            
            # Calculate area
            area = width * height
            
            symbol = DetectedSymbol(
                symbol_type=class_name,
                confidence=float(confidence),
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                center=(float(x_center), float(y_center)),
                area=float(area)
            )
            
            detected_symbols.append(symbol)
        
        return detected_symbols
    
    def associate_text_with_symbols(
        self, 
        symbols: List[DetectedSymbol], 
        text_blocks: List[Dict],
        proximity_threshold: float = 100.0
    ) -> List[DetectedSymbol]:
        """
        Associate text blocks with nearby symbols
        
        Args:
            symbols: List of detected symbols
            text_blocks: Text blocks from OCR
            proximity_threshold: Max distance to associate text with symbol
            
        Returns:
            Symbols with associated text
        """
        for symbol in symbols:
            nearby_text = []
            
            for text_block in text_blocks:
                # Calculate distance between symbol center and text center
                text_center_x = (text_block['x0'] + text_block['x1']) / 2
                text_center_y = (text_block['y0'] + text_block['y1']) / 2
                
                distance = np.sqrt(
                    (symbol.center[0] - text_center_x) ** 2 + 
                    (symbol.center[1] - text_center_y) ** 2
                )
                
                if distance < proximity_threshold:
                    nearby_text.append({
                        "text": text_block['text'],
                        "distance": float(distance),
                        "confidence": text_block.get('confidence', 1.0)
                    })
            
            # Sort by distance (closest first)
            nearby_text.sort(key=lambda x: x['distance'])
            symbol.associated_text = nearby_text
            
            # Try to extract equipment value
            symbol.equipment_value = self._extract_equipment_value(symbol, nearby_text)
        
        return symbols
    
    def _extract_equipment_value(self, symbol: DetectedSymbol, text_blocks: List[Dict]) -> str:
        """Extract equipment value from associated text"""
        if not text_blocks:
            return None
        
        import re
        
        # For taps, look for numbers (8, 14, 26, etc.)
        if "tap" in symbol.symbol_type.lower():
            for text in text_blocks:
                numbers = re.findall(r'\d+', text['text'])
                if numbers:
                    return numbers[0]
        
        # For power supplies, look for voltage
        if "power" in symbol.symbol_type.lower() or "supply" in symbol.symbol_type.lower():
            for text in text_blocks:
                if 'V' in text['text'] or 'v' in text['text']:
                    return text['text']
        
        # For nodes, return the closest text
        if "node" in symbol.symbol_type.lower():
            return text_blocks[0]['text'] if text_blocks else None
        
        return None
    
    def save_results(self, symbols: List[DetectedSymbol], output_path: str):
        """Save detection results to JSON"""
        output_data = {
            "total_detections": len(symbols),
            "detections_by_type": {},
            "symbols": [s.to_dict() for s in symbols]
        }
        
        # Count by type
        for symbol in symbols:
            symbol_type = symbol.symbol_type
            output_data["detections_by_type"][symbol_type] = \
                output_data["detections_by_type"].get(symbol_type, 0) + 1
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
    
    def visualize_detections(
        self, 
        image_path: str, 
        symbols: List[DetectedSymbol], 
        output_path: str,
        draw_text: bool = True
    ):
        """
        Create visualization of detections
        
        Args:
            image_path: Input image path
            symbols: Detected symbols
            output_path: Where to save visualization
            draw_text: Whether to draw associated text
        """
        img = cv2.imread(image_path)
        
        # Define colors for different symbol types
        colors = {
            "amplifier": (0, 255, 0),
            "tap": (255, 0, 0),
            "node": (0, 0, 255),
            "splitter": (255, 255, 0),
            "power": (255, 0, 255),
            "supply": (255, 0, 255),
            "equalizer": (0, 165, 255),
            "booster": (0, 255, 255),
            "default": (255, 255, 255)
        }
        
        for symbol in symbols:
            # Determine color based on symbol type
            color = colors.get("default")
            for key in colors.keys():
                if key in symbol.symbol_type.lower():
                    color = colors[key]
                    break
            
            # Draw bounding box
            x1, y1, x2, y2 = [int(v) for v in symbol.bbox]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{symbol.symbol_type}: {symbol.confidence:.2f}"
            if symbol.equipment_value:
                label += f" [{symbol.equipment_value}]"
            
            # Add background for text
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
            cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            # Draw center point
            center = (int(symbol.center[0]), int(symbol.center[1]))
            cv2.circle(img, center, 3, color, -1)
        
        cv2.imwrite(output_path, img)

def process_pdf_page_with_detection(
    image_path: str,
    text_json_path: str,
    roboflow_api_key: str,
    output_dir: str,
    model_id: str = "network-map-symbols/2",
    conf_threshold: float = 0.25
) -> Dict:
    """
    Complete processing pipeline for a single PDF page
    
    Args:
        image_path: Path to rendered PNG
        text_json_path: Path to text extraction JSON
        roboflow_api_key: Roboflow API key
        output_dir: Where to save results
        model_id: Roboflow model identifier
        conf_threshold: Confidence threshold
        
    Returns:
        Processing results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize detector
    detector = RoboflowSymbolDetector(
        api_key=roboflow_api_key,
        model_id=model_id,
        conf_threshold=conf_threshold
    )
    
    # Run detection
    print(f"Running detection on {image_path}...")
    symbols = detector.detect(image_path)
    print(f"  Found {len(symbols)} symbols")
    
    # Load text blocks
    with open(text_json_path, 'r') as f:
        text_data = json.load(f)
    text_blocks = text_data.get('text_blocks', [])
    
    # Associate text with symbols
    print(f"  Associating text with symbols...")
    symbols = detector.associate_text_with_symbols(symbols, text_blocks)
    
    # Save results
    results_path = output_dir / "detections.json"
    detector.save_results(symbols, str(results_path))
    print(f"  Saved results to {results_path}")
    
    # Create visualization
    viz_path = output_dir / "detections_visualized.png"
    detector.visualize_detections(image_path, symbols, str(viz_path))
    print(f"  Saved visualization to {viz_path}")
    
    return {
        "total_symbols": len(symbols),
        "results_path": str(results_path),
        "visualization_path": str(viz_path),
        "symbols": [s.to_dict() for s in symbols]
    }

# Example usage
if __name__ == "__main__":
    # Set your Roboflow API key
    ROBOFLOW_API_KEY = "IkWxvblb45hY3NrtrvpS"
    
    # Test on a single page
    result = process_pdf_page_with_detection(
        image_path="./preview_results/preview_123/before/document_01_page_1.png",
        text_json_path="./preview_results/preview_123/before/document_01_page_1.text.json",
        roboflow_api_key=ROBOFLOW_API_KEY,
        output_dir="./detection_results/test_001"
    )
    
    print(f"\nDetection complete!")
    print(f"Total symbols: {result['total_symbols']}")
    print(f"Results: {result['results_path']}")
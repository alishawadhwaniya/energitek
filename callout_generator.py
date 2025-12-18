"""
Generate professional callouts on PDF based on detected changes
Matches the style from your sample after_coax.pdf with dashed lines
"""

import fitz  # PyMuPDF
from typing import List, Tuple, Dict
from dataclasses import dataclass
import math

@dataclass
class CalloutPosition:
    """Position information for a callout"""
    symbol_center: Tuple[float, float]
    text_position: Tuple[float, float]
    leader_end: Tuple[float, float]
    
class ProfessionalCalloutGenerator:
    """Generate professional callouts matching your sample style"""
    
    def __init__(self, pdf_path: str):
        """Initialize with PDF to annotate"""
        self.doc = fitz.open(pdf_path)
        self.page = self.doc[0]
        self.page_rect = self.page.rect
        
        # Professional styling (matching your sample)
        self.callout_bg_color = (1, 1, 0.7)  # Yellow background
        self.callout_border_color = (0, 0, 0)  # Black border
        self.leader_color = (0, 0, 0)  # Black dashed line
        self.text_color = (0, 0, 0)  # Black text
        self.font_size = 9
        self.leader_width = 1.0
        self.border_width = 1.5
        
        # Placement zones (organize callouts by region)
        self.placement_zones = {
            'top': [],
            'right': [],
            'bottom': [],
            'left': []
        }
        
        # Track used positions
        self.used_positions = []
        self.callout_height = 20
        self.callout_min_width = 60
        
    def _convert_detection_to_pdf_coords(self, det_x: float, det_y: float) -> Tuple[float, float]:
        """
        Convert detection coordinates to PDF coordinates
        Detection is from image rendered at 150 DPI
        PDF uses 72 DPI (points)
        """
        # The detection image was rendered from PDF at 150 DPI
        # So we need to scale back by the ratio: 72/150 = 0.48
        scale_factor = 72.0 / 150.0
        
        pdf_x = det_x * scale_factor
        pdf_y = det_y * scale_factor
        
        # Clamp to page bounds
        pdf_x = max(0, min(pdf_x, self.page_rect.width))
        pdf_y = max(0, min(pdf_y, self.page_rect.height))
        
        return pdf_x, pdf_y
    
    def _get_best_placement_zone(self, symbol_x: float, symbol_y: float) -> str:
        """Determine which zone to place callout in based on symbol position"""
        page_w = self.page_rect.width
        page_h = self.page_rect.height
        
        # Divide page into quadrants
        if symbol_x < page_w / 3:
            if symbol_y < page_h / 2:
                return 'top'
            else:
                return 'left'
        elif symbol_x > 2 * page_w / 3:
            if symbol_y < page_h / 2:
                return 'top'
            else:
                return 'right'
        else:
            if symbol_y < page_h / 3:
                return 'top'
            else:
                return 'bottom'
    
    def _find_callout_position(self, symbol_center: Tuple[float, float], 
                                callout_text: str, zone: str) -> CalloutPosition:
        """Find optimal position in specified zone"""
        sx, sy = symbol_center
        
        # Calculate text box size
        text_width = max(len(callout_text) * 7 + 20, self.callout_min_width)
        text_height = self.callout_height
        
        # Define positions based on zone
        if zone == 'right':
            # Stack callouts on right side
            base_x = self.page_rect.width - text_width - 20
            base_y = 50 + len(self.placement_zones['right']) * (text_height + 5)
            text_pos = (base_x, base_y)
            leader_end = (sx + 15, sy)
            
        elif zone == 'left':
            # Stack on left side
            base_x = 20
            base_y = 50 + len(self.placement_zones['left']) * (text_height + 5)
            text_pos = (base_x, base_y)
            leader_end = (sx - 15, sy)
            
        elif zone == 'top':
            # Stack on top
            base_x = max(20, min(sx - text_width/2, self.page_rect.width - text_width - 20))
            base_y = 20 + len(self.placement_zones['top']) * (text_height + 5)
            text_pos = (base_x, base_y)
            leader_end = (sx, sy - 15)
            
        else:  # bottom
            # Stack on bottom
            base_x = max(20, min(sx - text_width/2, self.page_rect.width - text_width - 20))
            base_y = self.page_rect.height - 100 - len(self.placement_zones['bottom']) * (text_height + 5)
            text_pos = (base_x, base_y)
            leader_end = (sx, sy + 15)
        
        self.placement_zones[zone].append(text_pos)
        
        return CalloutPosition(
            symbol_center=symbol_center,
            text_position=text_pos,
            leader_end=leader_end
        )
    
    def _draw_dashed_leader_line(self, start: Tuple[float, float], end: Tuple[float, float]):
        """Draw dashed leader line (professional style)"""
        shape = self.page.new_shape()
        
        # Draw dashed line
        shape.draw_line(start, end)
        shape.finish(
            color=self.leader_color,
            width=self.leader_width,
            dashes="[3 2] 0"  # Dashed pattern: 3pt dash, 2pt gap
        )
        
        # Draw small circle at target point
        shape.draw_circle(end, 4)
        shape.finish(
            color=self.leader_color,
            fill=self.callout_bg_color,
            width=1
        )
        
        shape.commit()
    
    def _draw_professional_callout_box(self, position: Tuple[float, float], text: str):
        """Draw professional callout box with border"""
        x, y = position
        
        # Calculate text size
        text_width = max(len(text) * 7 + 20, self.callout_min_width)
        text_height = self.callout_height
        
        # Create rectangle
        rect = fitz.Rect(x, y, x + text_width, y + text_height)
        shape = self.page.new_shape()
        
        # Draw filled rectangle with thick border
        shape.draw_rect(rect)
        shape.finish(
            color=self.callout_border_color,
            fill=self.callout_bg_color,
            width=self.border_width
        )
        shape.commit()
        
        # Draw text (centered)
        # Use standard font (PyMuPDF standard fonts: helv, tiro, cour, symb, zadb)
        try:
            tw = fitz.get_text_length(text, fontname="helv", fontsize=self.font_size)
        except:
            tw = len(text) * self.font_size * 0.6
        
        text_point = fitz.Point(x + (text_width - tw)/2, y + text_height/2 + 3)
        
        self.page.insert_text(
            text_point,
            text,
            fontsize=self.font_size,
            color=self.text_color,
            fontname="helv"  # Helvetica font
        )
    
    def add_callout(self, symbol_center: Tuple[float, float], callout_text: str):
        """Add a complete professional callout"""
        # Determine best zone
        zone = self._get_best_placement_zone(symbol_center[0], symbol_center[1])
        
        # Find position
        position = self._find_callout_position(symbol_center, callout_text, zone)
        
        # Calculate leader start point (from callout box edge)
        box_x, box_y = position.text_position
        text_width = max(len(callout_text) * 7 + 20, self.callout_min_width)
        text_height = self.callout_height
        
        # Leader starts from center of appropriate box edge
        if zone == 'right':
            leader_start = (box_x, box_y + text_height/2)
        elif zone == 'left':
            leader_start = (box_x + text_width, box_y + text_height/2)
        elif zone == 'top':
            leader_start = (box_x + text_width/2, box_y + text_height)
        else:  # bottom
            leader_start = (box_x + text_width/2, box_y)
        
        # Draw leader line first (so box appears on top)
        self._draw_dashed_leader_line(leader_start, position.leader_end)
        
        # Draw callout box
        self._draw_professional_callout_box(position.text_position, callout_text)
    
    def save(self, output_path: str):
        """Save annotated PDF"""
        self.doc.save(output_path, garbage=4, deflate=True)
        self.doc.close()

def generate_after_pdf_with_callouts(
    original_pdf_path: str,
    changes: List,
    output_path: str,
    debug: bool = True
):
    """
    Generate after PDF with professional callouts
    """
    print(f"  Generating professional callouts on PDF...")
    print(f"  Input PDF: {original_pdf_path}")
    print(f"  Number of changes: {len(changes)}")
    
    if len(changes) == 0:
        print("  ⚠️  No changes detected - check detection confidence threshold")
        # Still save the PDF without callouts
        import shutil
        shutil.copy(original_pdf_path, output_path)
        return
    
    # Initialize generator
    generator = ProfessionalCalloutGenerator(original_pdf_path)
    
    # Group and count callouts
    callout_counter = {}
    
    # Sort changes by type for organized numbering
    changes_by_type = {}
    for change in changes:
        callout_type = change.callout.value
        if callout_type not in changes_by_type:
            changes_by_type[callout_type] = []
        changes_by_type[callout_type].append(change)
    
    # Process each change
    for change in changes:
        # Get symbol location (in detection coordinates)
        det_x, det_y = change.location
        
        # Convert to PDF coordinates
        pdf_x, pdf_y = generator._convert_detection_to_pdf_coords(det_x, det_y)
        
        if debug:
            print(f"  Change at detection coords ({det_x:.1f}, {det_y:.1f}) -> PDF coords ({pdf_x:.1f}, {pdf_y:.1f})")
        
        # Generate callout text
        callout_type = change.callout.value
        callout_counter[callout_type] = callout_counter.get(callout_type, 0) + 1
        callout_num = callout_counter[callout_type]
        
        # Format callout text based on type
        if callout_type in ["J", "A", "E", "G", "H", "B"]:
            callout_text = f"{callout_type}{callout_num}"
        elif callout_type == "ADD_TERM":
            callout_text = "ADD TERM"
        elif callout_type == "REMOVE_TERM":
            callout_text = "REMOVE TERM"
        elif callout_type == "ADD_SPLICE_BLOCK":
            callout_text = "ADD SPLICE"
        elif callout_type == "REMOVE_SPLITTER":
            callout_text = "REMOVE SPLITTER"
        elif callout_type == "UPGRADE_NODE":
            callout_text = "UPGRADE NODE"
        elif callout_type == "UPGRADE_POWER_SUPPLY":
            callout_text = "UPGRADE PS"
        elif callout_type == "ADD_CE":
            if change.equipment_value:
                callout_text = f"ADD CE-{change.equipment_value}"
            else:
                callout_text = "ADD CE"
        else:
            callout_text = callout_type
        
        # Add the callout
        generator.add_callout((pdf_x, pdf_y), callout_text)
        
        if debug:
            print(f"    ✓ Added callout '{callout_text}' at PDF ({pdf_x:.1f}, {pdf_y:.1f})")
    
    # Save
    generator.save(output_path)
    print(f"  ✓ Saved annotated PDF: {output_path}")
    print(f"  Total callouts added: {len(changes)}")
    
    # Print summary
    print(f"\n  📊 Callout Summary:")
    for callout_type, count in sorted(callout_counter.items()):
        print(f"    • {callout_type}: {count}")

if __name__ == "__main__":
    from before_after_comparison import CalloutType, EquipmentChange
    
    # Test with sample data
    test_changes = [
        EquipmentChange(
            change_type="modified",
            equipment_type="amplifier",
            location=(800, 400),  # Detection coordinates
            callout=CalloutType.A,
            notes=["Upgrade amplifier"],
            confidence=0.95
        ),
    ]
    
    generate_after_pdf_with_callouts(
        original_pdf_path="./after.pdf",
        changes=test_changes,
        output_path="./test_output.pdf"
    )
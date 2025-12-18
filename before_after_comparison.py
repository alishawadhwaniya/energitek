"""
Before-After Comparison Engine
Implements callout rules from SOP document
"""

from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from enum import Enum
import numpy as np
from scipy.optimize import linear_sum_assignment
import json

class CalloutType(Enum):
    """Callout types per SOP"""
    J = "J"  # Equalizer removal
    A = "A"  # Amplifier upgrade
    E = "E"  # Tap change
    G = "G"  # Splitter change
    H = "H"  # Booster/Line Extender added
    B = "B"  # Line Extender swap with amplifier
    UPGRADE_NODE = "UPGRADE_NODE"
    UPGRADE_POWER_SUPPLY = "UPGRADE_POWER_SUPPLY"
    ADD_SPLICE_BLOCK = "ADD_SPLICE_BLOCK"
    ADD_TERM = "ADD_TERM"
    REMOVE_TERM = "REMOVE_TERM"
    REMOVE_SPLITTER = "REMOVE_SPLITTER"
    ADD_CE = "ADD_CE"  # For tap with EQZ
    POWER_OVER_80 = "POWER_SUPPLY_OVER_80%"

@dataclass
class EquipmentChange:
    """Represents a detected change between before/after"""
    change_type: str  # "added", "removed", "modified"
    equipment_type: str
    location: Tuple[float, float]
    callout: CalloutType
    notes: List[str]
    before_symbol: Optional[Dict] = None
    after_symbol: Optional[Dict] = None
    confidence: float = 1.0
    
    def to_dict(self):
        return {
            "change_type": self.change_type,
            "equipment_type": self.equipment_type,
            "location": self.location,
            "callout": self.callout.value,
            "notes": self.notes,
            "before_symbol": self.before_symbol,
            "after_symbol": self.after_symbol,
            "confidence": self.confidence
        }

class BeforeAfterComparator:
    """Compare before and after network maps"""
    
    def __init__(self, matching_threshold: float = 50.0):
        """
        Initialize comparator
        
        Args:
            matching_threshold: Max pixel distance to consider symbols as "same location"
        """
        self.matching_threshold = matching_threshold
    
    def match_symbols(
        self, 
        before_symbols: List[Dict], 
        after_symbols: List[Dict]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Match symbols between before/after using Hungarian algorithm
        
        Args:
            before_symbols: Symbols from before PDF
            after_symbols: Symbols from after PDF
            
        Returns:
            Tuple of (matched_pairs, unmatched_before, unmatched_after)
        """
        if not before_symbols or not after_symbols:
            before_indices = list(range(len(before_symbols)))
            after_indices = list(range(len(after_symbols)))
            return [], before_indices, after_indices
        
        # Build cost matrix based on spatial distance
        n_before = len(before_symbols)
        n_after = len(after_symbols)
        cost_matrix = np.zeros((n_before, n_after))
        
        for i, before_sym in enumerate(before_symbols):
            for j, after_sym in enumerate(after_symbols):
                # Calculate Euclidean distance
                dist = np.sqrt(
                    (before_sym['center'][0] - after_sym['center'][0]) ** 2 +
                    (before_sym['center'][1] - after_sym['center'][1]) ** 2
                )
                cost_matrix[i, j] = dist
        
        # Run Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Filter matches by threshold
        matched_pairs = []
        unmatched_before = set(range(n_before))
        unmatched_after = set(range(n_after))
        
        for i, j in zip(row_ind, col_ind):
            if cost_matrix[i, j] < self.matching_threshold:
                matched_pairs.append((i, j))
                unmatched_before.discard(i)
                unmatched_after.discard(j)
        
        return matched_pairs, list(unmatched_before), list(unmatched_after)
    
    def apply_callout_rules(
        self,
        before_symbols: List[Dict],
        after_symbols: List[Dict]
    ) -> List[EquipmentChange]:
        """
        Apply SOP callout rules to detect changes
        
        Returns:
            List of detected changes with callouts
        """
        changes = []
        
        # Match symbols
        matched_pairs, unmatched_before, unmatched_after = self.match_symbols(
            before_symbols, after_symbols
        )
        
        # Process matched pairs (potential modifications)
        for before_idx, after_idx in matched_pairs:
            before_sym = before_symbols[before_idx]
            after_sym = after_symbols[after_idx]
            
            change = self._check_modification(before_sym, after_sym)
            if change:
                changes.append(change)
        
        # Process removed equipment (in before, not in after)
        for before_idx in unmatched_before:
            before_sym = before_symbols[before_idx]
            change = self._check_removal(before_sym)
            if change:
                changes.append(change)
        
        # Process added equipment (in after, not in before)
        for after_idx in unmatched_after:
            after_sym = after_symbols[after_idx]
            change = self._check_addition(after_sym)
            if change:
                changes.append(change)
        
        return changes
    
    def _check_modification(
        self, 
        before_sym: Dict, 
        after_sym: Dict
    ) -> Optional[EquipmentChange]:
        """Check if matched symbols represent a modification"""
        
        before_type = before_sym['symbol_type']
        after_type = after_sym['symbol_type']
        location = after_sym['center']
        
        # Rule: All amplifiers must be upgraded (A callout)
        if 'amplifier' in before_type.lower() and 'amplifier' in after_type.lower():
            return EquipmentChange(
                change_type="modified",
                equipment_type="amplifier",
                location=location,
                callout=CalloutType.A,
                notes=["Upgrade amplifier"],
                before_symbol=before_sym,
                after_symbol=after_sym
            )
        
        # Rule: Tap value or shape changes (E callout)
        if 'tap' in before_type.lower() and 'tap' in after_type.lower():
            before_value = before_sym.get('equipment_value')
            after_value = after_sym.get('equipment_value')
            
            if before_value != after_value or before_type != after_type:
                notes = []
                if before_value and after_value:
                    notes.append(f"Tap changed: {before_value} → {after_value}")
                if before_type != after_type:
                    notes.append(f"Tap type changed: {before_type} → {after_type}")
                
                return EquipmentChange(
                    change_type="modified",
                    equipment_type="tap",
                    location=location,
                    callout=CalloutType.E,
                    notes=notes,
                    before_symbol=before_sym,
                    after_symbol=after_sym
                )
        
        # Rule: Node consolidation (e.g., 4x4 → 2x2)
        if 'node' in before_type.lower() and 'node' in after_type.lower():
            if before_type != after_type:
                return EquipmentChange(
                    change_type="modified",
                    equipment_type="node",
                    location=location,
                    callout=CalloutType.UPGRADE_NODE,
                    notes=[f"Node upgraded: {before_type} → {after_type}"],
                    before_symbol=before_sym,
                    after_symbol=after_sym
                )
        
        # Rule: Splitter value changes (G callout)
        if 'splitter' in before_type.lower() and 'splitter' in after_type.lower():
            before_value = before_sym.get('equipment_value')
            after_value = after_sym.get('equipment_value')
            
            if before_value != after_value:
                return EquipmentChange(
                    change_type="modified",
                    equipment_type="splitter",
                    location=location,
                    callout=CalloutType.G,
                    notes=[f"Splitter changed: {before_value} → {after_value}"],
                    before_symbol=before_sym,
                    after_symbol=after_sym
                )
        
        # Rule: Power supply voltage upgrade
        if 'power_supply' in before_type.lower() and 'power_supply' in after_type.lower():
            if before_type != after_type:
                return EquipmentChange(
                    change_type="modified",
                    equipment_type="power_supply",
                    location=location,
                    callout=CalloutType.UPGRADE_POWER_SUPPLY,
                    notes=[f"Power supply upgraded: {before_type} → {after_type}"],
                    before_symbol=before_sym,
                    after_symbol=after_sym
                )
        
        return None
    
    def _check_removal(self, before_sym: Dict) -> Optional[EquipmentChange]:
        """Check removed equipment"""
        
        symbol_type = before_sym['symbol_type']
        location = before_sym['center']
        
        # Rule: Equalizer removed (J callout + splice block note)
        if 'equalizer' in symbol_type.lower():
            return EquipmentChange(
                change_type="removed",
                equipment_type="equalizer",
                location=location,
                callout=CalloutType.J,
                notes=["Remove equalizer", "ADD SPLICE BLOCK (unless EOL)"],
                before_symbol=before_sym
            )
        
        # Rule: Terminator removed
        if 'terminator' in symbol_type.lower():
            return EquipmentChange(
                change_type="removed",
                equipment_type="terminator",
                location=location,
                callout=CalloutType.REMOVE_TERM,
                notes=["Remove terminator"],
                before_symbol=before_sym
            )
        
        # Rule: Splitter removed
        if 'splitter' in symbol_type.lower():
            return EquipmentChange(
                change_type="removed",
                equipment_type="splitter",
                location=location,
                callout=CalloutType.REMOVE_SPLITTER,
                notes=["Remove splitter"],
                before_symbol=before_sym
            )
        
        return None
    
    def _check_addition(self, after_sym: Dict) -> Optional[EquipmentChange]:
        """Check added equipment"""
        
        symbol_type = after_sym['symbol_type']
        location = after_sym['center']
        
        # Rule: Booster added (H callout)
        if 'booster' in symbol_type.lower():
            return EquipmentChange(
                change_type="added",
                equipment_type="booster",
                location=location,
                callout=CalloutType.H,
                notes=["Add booster"],
                after_symbol=after_sym
            )
        
        # Rule: Line extender added (H callout)
        if 'line_extender' in symbol_type.lower():
            return EquipmentChange(
                change_type="added",
                equipment_type="line_extender",
                location=location,
                callout=CalloutType.H,
                notes=["Add line extender"],
                after_symbol=after_sym
            )
        
        # Rule: Terminator added
        if 'terminator' in symbol_type.lower():
            return EquipmentChange(
                change_type="added",
                equipment_type="terminator",
                location=location,
                callout=CalloutType.ADD_TERM,
                notes=["Add terminator"],
                after_symbol=after_sym
            )
        
        return None
    
    def generate_report(
        self,
        changes: List[EquipmentChange],
        output_path: str
    ):
        """Generate comparison report"""
        
        report = {
            "total_changes": len(changes),
            "changes_by_type": {},
            "changes_by_callout": {},
            "changes": [c.to_dict() for c in changes]
        }
        
        # Count by type
        for change in changes:
            change_type = change.change_type
            report["changes_by_type"][change_type] = \
                report["changes_by_type"].get(change_type, 0) + 1
        
        # Count by callout
        for change in changes:
            callout = change.callout.value
            report["changes_by_callout"][callout] = \
                report["changes_by_callout"].get(callout, 0) + 1
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        return report

def compare_before_after_maps(
    before_detections_path: str,
    after_detections_path: str,
    output_dir: str
) -> Dict:
    """
    Complete before-after comparison pipeline
    
    Args:
        before_detections_path: Path to before detections JSON
        after_detections_path: Path to after detections JSON
        output_dir: Where to save comparison results
        
    Returns:
        Comparison report
    """
    from pathlib import Path
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load detections
    with open(before_detections_path, 'r') as f:
        before_data = json.load(f)
    with open(after_detections_path, 'r') as f:
        after_data = json.load(f)
    
    before_symbols = before_data['symbols']
    after_symbols = after_data['symbols']
    
    print(f"Comparing maps...")
    print(f"  Before: {len(before_symbols)} symbols")
    print(f"  After: {len(after_symbols)} symbols")
    
    # Run comparison
    comparator = BeforeAfterComparator(matching_threshold=50.0)
    changes = comparator.apply_callout_rules(before_symbols, after_symbols)
    
    print(f"  Found {len(changes)} changes")
    
    # Generate report
    report_path = output_dir / "comparison_report.json"
    report = comparator.generate_report(changes, str(report_path))
    print(f"  Report saved to {report_path}")
    
    # Print summary
    print("\nChange Summary:")
    print(f"  Total changes: {report['total_changes']}")
    for change_type, count in report['changes_by_type'].items():
        print(f"    {change_type}: {count}")
    
    print("\nCallout Summary:")
    for callout, count in report['changes_by_callout'].items():
        print(f"    {callout}: {count}")
    
    return report

# Example usage
if __name__ == "__main__":
    report = compare_before_after_maps(
        before_detections_path="./detection_results/before/detections.json",
        after_detections_path="./detection_results/after/detections.json",
        output_dir="./comparison_results/job_001"
    )
"""
Improved comparison rules with fuzzy matching and better detection
"""

from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
import json
from before_after_comparison import CalloutType, EquipmentChange

class ImprovedComparator:
    """Enhanced comparator with fuzzy matching and better rules"""
    
    def __init__(self, matching_threshold: float = 200.0):
        """
        Args:
            matching_threshold: Max pixel distance for matching (increased)
        """
        self.matching_threshold = matching_threshold
        
        # Symbol type aliases (for fuzzy matching)
        self.type_aliases = {
            'amplifier': ['amplifier', 'amp', 'line_extender', 'le', 'dual_amplifier'],
            'tap': ['tap', 'tap_2port', 'tap_4port', 'tap_8port'],
            'node': ['node', 'node_1x4', 'node_2x2', 'node_3x3', 'node_4x4'],
            'splitter': ['splitter', 'splitter_2way', 'splitter_3way'],
            'power_supply': ['power_supply', 'power', 'supply', 'power_supply_60v', 'power_supply_90v'],
        }
    
    def _normalize_symbol_type(self, symbol_type: str) -> str:
        """Normalize symbol type for better matching"""
        symbol_type_lower = symbol_type.lower()
        
        for category, aliases in self.type_aliases.items():
            for alias in aliases:
                if alias in symbol_type_lower:
                    return category
        
        return symbol_type_lower
    
    def match_symbols(
        self, 
        before_symbols: List[Dict], 
        after_symbols: List[Dict]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Match symbols with improved algorithm"""
        
        if not before_symbols or not after_symbols:
            before_indices = list(range(len(before_symbols)))
            after_indices = list(range(len(after_symbols)))
            return [], before_indices, after_indices
        
        n_before = len(before_symbols)
        n_after = len(after_symbols)
        cost_matrix = np.zeros((n_before, n_after))
        
        for i, before_sym in enumerate(before_symbols):
            for j, after_sym in enumerate(after_symbols):
                # Calculate spatial distance
                dist = np.sqrt(
                    (before_sym['center'][0] - after_sym['center'][0]) ** 2 +
                    (before_sym['center'][1] - after_sym['center'][1]) ** 2
                )
                
                # Penalty if types don't match (but still allow matching)
                before_type = self._normalize_symbol_type(before_sym['symbol_type'])
                after_type = self._normalize_symbol_type(after_sym['symbol_type'])
                
                type_penalty = 0 if before_type == after_type else 50
                
                cost_matrix[i, j] = dist + type_penalty
        
        # Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Filter by threshold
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
        """Apply callout rules with improvements"""
        
        changes = []
        
        # Match symbols
        matched_pairs, unmatched_before, unmatched_after = self.match_symbols(
            before_symbols, after_symbols
        )
        
        print(f"\n  🎯 Matching Details:")
        print(f"     Matched pairs: {len(matched_pairs)}")
        print(f"     Unmatched before: {len(unmatched_before)}")
        print(f"     Unmatched after: {len(unmatched_after)}")
        
        # Process matched pairs - check for modifications
        for before_idx, after_idx in matched_pairs:
            before_sym = before_symbols[before_idx]
            after_sym = after_symbols[after_idx]
            
            change = self._check_modification(before_sym, after_sym)
            if change:
                changes.append(change)
                print(f"     ✓ Modified: {before_sym['symbol_type']} -> {after_sym['symbol_type']}")
        
        # Process removed equipment
        for before_idx in unmatched_before:
            before_sym = before_symbols[before_idx]
            change = self._check_removal(before_sym)
            if change:
                changes.append(change)
                print(f"     ✓ Removed: {before_sym['symbol_type']}")
        
        # Process added equipment
        for after_idx in unmatched_after:
            after_sym = after_symbols[after_idx]
            change = self._check_addition(after_sym)
            if change:
                changes.append(change)
                print(f"     ✓ Added: {after_sym['symbol_type']}")
        
        return changes
    
    def _check_modification(
        self, 
        before_sym: Dict, 
        after_sym: Dict
    ) -> Optional[EquipmentChange]:
        """Check modifications with improved logic"""
        
        before_type = before_sym['symbol_type'].lower()
        after_type = after_sym['symbol_type'].lower()
        location = after_sym['center']
        
        # Amplifier upgrade (always)
        if 'amplifier' in before_type or 'amplifier' in after_type:
            return EquipmentChange(
                change_type="modified",
                equipment_type="amplifier",
                location=location,
                callout=CalloutType.A,
                notes=["Upgrade amplifier"],
                before_symbol=before_sym,
                after_symbol=after_sym
            )
        
        # Tap changes
        if 'tap' in before_type or 'tap' in after_type:
            before_value = before_sym.get('equipment_value')
            after_value = after_sym.get('equipment_value')
            
            # Any tap change gets E callout
            if before_value != after_value or before_type != after_type:
                notes = [f"Tap change"]
                if before_value and after_value:
                    notes.append(f"{before_value} → {after_value}")
                
                return EquipmentChange(
                    change_type="modified",
                    equipment_type="tap",
                    location=location,
                    callout=CalloutType.E,
                    notes=notes,
                    before_symbol=before_sym,
                    after_symbol=after_sym
                )
        
        # Node changes
        if 'node' in before_type or 'node' in after_type:
            if before_type != after_type:
                return EquipmentChange(
                    change_type="modified",
                    equipment_type="node",
                    location=location,
                    callout=CalloutType.UPGRADE_NODE,
                    notes=[f"Node upgrade: {before_type} → {after_type}"],
                    before_symbol=before_sym,
                    after_symbol=after_sym
                )
        
        # Splitter changes
        if 'splitter' in before_type or 'splitter' in after_type:
            before_value = before_sym.get('equipment_value')
            after_value = after_sym.get('equipment_value')
            
            if before_value != after_value or before_type != after_type:
                return EquipmentChange(
                    change_type="modified",
                    equipment_type="splitter",
                    location=location,
                    callout=CalloutType.G,
                    notes=[f"Splitter change"],
                    before_symbol=before_sym,
                    after_symbol=after_sym
                )
        
        # Power supply voltage upgrade
        if 'power' in before_type or 'supply' in before_type:
            # Check for voltage change (60V -> 90V)
            if '60' in before_type and '90' in after_type:
                return EquipmentChange(
                    change_type="modified",
                    equipment_type="power_supply",
                    location=location,
                    callout=CalloutType.UPGRADE_POWER_SUPPLY,
                    notes=["Power supply voltage upgrade"],
                    before_symbol=before_sym,
                    after_symbol=after_sym
                )
        
        return None
    
    def _check_removal(self, before_sym: Dict) -> Optional[EquipmentChange]:
        """Check removed equipment"""
        
        symbol_type = before_sym['symbol_type'].lower()
        location = before_sym['center']
        
        # Equalizer removed
        if 'equalizer' in symbol_type or 'eqz' in symbol_type:
            return EquipmentChange(
                change_type="removed",
                equipment_type="equalizer",
                location=location,
                callout=CalloutType.J,
                notes=["Remove equalizer", "ADD SPLICE BLOCK"],
                before_symbol=before_sym
            )
        
        # Terminator removed
        if 'terminator' in symbol_type or 'term' in symbol_type:
            return EquipmentChange(
                change_type="removed",
                equipment_type="terminator",
                location=location,
                callout=CalloutType.REMOVE_TERM,
                notes=["Remove terminator"],
                before_symbol=before_sym
            )
        
        # Splitter removed
        if 'splitter' in symbol_type:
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
        
        symbol_type = after_sym['symbol_type'].lower()
        location = after_sym['center']
        
        # Booster or Line Extender added
        if 'booster' in symbol_type or 'line_extender' in symbol_type:
            return EquipmentChange(
                change_type="added",
                equipment_type="booster" if 'booster' in symbol_type else "line_extender",
                location=location,
                callout=CalloutType.H,
                notes=["Add booster/LE"],
                after_symbol=after_sym
            )
        
        # Terminator added
        if 'terminator' in symbol_type or 'term' in symbol_type:
            return EquipmentChange(
                change_type="added",
                equipment_type="terminator",
                location=location,
                callout=CalloutType.ADD_TERM,
                notes=["Add terminator"],
                after_symbol=after_sym
            )
        
        return None
    
    def generate_report(self, changes: List[EquipmentChange], output_path: str):
        """Generate report"""
        report = {
            "total_changes": len(changes),
            "changes_by_type": {},
            "changes_by_callout": {},
            "changes": [c.to_dict() for c in changes]
        }
        
        for change in changes:
            change_type = change.change_type
            report["changes_by_type"][change_type] = \
                report["changes_by_type"].get(change_type, 0) + 1
            
            callout = change.callout.value
            report["changes_by_callout"][callout] = \
                report["changes_by_callout"].get(callout, 0) + 1
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        return report

# Test function
if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    # Load test data
    before_json = "./comparison_output/before/detections.json"
    after_json = "./comparison_output/after/detections.json"
    
    if Path(before_json).exists() and Path(after_json).exists():
        with open(before_json) as f:
            before_data = json.load(f)
        with open(after_json) as f:
            after_data = json.load(f)
        
        comparator = ImprovedComparator(matching_threshold=200.0)
        changes = comparator.apply_callout_rules(
            before_data['symbols'],
            after_data['symbols']
        )
        
        print(f"\nTotal changes: {len(changes)}")
        for change in changes:
            print(f"  - {change.callout.value}: {change.equipment_type}")
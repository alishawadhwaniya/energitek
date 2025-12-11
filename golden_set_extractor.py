"""
Golden Validation Set Extractor (Fixed Version)
Reconstructs remaining region candidates and extracts golden validation set

Since only sampled frames have metadata, this script:
1. Re-analyzes original pages to get all region candidates
2. Excludes already-sampled regions
3. Samples golden set from remaining regions
"""

import json
import logging
import random
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Set
from dataclasses import dataclass, asdict
import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class GoldenSetMetadata:
    """Metadata for golden validation set"""
    golden_set_id: str
    created_at: str
    source_manifest: str
    total_region_candidates: int
    sampled_for_training: int
    remaining_candidates: int
    golden_count: int
    golden_percentage: float
    frames: List[Dict]
    stratum_distribution: Dict[str, int]
    before_after_split: Dict[str, int]
    complexity_stats: Dict[str, float]
    isolation_guarantee: str


class GoldenSetExtractor:
    """
    Extracts golden validation set by reconstructing remaining regions
    """
    
    def __init__(self, 
                 sampling_manifest_path: str,
                 input_dir: str = None,
                 output_dir: str = "./golden_validation_set",
                 golden_percentage: float = 15.0,
                 random_seed: int = 42):
        """
        Args:
            sampling_manifest_path: Path to sampling manifest JSON
            input_dir: Original input directory (preview_results or jobs)
            output_dir: Output directory for golden set
            golden_percentage: Percentage of remaining regions for golden set
            random_seed: Random seed for reproducibility
        """
        self.manifest_path = Path(sampling_manifest_path)
        self.output_dir = Path(output_dir)
        self.golden_percentage = golden_percentage
        
        # Load manifest to get input_dir
        with open(self.manifest_path, 'r') as f:
            self.manifest = json.load(f)
        
        # Get input_dir from manifest or parameter
        if input_dir is None:
            # Try to extract from first frame's provenance
            first_frame = self.manifest['frames'][0]
            if 'provenance' in first_frame:
                if 'preview_dir' in first_frame['provenance']:
                    # Preview structure
                    preview_dir = Path(first_frame['provenance']['preview_dir'])
                    self.input_dir = preview_dir.parent
                elif 'job_dir' in first_frame['provenance']:
                    # Jobs structure
                    job_dir = Path(first_frame['provenance']['job_dir'])
                    self.input_dir = job_dir.parent
                else:
                    raise ValueError("Cannot determine input_dir from manifest")
            else:
                raise ValueError("Please provide input_dir parameter")
        else:
            self.input_dir = Path(input_dir)
        
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        # Create output structure
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "frames").mkdir(exist_ok=True)
        (self.output_dir / "metadata").mkdir(exist_ok=True)
        
        # Get sampled frame IDs
        self.sampled_frame_ids = {f['frame_id'] for f in self.manifest['frames']}
        
        logger.info("Initialized Golden Set Extractor")
        logger.info(f"  Source Manifest: {self.manifest_path}")
        logger.info(f"  Input Dir: {self.input_dir}")
        logger.info(f"  Output Dir: {self.output_dir}")
        logger.info(f"  Golden Percentage: {golden_percentage}%")
    
    def extract_golden_set(self) -> GoldenSetMetadata:
        """
        Extract golden validation set from remaining candidates
        """
        logger.info("\n" + "="*70)
        logger.info("GOLDEN VALIDATION SET EXTRACTION")
        logger.info("="*70)
        
        # Step 1: Understand current state
        logger.info("\nStep 1: Analyzing sampling manifest...")
        total_candidates = self.manifest['total_available_frames']
        sampled_count = self.manifest['actual_sample_count']
        remaining_count = total_candidates - sampled_count
        
        logger.info(f"  Total region candidates: {total_candidates}")
        logger.info(f"  Sampled for training: {sampled_count}")
        logger.info(f"  Remaining candidates: {remaining_count}")
        
        # Step 2: Reconstruct all region candidates from original pages
        logger.info("\nStep 2: Reconstructing all region candidates...")
        logger.info("  (Re-analyzing original pages to find all regions)")
        
        all_region_candidates = self._reconstruct_all_regions()
        
        logger.info(f"  Total regions reconstructed: {len(all_region_candidates)}")
        
        # Step 3: Filter to remaining (not sampled)
        logger.info("\nStep 3: Filtering to remaining regions...")
        remaining_candidates = [
            r for r in all_region_candidates 
            if r['frame_id'] not in self.sampled_frame_ids
        ]
        
        logger.info(f"  Remaining regions (not sampled): {len(remaining_candidates)}")
        
        if len(remaining_candidates) == 0:
            raise ValueError("No remaining candidates found for golden set!")
        
        # Step 4: Calculate golden set size
        golden_count = max(10, int(len(remaining_candidates) * self.golden_percentage / 100))
        golden_count = min(golden_count, len(remaining_candidates))
        
        logger.info(f"\nStep 4: Determining golden set size...")
        logger.info(f"  Target: {golden_count} frames ({self.golden_percentage}% of remaining)")
        
        # Step 5: Stratified sampling
        logger.info("\nStep 5: Stratified sampling from remaining candidates...")
        golden_frames = self._stratified_sample(remaining_candidates, golden_count)
        
        # Step 6: Export
        logger.info("\nStep 6: Exporting golden validation frames...")
        self._export_golden_frames(golden_frames)
        
        # Step 7: Create metadata
        logger.info("\nStep 7: Creating golden set metadata...")
        golden_metadata = self._create_metadata(
            golden_frames,
            total_candidates,
            sampled_count,
            len(remaining_candidates)
        )
        
        # Save metadata
        metadata_path = self.output_dir / "golden_set_manifest.json"
        with open(metadata_path, 'w') as f:
            json.dump(asdict(golden_metadata), f, indent=2)
        
        logger.info("\n" + "="*70)
        logger.info("GOLDEN SET EXTRACTION COMPLETE")
        logger.info("="*70)
        logger.info(f"Golden Set Size: {len(golden_frames)} frames")
        logger.info(f"Location: {self.output_dir / 'frames'}")
        logger.info(f"Manifest: {metadata_path}")
        logger.info("\nStratum Distribution:")
        for stratum, count in golden_metadata.stratum_distribution.items():
            logger.info(f"  {stratum}: {count}")
        logger.info("\nBefore/After Split:")
        for pdf_type, count in golden_metadata.before_after_split.items():
            logger.info(f"  {pdf_type}: {count}")
        logger.info("="*70 + "\n")
        
        return golden_metadata
    
    def _reconstruct_all_regions(self) -> List[Dict]:
        """
        Reconstruct all region candidates by re-analyzing original pages
        Uses same logic as stratified_sampling.py
        """
        from stratified_sampling import (
            VisualComplexityAnalyzer,
            TextDensityAnalyzer
        )
        
        complexity_analyzer = VisualComplexityAnalyzer(grid_size=4)
        text_analyzer = TextDensityAnalyzer()
        
        all_regions = []
        min_text_blocks = 3
        
        # Get thresholds from manifest
        thresholds = self.manifest.get('stratification_criteria', {}).get(
            'complexity_thresholds', 
            {'high': 0.134, 'medium': 0.083}
        )
        
        # Discover pages
        structure_type = self.manifest.get('stratification_criteria', {}).get(
            'input_structure_type', 'preview_results'
        )
        
        if structure_type == 'preview_results':
            page_frames = self._discover_preview_pages()
        else:
            page_frames = self._discover_job_pages()
        
        logger.info(f"    Found {len(page_frames)} pages to analyze")
        
        # Analyze each page
        for i, page_frame in enumerate(page_frames):
            if (i + 1) % 10 == 0:
                logger.info(f"    Analyzed {i + 1}/{len(page_frames)} pages...")
            
            try:
                img_path = Path(page_frame['image_path'])
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                height, width = img.shape[:2]
                
                # Visual complexity
                _, region_metrics = complexity_analyzer.analyze_frame(img_path)
                
                # Text density
                if page_frame['text_json_path'] and Path(page_frame['text_json_path']).exists():
                    region_metrics = text_analyzer.analyze_text_density(
                        Path(page_frame['text_json_path']),
                        width,
                        height,
                        region_metrics
                    )
                
                # Convert to region frames
                for region in region_metrics:
                    if region.text_block_count < min_text_blocks:
                        continue
                    
                    region_score = complexity_analyzer._compute_complexity_score(
                        region.complexity
                    )
                    
                    # Determine stratum
                    if region_score >= thresholds['high']:
                        stratum = 'high_complexity'
                    elif region_score >= thresholds['medium']:
                        stratum = 'medium_complexity'
                    else:
                        stratum = 'low_complexity'
                    
                    region_frame_id = f"{page_frame['frame_id']}_{region.region_id}"
                    
                    region_frame = {
                        'frame_id': region_frame_id,
                        'job_id': page_frame['job_id'],
                        'job_name': page_frame['job_name'],
                        'pdf_type': page_frame['pdf_type'],
                        'page_number': page_frame['page_number'],
                        'image_path': page_frame['image_path'],
                        'text_json_path': page_frame['text_json_path'],
                        'complexity_score': region_score,
                        'stratum': stratum,
                        'regions': [{
                            'region_id': region.region_id,
                            'x': region.x,
                            'y': region.y,
                            'width': region.width,
                            'height': region.height,
                            'text_block_count': region.text_block_count
                        }],
                        'provenance': page_frame['provenance']
                    }
                    
                    all_regions.append(region_frame)
                    
            except Exception as e:
                logger.warning(f"Error analyzing page {page_frame['frame_id']}: {e}")
        
        return all_regions
    
    def _discover_preview_pages(self) -> List[Dict]:
        """Discover pages from preview_results structure"""
        pages = []
        
        if self.input_dir.name.startswith("preview_"):
            preview_dirs = [self.input_dir]
        else:
            preview_dirs = list(self.input_dir.glob("preview_*"))
        
        for preview_dir in preview_dirs:
            if not preview_dir.is_dir():
                continue
            
            job_id = preview_dir.name
            
            for pdf_type in ['before', 'after']:
                type_dir = preview_dir / pdf_type
                if not type_dir.exists():
                    continue
                
                for img_path in sorted(type_dir.glob("*.png")):
                    text_json_path = img_path.with_suffix('').with_suffix('.text.json')
                    
                    stem = img_path.stem
                    if '_page_' in stem:
                        pdf_name = stem.rsplit('_page_', 1)[0]
                        page_num = 1
                    else:
                        pdf_name = stem
                        page_num = 1
                    
                    frame_id = f"{job_id}_{pdf_type}_{pdf_name}_p{page_num}"
                    
                    pages.append({
                        'frame_id': frame_id,
                        'job_id': job_id,
                        'job_name': pdf_name,
                        'pdf_type': pdf_type,
                        'page_number': page_num,
                        'image_path': str(img_path),
                        'text_json_path': str(text_json_path) if text_json_path.exists() else '',
                        'provenance': {
                            'preview_dir': str(preview_dir),
                            'structure_type': 'preview_results'
                        }
                    })
        
        return pages
    
    def _discover_job_pages(self) -> List[Dict]:
        """Discover pages from jobs structure"""
        pages = []
        
        for job_dir in self.input_dir.iterdir():
            if not job_dir.is_dir():
                continue
            
            dir_name = job_dir.name
            if '_' in dir_name:
                job_id, job_name = dir_name.split('_', 1)
            else:
                job_id = dir_name
                job_name = dir_name
            
            for pdf_type in ['before', 'after']:
                pages_dir = job_dir / pdf_type / 'pages'
                if not pages_dir.exists():
                    continue
                
                for img_path in sorted(pages_dir.glob("page_*.png")):
                    try:
                        page_num = int(img_path.stem.split('_')[1])
                    except:
                        page_num = 1
                    
                    text_json_path = pages_dir / f"page_{page_num:03d}.text.json"
                    frame_id = f"{job_id}_{pdf_type}_p{page_num}"
                    
                    pages.append({
                        'frame_id': frame_id,
                        'job_id': job_id,
                        'job_name': job_name,
                        'pdf_type': pdf_type,
                        'page_number': page_num,
                        'image_path': str(img_path),
                        'text_json_path': str(text_json_path) if text_json_path.exists() else '',
                        'provenance': {
                            'job_dir': str(job_dir),
                            'structure_type': 'jobs'
                        }
                    })
        
        return pages
    
    def _stratified_sample(self, candidates: List[Dict], target_count: int) -> List[Dict]:
        """Stratified sampling ensuring balanced complexity"""
        strata = {'high_complexity': [], 'medium_complexity': [], 'low_complexity': []}
        
        for candidate in candidates:
            stratum = candidate.get('stratum', 'low_complexity')
            strata[stratum].append(candidate)
        
        logger.info(f"  Available by stratum:")
        for stratum, frames in strata.items():
            logger.info(f"    {stratum}: {len(frames)}")
        
        # Proportional allocation
        total_available = sum(len(frames) for frames in strata.values())
        allocation = {}
        
        for stratum, frames in strata.items():
            if len(frames) == 0:
                allocation[stratum] = 0
                continue
            
            proportion = len(frames) / total_available
            allocated = max(3, int(target_count * proportion))
            allocation[stratum] = min(allocated, len(frames))
        
        # Adjust if over
        total_allocated = sum(allocation.values())
        if total_allocated > target_count:
            scale = target_count / total_allocated
            for stratum in allocation:
                allocation[stratum] = max(2, int(allocation[stratum] * scale))
        
        # Sample
        golden_frames = []
        for stratum, frames in strata.items():
            sample_size = allocation[stratum]
            if sample_size > 0:
                sampled = random.sample(frames, min(sample_size, len(frames)))
                golden_frames.extend(sampled)
                logger.info(f"  Sampled {len(sampled)} from {stratum}")
        
        return golden_frames
    
    def _export_golden_frames(self, golden_frames: List[Dict]):
        """Export golden frames as cropped images"""
        frames_dir = self.output_dir / "frames"
        
        for i, frame in enumerate(golden_frames):
            if (i + 1) % 20 == 0:
                logger.info(f"    Exported {i + 1}/{len(golden_frames)} frames...")
            
            try:
                src_img_path = Path(frame['image_path'])
                img = cv2.imread(str(src_img_path))
                if img is None:
                    logger.warning(f"Could not load: {src_img_path}")
                    continue
                
                region = frame['regions'][0]
                x, y = int(region['x']), int(region['y'])
                w, h = int(region['width']), int(region['height'])
                
                h_img, w_img = img.shape[:2]
                x = max(0, min(x, w_img - 1))
                y = max(0, min(y, h_img - 1))
                w = max(1, min(w, w_img - x))
                h = max(1, min(h, h_img - y))
                
                crop = img[y:y+h, x:x+w]
                
                dst_path = frames_dir / f"{frame['frame_id']}.png"
                cv2.imwrite(str(dst_path), crop)
                
                frame['image_path'] = str(dst_path)
                frame['exported_at'] = datetime.now().isoformat()
                
                meta_path = self.output_dir / "metadata" / f"{frame['frame_id']}.json"
                with open(meta_path, 'w') as f:
                    json.dump(frame, f, indent=2)
                
            except Exception as e:
                logger.error(f"Error exporting {frame['frame_id']}: {e}")
    
    def _create_metadata(self, golden_frames, total_candidates, 
                        sampled_count, remaining_count) -> GoldenSetMetadata:
        """Create metadata"""
        stratum_dist = {'high_complexity': 0, 'medium_complexity': 0, 'low_complexity': 0}
        for f in golden_frames:
            stratum_dist[f['stratum']] += 1
        
        before_after = {'before': 0, 'after': 0}
        for f in golden_frames:
            before_after[f['pdf_type']] += 1
        
        scores = [f['complexity_score'] for f in golden_frames]
        complexity_stats = {
            'mean': float(np.mean(scores)),
            'median': float(np.median(scores)),
            'std': float(np.std(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores))
        }
        
        golden_pct = (len(golden_frames) / remaining_count) * 100 if remaining_count > 0 else 0
        
        return GoldenSetMetadata(
            golden_set_id=f"golden_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            created_at=datetime.now().isoformat(),
            source_manifest=str(self.manifest_path),
            total_region_candidates=total_candidates,
            sampled_for_training=sampled_count,
            remaining_candidates=remaining_count,
            golden_count=len(golden_frames),
            golden_percentage=golden_pct,
            frames=golden_frames,
            stratum_distribution=stratum_dist,
            before_after_split=before_after,
            complexity_stats=complexity_stats,
            isolation_guarantee="ZERO_OVERLAP: Golden set regions never used in training"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python golden_set_extractor.py <manifest.json> [input_dir] [output_dir] [percentage]")
        print("\nExample:")
        print("  python golden_set_extractor.py dataset_samples/sampling_manifest_XXX.json")
        print("  python golden_set_extractor.py dataset_samples/sampling_manifest_XXX.json preview_results/preview_XXX")
        sys.exit(1)
    
    manifest_path = sys.argv[1]
    input_dir = sys.argv[2] if len(sys.argv) > 2 else None
    output_dir = sys.argv[3] if len(sys.argv) > 3 else "./golden_validation_set"
    percentage = float(sys.argv[4]) if len(sys.argv) > 4 else 15.0
    
    extractor = GoldenSetExtractor(
        sampling_manifest_path=manifest_path,
        input_dir=input_dir,
        output_dir=output_dir,
        golden_percentage=percentage
    )
    
    metadata = extractor.extract_golden_set()
    
    print("\n" + "="*70)
    print("GOLDEN SET SUMMARY")
    print("="*70)
    print(f"Total Region Candidates: {metadata.total_region_candidates}")
    print(f"Sampled for Training: {metadata.sampled_for_training}")
    print(f"Remaining Available: {metadata.remaining_candidates}")
    print(f"Golden Set Size: {metadata.golden_count} ({metadata.golden_percentage:.1f}%)")
    print(f"\nStratum Distribution:")
    for stratum, count in metadata.stratum_distribution.items():
        print(f"  {stratum}: {count}")
    print(f"\nBefore/After:")
    for pdf_type, count in metadata.before_after_split.items():
        print(f"  {pdf_type}: {count}")
    print(f"\nIsolation: {metadata.isolation_guarantee}")
    print("="*70)


# python3 golden_set_extractor.py dataset_samples/sampling_manifest_8e8f3116d2ac.json preview_results/preview_1765275166.035938
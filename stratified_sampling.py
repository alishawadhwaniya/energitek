# """
# Stratified Sampling & Frame Extraction Pipeline for Dataset Engineering
# Task 2 - Subtask 1

# This module implements intelligent frame sampling from ingested PDF outputs:
# - Visual complexity analysis (edge density, color variance)
# - Text density metrics (symbols per region)
# - Region-based stratification
# - Reproducible sampling with provenance
# - Export frames ready for Roboflow annotation

# UPDATED: Now supports both job structure and preview_results structure
# """

# import os
# import json
# import logging
# import hashlib
# import numpy as np
# import cv2
# from pathlib import Path
# from datetime import datetime
# from typing import Dict, List, Tuple, Optional
# from dataclasses import dataclass, asdict
# from collections import defaultdict
# import random

# # Configure logging
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
# )
# logger = logging.getLogger(__name__)


# @dataclass
# class ComplexityMetrics:
#     """Visual complexity metrics for a frame"""
#     edge_density: float  # 0-1, higher = more edges
#     color_variance: float  # Standard deviation of color channels
#     text_density: float  # Text blocks per 1000 pixels²
#     symbol_density: float  # Estimated symbols per region
#     gradient_magnitude: float  # Average gradient strength
#     contrast_score: float  # Local contrast measure
#     spatial_entropy: float  # Spatial distribution entropy
    

# @dataclass
# class RegionMetrics:
#     """Metrics for a specific region of an image"""
#     region_id: str
#     x: int
#     y: int
#     width: int
#     height: int
#     complexity: ComplexityMetrics
#     text_block_count: int
#     has_symbols: bool
    

# @dataclass
# class FrameMetadata:
#     """Metadata for a sampled frame"""
#     frame_id: str
#     job_id: str
#     job_name: str
#     pdf_type: str  # "before" or "after"
#     page_number: int
#     image_path: str
#     text_json_path: str
#     complexity_score: float
#     stratum: str  # "high_complexity", "medium_complexity", "low_complexity"
#     regions: List[Dict]
#     sampled_at: str
#     sampling_reason: str
#     provenance: Dict
    

# @dataclass
# class SamplingManifest:
#     """Complete sampling manifest"""
#     sampling_id: str
#     created_at: str
#     total_available_frames: int
#     target_sample_count: int
#     actual_sample_count: int
#     sampling_strategy: str
#     stratification_criteria: Dict
#     frames: List[FrameMetadata]
#     stratum_distribution: Dict[str, int]
#     complexity_distribution: Dict
#     warnings: List[str]


# class VisualComplexityAnalyzer:
#     """
#     Analyzes visual complexity of image frames
#     """
    
#     def __init__(self, grid_size: int = 4):
#         """
#         Initialize analyzer
        
#         Args:
#             grid_size: Divide image into NxN grid for region analysis
#         """
#         self.grid_size = grid_size
        
#     def analyze_frame(self, image_path: Path) -> Tuple[float, List[RegionMetrics]]:
#         """
#         Analyze visual complexity of entire frame and regions
        
#         Returns:
#             Tuple of (overall_complexity_score, region_metrics_list)
#         """
#         # Load image
#         img = cv2.imread(str(image_path))
#         if img is None:
#             raise ValueError(f"Could not load image: {image_path}")
        
#         height, width = img.shape[:2]
        
#         # Calculate overall complexity
#         overall_metrics = self._calculate_complexity_metrics(img)
#         overall_score = self._compute_complexity_score(overall_metrics)
        
#         # Analyze regions
#         region_metrics = []
#         region_height = height // self.grid_size
#         region_width = width // self.grid_size
        
#         for i in range(self.grid_size):
#             for j in range(self.grid_size):
#                 y_start = i * region_height
#                 y_end = (i + 1) * region_height if i < self.grid_size - 1 else height
#                 x_start = j * region_width
#                 x_end = (j + 1) * region_width if j < self.grid_size - 1 else width
                
#                 region_img = img[y_start:y_end, x_start:x_end]
#                 region_complexity = self._calculate_complexity_metrics(region_img)
                
#                 region_id = f"r{i}_{j}"
#                 region_metrics.append(RegionMetrics(
#                     region_id=region_id,
#                     x=x_start,
#                     y=y_start,
#                     width=x_end - x_start,
#                     height=y_end - y_start,
#                     complexity=region_complexity,
#                     text_block_count=0,  # Will be filled by text analyzer
#                     has_symbols=False
#                 ))
        
#         return overall_score, region_metrics
    
#     def _calculate_complexity_metrics(self, img: np.ndarray) -> ComplexityMetrics:
#         """
#         Calculate detailed complexity metrics for an image
#         """
#         # Convert to grayscale
#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
#         # Edge density (Canny edges)
#         edges = cv2.Canny(gray, 50, 150)
#         edge_density = np.sum(edges > 0) / edges.size
        
#         # Color variance
#         color_variance = np.mean([np.std(img[:, :, i]) for i in range(3)])
        
#         # Gradient magnitude
#         sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
#         sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
#         gradient_magnitude = np.mean(np.sqrt(sobel_x**2 + sobel_y**2))
        
#         # Contrast score (local standard deviation)
#         kernel_size = 15
#         local_mean = cv2.blur(gray.astype(float), (kernel_size, kernel_size))
#         local_var = cv2.blur((gray.astype(float) - local_mean)**2, (kernel_size, kernel_size))
#         contrast_score = np.mean(np.sqrt(local_var))
        
#         # Spatial entropy (histogram entropy)
#         hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
#         hist = hist / hist.sum()
#         hist = hist[hist > 0]  # Remove zeros
#         spatial_entropy = -np.sum(hist * np.log2(hist))
        
#         return ComplexityMetrics(
#             edge_density=float(edge_density),
#             color_variance=float(color_variance),
#             text_density=0.0,  # Will be filled by text analyzer
#             symbol_density=0.0,
#             gradient_magnitude=float(gradient_magnitude / 255.0),  # Normalize
#             contrast_score=float(contrast_score / 255.0),  # Normalize
#             spatial_entropy=float(spatial_entropy / 8.0)  # Normalize (max entropy = 8)
#         )
    
#     def _compute_complexity_score(self, metrics: ComplexityMetrics) -> float:
#         """
#         Compute weighted complexity score (0-1)
#         """
#         weights = {
#             'edge_density': 0.25,
#             'color_variance': 0.15,
#             'gradient_magnitude': 0.20,
#             'contrast_score': 0.20,
#             'spatial_entropy': 0.20
#         }
        
#         score = (
#             weights['edge_density'] * metrics.edge_density +
#             weights['color_variance'] * (metrics.color_variance / 128.0) +  # Normalize
#             weights['gradient_magnitude'] * metrics.gradient_magnitude +
#             weights['contrast_score'] * metrics.contrast_score +
#             weights['spatial_entropy'] * metrics.spatial_entropy
#         )
        
#         return min(1.0, max(0.0, score))


# class TextDensityAnalyzer:
#     """
#     Analyzes text density and symbol distribution
#     """
    
#     def __init__(self):
#         self.symbol_keywords = [
#             'valve', 'meter', 'pump', 'junction', 'manhole', 
#             'hydrant', 'riser', 'tap', 'coupling', 'fitting'
#         ]
    
#     def analyze_text_density(self, 
#                             text_json_path: Path,
#                             image_width: float,
#                             image_height: float,
#                             regions: List[RegionMetrics]) -> List[RegionMetrics]:
#         """
#         Analyze text density and update region metrics
        
#         Args:
#             text_json_path: Path to text JSON from Task 1
#             image_width: Image width in pixels
#             image_height: Image height in pixels
#             regions: List of region metrics to update
            
#         Returns:
#             Updated list of region metrics
#         """
#         # Load text blocks
#         try:
#             with open(text_json_path, 'r') as f:
#                 text_data = json.load(f)
                
#             # Handle different JSON formats
#             if 'text_blocks' in text_data:
#                 text_blocks = text_data['text_blocks']
#             else:
#                 text_blocks = text_data
                
#         except Exception as e:
#             logger.warning(f"Could not load text JSON: {e}")
#             return regions
        
#         # Calculate area in thousands of pixels
#         area_k = (image_width * image_height) / 1000.0
        
#         # Assign text blocks to regions
#         region_text_counts = defaultdict(int)
#         region_symbol_flags = defaultdict(bool)
        
#         for block in text_blocks:
#             # Get block center (handle both formats)
#             center_x = (block.get('x0', 0) + block.get('x1', 0)) / 2
#             center_y = (block.get('y0', 0) + block.get('y1', 0)) / 2
            
#             # Find which region this belongs to
#             for region in regions:
#                 if (region.x <= center_x < region.x + region.width and
#                     region.y <= center_y < region.y + region.height):
#                     region_text_counts[region.region_id] += 1
                    
#                     # Check for symbols
#                     text_lower = block.get('text', '').lower()
#                     if any(kw in text_lower for kw in self.symbol_keywords):
#                         region_symbol_flags[region.region_id] = True
                    
#                     break
        
#         # Update regions
#         for region in regions:
#             region.text_block_count = region_text_counts.get(region.region_id, 0)
#             region.has_symbols = region_symbol_flags.get(region.region_id, False)
            
#             # Update complexity text density
#             region_area_k = (region.width * region.height) / 1000.0
#             region.complexity.text_density = region.text_block_count / max(1.0, region_area_k)
            
#             # Estimate symbol density (heuristic)
#             if region.has_symbols:
#                 region.complexity.symbol_density = region.text_block_count * 0.3
        
#         return regions


# class StratifiedSampler:
#     """
#     Performs stratified sampling based on complexity metrics
#     """
    
#     def __init__(self,
#                  target_sample_count: int = 250,
#                  min_per_stratum: int = 50,
#                  complexity_thresholds: Dict[str, float] = None):
#         """
#         Initialize sampler
        
#         Args:
#             target_sample_count: Target number of frames to sample
#             min_per_stratum: Minimum frames per stratum
#             complexity_thresholds: Thresholds for stratification
#         """
#         self.target_sample_count = target_sample_count
#         self.min_per_stratum = min_per_stratum
        
#         # Default complexity thresholds
#         self.thresholds = complexity_thresholds or {
#             'high': 0.65,    # complexity >= 0.65
#             'medium': 0.35   # 0.35 <= complexity < 0.65
#             # low: complexity < 0.35
#         }
    
#     def stratify_frames(self, frame_pool: List[FrameMetadata]) -> Dict[str, List[FrameMetadata]]:
#         """
#         Stratify frames into complexity categories
        
#         Returns:
#             Dict mapping stratum name to list of frames
#         """
#         strata = {
#             'high_complexity': [],
#             'medium_complexity': [],
#             'low_complexity': []
#         }
        
#         for frame in frame_pool:
#             if frame.complexity_score >= self.thresholds['high']:
#                 strata['high_complexity'].append(frame)
#             elif frame.complexity_score >= self.thresholds['medium']:
#                 strata['medium_complexity'].append(frame)
#             else:
#                 strata['low_complexity'].append(frame)
        
#         return strata
    
#     def sample_frames(self, strata: Dict[str, List[FrameMetadata]]) -> List[FrameMetadata]:
#         """
#         Sample frames from strata using proportional allocation
        
#         Returns:
#             List of sampled frames
#         """
#         total_frames = sum(len(frames) for frames in strata.values())
        
#         if total_frames <= self.target_sample_count:
#             # Use all frames if below target
#             logger.info(f"Using all {total_frames} frames (below target)")
#             return [f for frames in strata.values() for f in frames]
        
#         # Calculate proportional allocation
#         allocation = {}
#         for stratum_name, frames in strata.items():
#             proportion = len(frames) / total_frames
#             allocated = max(
#                 self.min_per_stratum,
#                 int(self.target_sample_count * proportion)
#             )
#             allocation[stratum_name] = min(allocated, len(frames))
        
#         # Adjust if over target
#         total_allocated = sum(allocation.values())
#         if total_allocated > self.target_sample_count:
#             # Reduce proportionally
#             reduction_factor = self.target_sample_count / total_allocated
#             for stratum_name in allocation:
#                 allocation[stratum_name] = max(
#                     self.min_per_stratum,
#                     int(allocation[stratum_name] * reduction_factor)
#                 )
        
#         # Sample from each stratum
#         sampled_frames = []
#         for stratum_name, frames in strata.items():
#             sample_size = allocation[stratum_name]
#             if sample_size >= len(frames):
#                 sampled = frames
#             else:
#                 sampled = random.sample(frames, sample_size)
            
#             # Update stratum assignment
#             for frame in sampled:
#                 frame.stratum = stratum_name
            
#             sampled_frames.extend(sampled)
#             logger.info(f"  {stratum_name}: sampled {len(sampled)}/{len(frames)} frames")
        
#         return sampled_frames


# class FrameSamplingPipeline:
#     """
#     Main pipeline for stratified frame sampling
#     """
    
#     def __init__(self,
#                  input_dir: str = "./jobs",
#                  output_dir: str = "./dataset_samples",
#                  target_sample_count: int = 250,
#                  random_seed: int = 42):
#         """
#         Initialize sampling pipeline
        
#         Args:
#             input_dir: Directory containing job outputs OR preview_results
#             output_dir: Output directory for sampled frames
#             target_sample_count: Target number of frames to sample
#             random_seed: Random seed for reproducibility
#         """
#         self.input_dir = Path(input_dir)
#         self.output_dir = Path(output_dir)
#         self.target_sample_count = target_sample_count
        
#         # Detect directory structure type
#         self.is_preview_structure = self._detect_structure_type()
        
#         # Set random seed
#         random.seed(random_seed)
#         np.random.seed(random_seed)
        
#         # Create output directories
#         self.output_dir.mkdir(parents=True, exist_ok=True)
#         (self.output_dir / "frames").mkdir(exist_ok=True)
#         (self.output_dir / "metadata").mkdir(exist_ok=True)
        
#         # Initialize components
#         self.complexity_analyzer = VisualComplexityAnalyzer(grid_size=4)
#         self.text_analyzer = TextDensityAnalyzer()
#         self.sampler = StratifiedSampler(target_sample_count=target_sample_count)
        
#         logger.info(f"Initialized Frame Sampling Pipeline")
#         logger.info(f"  Input Dir: {self.input_dir}")
#         logger.info(f"  Structure Type: {'preview_results' if self.is_preview_structure else 'jobs'}")
#         logger.info(f"  Output Dir: {self.output_dir}")
#         logger.info(f"  Target Samples: {target_sample_count}")
    
#     def _detect_structure_type(self) -> bool:
#         """
#         Detect if input directory is preview_results structure or jobs structure
        
#         Returns:
#             True if preview_results structure, False if jobs structure
#         """
#         # Check for preview_results indicators
#         if self.input_dir.name == "preview_results" or "preview_" in str(self.input_dir):
#             return True
        
#         # Check for subdirectories with preview_ prefix
#         preview_dirs = list(self.input_dir.glob("preview_*"))
#         if preview_dirs:
#             return True
        
#         # Check for manifest with preview structure
#         manifests = list(self.input_dir.glob("*/preview_manifest.json"))
#         if manifests:
#             return True
        
#         return False
    
#     def run_sampling(self) -> SamplingManifest:
#         """
#         Run complete sampling pipeline
        
#         Returns:
#             SamplingManifest with results
#         """
#         start_time = datetime.now()
#         sampling_id = self._generate_sampling_id()
        
#         logger.info(f"\n{'='*60}")
#         logger.info(f"Starting Frame Sampling - ID: {sampling_id}")
#         logger.info(f"{'='*60}")
        
#         # Step 1: Discover available frames
#         logger.info("Step 1: Discovering available frames...")
#         frame_pool = self._discover_frames()
#         logger.info(f"  Found {len(frame_pool)} total frames")
        
#         if len(frame_pool) == 0:
#             logger.error("No frames found! Check input directory structure.")
#             raise ValueError("No frames discovered in input directory")
        
#         # Step 2: Analyze complexity for all frames
#         logger.info("Step 2: Analyzing frame complexity...")
#         frame_pool = self._analyze_all_frames(frame_pool)
        
#         # Step 3: Stratify frames
#         logger.info("Step 3: Stratifying frames by complexity...")
#         strata = self.sampler.stratify_frames(frame_pool)
#         for stratum_name, frames in strata.items():
#             logger.info(f"  {stratum_name}: {len(frames)} frames")
        
#         # Step 4: Sample frames
#         logger.info("Step 4: Sampling frames...")
#         sampled_frames = self.sampler.sample_frames(strata)
#         logger.info(f"  Sampled {len(sampled_frames)} frames")
        
#         # Step 5: Export sampled frames
#         logger.info("Step 5: Exporting sampled frames...")
#         self._export_frames(sampled_frames, sampling_id)
        
#         # Create manifest
#         manifest = self._create_manifest(
#             sampling_id,
#             frame_pool,
#             sampled_frames,
#             strata,
#             start_time
#         )
        
#         # Save manifest
#         manifest_path = self.output_dir / f"sampling_manifest_{sampling_id}.json"
#         with open(manifest_path, 'w') as f:
#             json.dump(asdict(manifest), f, indent=2)
        
#         logger.info(f"\n{'='*60}")
#         logger.info(f"Sampling Complete!")
#         logger.info(f"  Sampled: {len(sampled_frames)}/{len(frame_pool)} frames")
#         logger.info(f"  Manifest: {manifest_path}")
#         logger.info(f"  Frames: {self.output_dir / 'frames'}")
#         logger.info(f"{'='*60}\n")
        
#         return manifest
    
#     def _discover_frames(self) -> List[FrameMetadata]:
#         """
#         Discover all available frames from input directory
#         Supports both jobs and preview_results structures
#         """
#         if self.is_preview_structure:
#             return self._discover_frames_preview()
#         else:
#             return self._discover_frames_jobs()
    
#     def _discover_frames_preview(self) -> List[FrameMetadata]:
#         """
#         Discover frames from preview_results structure
        
#         Structure:
#         preview_results/
#           preview_{id}/
#             before/
#               {pdf_name}_page_1.png
#               {pdf_name}_page_1.text.json
#             after/
#               {pdf_name}_page_1.png
#               {pdf_name}_page_1.text.json
#         """
#         frame_pool = []
        
#         # Find all preview directories
#         if self.input_dir.name.startswith("preview_"):
#             preview_dirs = [self.input_dir]
#         else:
#             preview_dirs = list(self.input_dir.glob("preview_*"))
        
#         for preview_dir in preview_dirs:
#             if not preview_dir.is_dir():
#                 continue
            
#             job_id = preview_dir.name
            
#             # Process before and after
#             for pdf_type in ['before', 'after']:
#                 type_dir = preview_dir / pdf_type
#                 if not type_dir.exists():
#                     continue
                
#                 # Find all PNG images
#                 for img_path in sorted(type_dir.glob("*.png")):
#                     # Find corresponding text JSON
#                     text_json_path = img_path.with_suffix('').with_suffix('.text.json')
                    
#                     # Extract page number and PDF name from filename
#                     # Format: {pdf_name}_page_1.png
#                     stem = img_path.stem  # removes .png
#                     if '_page_' in stem:
#                         pdf_name = stem.rsplit('_page_', 1)[0]
#                         page_num = 1  # Preview only has page 1
#                     else:
#                         pdf_name = stem
#                         page_num = 1
                    
#                     frame_id = f"{job_id}_{pdf_type}_{pdf_name}_p{page_num}"
                    
#                     frame = FrameMetadata(
#                         frame_id=frame_id,
#                         job_id=job_id,
#                         job_name=pdf_name,
#                         pdf_type=pdf_type,
#                         page_number=page_num,
#                         image_path=str(img_path),
#                         text_json_path=str(text_json_path) if text_json_path.exists() else "",
#                         complexity_score=0.0,
#                         stratum="",
#                         regions=[],
#                         sampled_at="",
#                         sampling_reason="",
#                         provenance={
#                             "preview_dir": str(preview_dir),
#                             "structure_type": "preview_results",
#                             "discovered_at": datetime.now().isoformat()
#                         }
#                     )
                    
#                     frame_pool.append(frame)
        
#         return frame_pool
    
#     def _discover_frames_jobs(self) -> List[FrameMetadata]:
#         """
#         Discover frames from jobs structure (original)
        
#         Structure:
#         jobs/
#           {job_id}_{job_name}/
#             before/pages/
#               page_001.png
#               page_001.text.json
#             after/pages/
#               page_001.png
#               page_001.text.json
#         """
#         frame_pool = []
        
#         # Iterate through job directories
#         for job_dir in self.input_dir.iterdir():
#             if not job_dir.is_dir():
#                 continue
            
#             # Parse job ID and name
#             dir_name = job_dir.name
#             if '_' in dir_name:
#                 job_id, job_name = dir_name.split('_', 1)
#             else:
#                 job_id = dir_name
#                 job_name = dir_name
            
#             # Process before and after
#             for pdf_type in ['before', 'after']:
#                 pages_dir = job_dir / pdf_type / "pages"
#                 if not pages_dir.exists():
#                     continue
                
#                 # Find all page images
#                 for img_path in sorted(pages_dir.glob("page_*.png")):
#                     page_num = int(img_path.stem.split('_')[1])
#                     text_json_path = pages_dir / f"page_{page_num:03d}.text.json"
                    
#                     frame_id = f"{job_id}_{pdf_type}_p{page_num}"
                    
#                     frame = FrameMetadata(
#                         frame_id=frame_id,
#                         job_id=job_id,
#                         job_name=job_name,
#                         pdf_type=pdf_type,
#                         page_number=page_num,
#                         image_path=str(img_path),
#                         text_json_path=str(text_json_path) if text_json_path.exists() else "",
#                         complexity_score=0.0,
#                         stratum="",
#                         regions=[],
#                         sampled_at="",
#                         sampling_reason="",
#                         provenance={
#                             "job_dir": str(job_dir),
#                             "structure_type": "jobs",
#                             "discovered_at": datetime.now().isoformat()
#                         }
#                     )
                    
#                     frame_pool.append(frame)
        
#         return frame_pool
    
#     def _analyze_all_frames(self, frame_pool: List[FrameMetadata]) -> List[FrameMetadata]:
#         """
#         Analyze complexity for all frames
#         """
#         for i, frame in enumerate(frame_pool):
#             if (i + 1) % 50 == 0:
#                 logger.info(f"    Analyzed {i + 1}/{len(frame_pool)} frames...")
            
#             try:
#                 # Analyze visual complexity
#                 img_path = Path(frame.image_path)
#                 complexity_score, region_metrics = self.complexity_analyzer.analyze_frame(img_path)
                
#                 # Analyze text density
#                 if frame.text_json_path and Path(frame.text_json_path).exists():
#                     img = cv2.imread(str(img_path))
#                     height, width = img.shape[:2]
#                     region_metrics = self.text_analyzer.analyze_text_density(
#                         Path(frame.text_json_path),
#                         width,
#                         height,
#                         region_metrics
#                     )
                
#                 # Update frame
#                 frame.complexity_score = complexity_score
#                 frame.regions = [asdict(r) for r in region_metrics]
                
#             except Exception as e:
#                 logger.warning(f"Error analyzing frame {frame.frame_id}: {e}")
#                 frame.complexity_score = 0.0
        
#         return frame_pool
    
#     def _export_frames(self, sampled_frames: List[FrameMetadata], sampling_id: str):
#         """
#         Export sampled frames to output directory
#         """
#         frames_dir = self.output_dir / "frames"
        
#         for frame in sampled_frames:
#             # Copy image
#             src_img = Path(frame.image_path)
#             dst_img = frames_dir / f"{frame.frame_id}.png"
            
#             import shutil
#             shutil.copy2(src_img, dst_img)
            
#             # Update path
#             frame.image_path = str(dst_img)
#             frame.sampled_at = datetime.now().isoformat()
#             frame.sampling_reason = f"stratified_sampling_{sampling_id}"
            
#             # Save frame metadata
#             metadata_path = self.output_dir / "metadata" / f"{frame.frame_id}.json"
#             with open(metadata_path, 'w') as f:
#                 json.dump(asdict(frame), f, indent=2)
    
#     def _create_manifest(self,
#                         sampling_id: str,
#                         frame_pool: List[FrameMetadata],
#                         sampled_frames: List[FrameMetadata],
#                         strata: Dict[str, List[FrameMetadata]],
#                         start_time: datetime) -> SamplingManifest:
#         """
#         Create sampling manifest
#         """
#         # Calculate stratum distribution
#         stratum_dist = {
#             stratum: len([f for f in sampled_frames if f.stratum == stratum])
#             for stratum in ['high_complexity', 'medium_complexity', 'low_complexity']
#         }
        
#         # Calculate complexity distribution
#         complexity_scores = [f.complexity_score for f in sampled_frames]
#         complexity_dist = {
#             'mean': float(np.mean(complexity_scores)),
#             'median': float(np.median(complexity_scores)),
#             'std': float(np.std(complexity_scores)),
#             'min': float(np.min(complexity_scores)),
#             'max': float(np.max(complexity_scores))
#         }
        
#         return SamplingManifest(
#             sampling_id=sampling_id,
#             created_at=datetime.now().isoformat(),
#             total_available_frames=len(frame_pool),
#             target_sample_count=self.target_sample_count,
#             actual_sample_count=len(sampled_frames),
#             sampling_strategy="stratified_by_complexity",
#             stratification_criteria={
#                 'complexity_thresholds': self.sampler.thresholds,
#                 'min_per_stratum': self.sampler.min_per_stratum,
#                 'grid_size': self.complexity_analyzer.grid_size,
#                 'input_structure_type': 'preview_results' if self.is_preview_structure else 'jobs'
#             },
#             frames=sampled_frames,
#             stratum_distribution=stratum_dist,
#             complexity_distribution=complexity_dist,
#             warnings=[]
#         )
    
#     def _generate_sampling_id(self) -> str:
#         """Generate unique sampling ID"""
#         content = f"sampling_{datetime.now().isoformat()}"
#         return hashlib.md5(content.encode()).hexdigest()[:12]


# # Main entry point
# if __name__ == "__main__":
#     import sys
    
#     # Parse arguments
#     input_dir = "./jobs"
#     output_dir = "./dataset_samples"
#     target_count = 250
    
#     if len(sys.argv) > 1:
#         input_dir = sys.argv[1]
#     if len(sys.argv) > 2:
#         output_dir = sys.argv[2]
#     if len(sys.argv) > 3:
#         target_count = int(sys.argv[3])
    
#     # Run pipeline
#     pipeline = FrameSamplingPipeline(
#         input_dir=input_dir,
#         output_dir=output_dir,
#         target_sample_count=target_count
#     )
    
#     manifest = pipeline.run_sampling()
    
#     print(f"\n{'='*60}")
#     print(f"Sampling Statistics:")
#     print(f"{'='*60}")
#     print(f"Total Available: {manifest.total_available_frames}")
#     print(f"Target Sample: {manifest.target_sample_count}")
#     print(f"Actual Sample: {manifest.actual_sample_count}")
#     print(f"\nStratum Distribution:")
#     for stratum, count in manifest.stratum_distribution.items():
#         print(f"  {stratum}: {count}")
#     print(f"\nComplexity Distribution:")
#     for metric, value in manifest.complexity_distribution.items():
#         print(f"  {metric}: {value:.4f}")
#     print(f"{'='*60}\n")


"""
Stratified Sampling & Frame Extraction Pipeline for Dataset Engineering
Task 2 - Subtask 1

This module implements intelligent frame sampling from ingested PDF outputs:
- Visual complexity analysis (edge density, color variance)
- Text density metrics (symbols per region)
- Region-based stratification (regions become frames)
- Reproducible sampling with provenance
- Export cropped frames ready for Roboflow annotation

Supports both:
- jobs/ structure
- preview_results/ structure
"""

import os
import sys
import json
import logging
import hashlib
import random
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict

import numpy as np
import cv2

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------

@dataclass
class ComplexityMetrics:
    """Visual complexity metrics for a frame/region"""
    edge_density: float        # 0-1, higher = more edges
    color_variance: float      # Std dev of color channels
    text_density: float        # Text blocks per 1000 pixels²
    symbol_density: float      # Estimated symbols per region
    gradient_magnitude: float  # Avg gradient strength (normalized)
    contrast_score: float      # Local contrast (normalized)
    spatial_entropy: float     # Spatial distribution entropy (normalized)


@dataclass
class RegionMetrics:
    """Metrics for a specific region of an image"""
    region_id: str
    x: int
    y: int
    width: int
    height: int
    complexity: ComplexityMetrics
    text_block_count: int
    has_symbols: bool


@dataclass
class FrameMetadata:
    """
    Metadata for a sampled frame.
    NOTE: in this version, each FrameMetadata represents a *region-level frame*.
    """
    frame_id: str
    job_id: str
    job_name: str
    pdf_type: str      # "before" or "after"
    page_number: int
    image_path: str    # path to cropped frame (after export) or full page (before export)
    text_json_path: str
    complexity_score: float
    stratum: str       # "high_complexity", "medium_complexity", "low_complexity"
    regions: List[Dict]  # single-region list with RegionMetrics as dict
    sampled_at: str
    sampling_reason: str
    provenance: Dict


@dataclass
class SamplingManifest:
    """Complete sampling manifest"""
    sampling_id: str
    created_at: str
    total_available_frames: int
    target_sample_count: int
    actual_sample_count: int
    sampling_strategy: str
    stratification_criteria: Dict
    frames: List[FrameMetadata]
    stratum_distribution: Dict[str, int]
    complexity_distribution: Dict
    warnings: List[str]


# ---------------------------------------------------------------------
# Visual Complexity Analyzer
# ---------------------------------------------------------------------

class VisualComplexityAnalyzer:
    """
    Analyzes visual complexity of image frames.
    Also splits into an N x N grid of regions for region-level analysis.
    """

    def __init__(self, grid_size: int = 4):
        """
        Args:
            grid_size: divide image into grid_size x grid_size regions
        """
        self.grid_size = grid_size

    def analyze_frame(self, image_path: Path) -> Tuple[float, List[RegionMetrics]]:
        """
        Analyze visual complexity of entire frame and regions.

        Returns:
            (overall_complexity_score, region_metrics_list)
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")

        height, width = img.shape[:2]

        # Overall complexity
        overall_metrics = self._calculate_complexity_metrics(img)
        overall_score = self._compute_complexity_score(overall_metrics)

        # Regions
        region_metrics: List[RegionMetrics] = []
        region_height = height // self.grid_size
        region_width = width // self.grid_size

        for i in range(self.grid_size):
            for j in range(self.grid_size):
                y_start = i * region_height
                y_end = (i + 1) * region_height if i < self.grid_size - 1 else height
                x_start = j * region_width
                x_end = (j + 1) * region_width if j < self.grid_size - 1 else width

                region_img = img[y_start:y_end, x_start:x_end]
                region_complexity = self._calculate_complexity_metrics(region_img)

                region_id = f"r{i}_{j}"
                region_metrics.append(
                    RegionMetrics(
                        region_id=region_id,
                        x=x_start,
                        y=y_start,
                        width=x_end - x_start,
                        height=y_end - y_start,
                        complexity=region_complexity,
                        text_block_count=0,
                        has_symbols=False,
                    )
                )

        return overall_score, region_metrics

    def _calculate_complexity_metrics(self, img: np.ndarray) -> ComplexityMetrics:
        """
        Calculate detailed complexity metrics for an image (region or full).
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Edge density
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.sum(edges > 0) / edges.size)

        # Color variance
        color_variance = float(np.mean([np.std(img[:, :, i]) for i in range(3)]))

        # Gradient magnitude
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.mean(np.sqrt(sobel_x ** 2 + sobel_y ** 2))
        gradient_magnitude = float(grad_mag / 255.0)  # normalize

        # Contrast: local std dev (with numeric safety)
        kernel_size = 15
        gray_f = gray.astype(np.float32)
        local_mean = cv2.blur(gray_f, (kernel_size, kernel_size))
        local_var = cv2.blur((gray_f - local_mean) ** 2, (kernel_size, kernel_size))
        local_var = np.clip(local_var, 0, None)  # <- important
        contrast = np.mean(np.sqrt(local_var))
        contrast_score = float(contrast / 255.0)

        # Spatial entropy
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        total = hist.sum()
        if total > 0:
            hist = hist / total
            hist = hist[hist > 0]
            entropy = -np.sum(hist * np.log2(hist))
        else:
            entropy = 0.0
        spatial_entropy = float(entropy / 8.0)  # max entropy (8 bits) normalized

        return ComplexityMetrics(
            edge_density=edge_density,
            color_variance=color_variance,
            text_density=0.0,
            symbol_density=0.0,
            gradient_magnitude=gradient_magnitude,
            contrast_score=contrast_score,
            spatial_entropy=spatial_entropy,
        )

    def _compute_complexity_score(self, metrics: ComplexityMetrics) -> float:
        """
        Compute weighted complexity score (0–1) from metrics.
        """
        weights = {
            "edge_density": 0.25,
            "color_variance": 0.15,
            "gradient_magnitude": 0.20,
            "contrast_score": 0.20,
            "spatial_entropy": 0.20,
        }

        score = (
            weights["edge_density"] * metrics.edge_density
            + weights["color_variance"] * (metrics.color_variance / 128.0)
            + weights["gradient_magnitude"] * metrics.gradient_magnitude
            + weights["contrast_score"] * metrics.contrast_score
            + weights["spatial_entropy"] * metrics.spatial_entropy
        )

        # Numeric safety
        if not np.isfinite(score):
            score = 0.0

        # Clamp 0–1
        score = float(np.clip(score, 0.0, 1.0))
        return score



# ---------------------------------------------------------------------
# Text Density Analyzer (PDF coords → image coords)
# ---------------------------------------------------------------------

class TextDensityAnalyzer:
    """
    Analyzes text density and symbol distribution, mapping from PDF coordinates
    to image pixel coordinates.
    """

    def __init__(self):
        # Domain-specific keywords – adapt as needed
        self.symbol_keywords = [
            "amp",
            "amplifier",
            "tap",
            "node",
            "splitter",
            "eq",
            "equalizer",
            "psu",
            "power supply",
        ]

    def analyze_text_density(
        self,
        text_json_path: Path,
        image_width: float,
        image_height: float,
        regions: List[RegionMetrics],
    ) -> List[RegionMetrics]:
        """
        Analyze text density and update region metrics.

        Args:
            text_json_path: Path to text JSON with PDF coordinates
            image_width: image width in pixels
            image_height: image height in pixels
            regions: list of RegionMetrics (in image pixel space)
        """
        try:
            with open(text_json_path, "r") as f:
                text_data = json.load(f)

            # Text blocks list
            if "text_blocks" in text_data:
                text_blocks = text_data["text_blocks"]
            else:
                text_blocks = text_data

            # Page dimensions (PDF coordinate space)
            page_dims = text_data.get("page_dimensions", {})
            page_w = page_dims.get("width", image_width)
            page_h = page_dims.get("height", image_height)

            scale_x = image_width / page_w if page_w else 1.0
            scale_y = image_height / page_h if page_h else 1.0

        except Exception as e:
            logger.warning(f"Could not load text JSON {text_json_path}: {e}")
            return regions

        # For overall text_density scaling reference (not strictly needed per region)
        _area_k = (image_width * image_height) / 1000.0

        region_text_counts = defaultdict(int)
        region_symbol_flags = defaultdict(bool)

        for block in text_blocks:
            # Center in PDF coordinates
            cx_pdf = (block.get("x0", 0) + block.get("x1", 0)) / 2
            cy_pdf = (block.get("y0", 0) + block.get("y1", 0)) / 2

            # Convert to image pixels
            center_x = cx_pdf * scale_x
            center_y = cy_pdf * scale_y

            for region in regions:
                if (
                    region.x <= center_x < region.x + region.width
                    and region.y <= center_y < region.y + region.height
                ):
                    region_text_counts[region.region_id] += 1

                    text_lower = block.get("text", "").lower()
                    if any(kw in text_lower for kw in self.symbol_keywords):
                        region_symbol_flags[region.region_id] = True

                    break

        # Update regions with text densities
        for region in regions:
            count = region_text_counts.get(region.region_id, 0)
            region.text_block_count = count
            region.has_symbols = region_symbol_flags.get(region.region_id, False)

            region_area_k = (region.width * region.height) / 1000.0
            region.complexity.text_density = count / max(1.0, region_area_k)

            # Heuristic symbol density
            if region.has_symbols:
                region.complexity.symbol_density = count * 0.3

        return regions


# ---------------------------------------------------------------------
# Stratified Sampler
# ---------------------------------------------------------------------

class StratifiedSampler:
    """
    Performs stratified sampling based on region complexity metrics.
    """

    def __init__(
        self,
        target_sample_count: int = 250,
        min_per_stratum: int = 50,
        complexity_thresholds: Optional[Dict[str, float]] = None,
    ):
        """
        Args:
            target_sample_count: target number of frames to sample
            min_per_stratum: minimum frames per stratum
            complexity_thresholds: thresholds for high/medium/low complexity
        """
        self.target_sample_count = target_sample_count
        self.min_per_stratum = min_per_stratum

        self.thresholds = complexity_thresholds or {
            "high": 0.20,   # complexity >= 0.65
            "medium": 0.10  # 0.35 <= complexity < 0.65
            # low < 0.35
        }

    def stratify_frames(
        self, frame_pool: List[FrameMetadata]
    ) -> Dict[str, List[FrameMetadata]]:
        """
        Stratify frames into complexity categories.
        """
        strata = {
            "high_complexity": [],
            "medium_complexity": [],
            "low_complexity": [],
        }

        for frame in frame_pool:
            if frame.complexity_score >= self.thresholds["high"]:
                strata["high_complexity"].append(frame)
            elif frame.complexity_score >= self.thresholds["medium"]:
                strata["medium_complexity"].append(frame)
            else:
                strata["low_complexity"].append(frame)

        return strata

    def sample_frames(
        self, strata: Dict[str, List[FrameMetadata]]
    ) -> List[FrameMetadata]:
        """
        Sample frames from strata using proportional allocation.
        """
        total_frames = sum(len(frames) for frames in strata.values())

        if total_frames == 0:
            logger.warning("No frames available for sampling.")
            return []

        if total_frames <= self.target_sample_count:
            logger.info(f"Using all {total_frames} frames (below target)")
            sampled = [f for frames in strata.values() for f in frames]
            for f in sampled:
                if f.complexity_score >= self.thresholds["high"]:
                    f.stratum = "high_complexity"
                elif f.complexity_score >= self.thresholds["medium"]:
                    f.stratum = "medium_complexity"
                else:
                    f.stratum = "low_complexity"
            return sampled

        allocation: Dict[str, int] = {}
        for stratum_name, frames in strata.items():
            proportion = len(frames) / total_frames
            allocated = max(
                self.min_per_stratum,
                int(self.target_sample_count * proportion),
            )
            allocation[stratum_name] = min(allocated, len(frames))

        total_alloc = sum(allocation.values())
        if total_alloc > self.target_sample_count:
            reduction_factor = self.target_sample_count / total_alloc
            for stratum_name in allocation:
                allocation[stratum_name] = max(
                    self.min_per_stratum,
                    int(allocation[stratum_name] * reduction_factor),
                )

        sampled_frames: List[FrameMetadata] = []
        for stratum_name, frames in strata.items():
            sample_size = allocation[stratum_name]
            if sample_size >= len(frames):
                sampled = frames
            else:
                sampled = random.sample(frames, sample_size)

            for frame in sampled:
                frame.stratum = stratum_name

            sampled_frames.extend(sampled)
            logger.info(
                f"  {stratum_name}: sampled {len(sampled)}/{len(frames)} frames"
            )

        return sampled_frames


# ---------------------------------------------------------------------
# Frame Sampling Pipeline (Pages → Regions → Sampled Crops)
# ---------------------------------------------------------------------

class FrameSamplingPipeline:
    """
    Main pipeline for stratified frame sampling.
    - Discovers page images
    - Converts each into region-level candidates
    - Stratifies & samples
    - Exports cropped region frames
    """

    def __init__(
        self,
        input_dir: str = "./jobs",
        output_dir: str = "./dataset_samples",
        target_sample_count: int = 250,
        random_seed: int = 42,
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.target_sample_count = target_sample_count

        # Detect directory structure
        self.is_preview_structure = self._detect_structure_type()

        random.seed(random_seed)
        np.random.seed(random_seed)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "frames").mkdir(exist_ok=True)
        (self.output_dir / "metadata").mkdir(exist_ok=True)

        self.complexity_analyzer = VisualComplexityAnalyzer(grid_size=4)
        self.text_analyzer = TextDensityAnalyzer()
        self.sampler = StratifiedSampler(target_sample_count=target_sample_count)

        logger.info("Initialized Frame Sampling Pipeline")
        logger.info(f"  Input Dir: {self.input_dir}")
        logger.info(
            f"  Structure Type: {'preview_results' if self.is_preview_structure else 'jobs'}"
        )
        logger.info(f"  Output Dir: {self.output_dir}")
        logger.info(f"  Target Samples: {target_sample_count}")

    # --------------------------
    # Structure detection
    # --------------------------

    def _detect_structure_type(self) -> bool:
        """
        Detect if input directory is preview_results or jobs structure.
        Returns True if preview_results-like.
        """
        if self.input_dir.name == "preview_results" or "preview_" in str(
            self.input_dir
        ):
            return True

        preview_dirs = list(self.input_dir.glob("preview_*"))
        if preview_dirs:
            return True

        manifests = list(self.input_dir.glob("*/preview_manifest.json"))
        if manifests:
            return True

        return False

    # --------------------------
    # Public entry
    # --------------------------

    def run_sampling(self) -> SamplingManifest:
        """
        Run the complete sampling pipeline.
        """
        start_time = datetime.now()
        sampling_id = self._generate_sampling_id()

        logger.info("\n" + "=" * 60)
        logger.info(f"Starting Frame Sampling - ID: {sampling_id}")
        logger.info("=" * 60)

        # 1) Discover page-level frames (sources)
        logger.info("Step 1: Discovering page-level frames...")
        page_frames = self._discover_frames()
        logger.info(f"  Found {len(page_frames)} page frames")

        if len(page_frames) == 0:
            logger.error("No frames found! Check input directory structure.")
            raise ValueError("No frames discovered in input directory")

        # 2) Analyze complexity & generate region-level frames
        logger.info("Step 2: Analyzing pages & generating region-level frames...")
        region_frame_pool = self._analyze_all_frames(page_frames)
        logger.info(f"  Region-level frame candidates: {len(region_frame_pool)}")

        if len(region_frame_pool) == 0:
            logger.error("No region-level frames generated (all regions empty?)")
            raise ValueError("No region-level frames generated")
        # Dynamically set thresholds based on score distribution
        scores = [f.complexity_score for f in region_frame_pool if f.complexity_score > 0]
        if scores:
            q_med = float(np.quantile(scores, 0.5))   # median
            q_hi = float(np.quantile(scores, 0.8))    # 80th percentile

            # Ensure q_hi > q_med
            if q_hi <= q_med:
                q_hi = min(1.0, q_med + 0.05)

            self.sampler.thresholds = {
                "high": q_hi,
                "medium": q_med,
            }

            logger.info(
                f"Dynamic complexity thresholds set: "
                f"medium >= {q_med:.3f}, high >= {q_hi:.3f}"
            )
        else:
            logger.warning("All complexity scores are 0 – keeping default thresholds.")

        # 3) Stratify region-level frames
        logger.info("Step 3: Stratifying frames by complexity...")
        strata = self.sampler.stratify_frames(region_frame_pool)
        for stratum_name, frames in strata.items():
            logger.info(f"  {stratum_name}: {len(frames)} frames")

        # 4) Sample frames
        logger.info("Step 4: Sampling frames...")
        sampled_frames = self.sampler.sample_frames(strata)
        logger.info(f"  Sampled {len(sampled_frames)} frames")

        # 5) Export cropped frames
        logger.info("Step 5: Exporting cropped frames...")
        self._export_frames(sampled_frames, sampling_id)

        # 6) Manifest
        manifest = self._create_manifest(
            sampling_id,
            region_frame_pool,
            sampled_frames,
            strata,
            start_time,
        )

        manifest_path = self.output_dir / f"sampling_manifest_{sampling_id}.json"
        with open(manifest_path, "w") as f:
            json.dump(asdict(manifest), f, indent=2)

        logger.info("\n" + "=" * 60)
        logger.info("Sampling Complete!")
        logger.info(
            f"  Sampled: {manifest.actual_sample_count}/{manifest.total_available_frames} frames"
        )
        logger.info(f"  Manifest: {manifest_path}")
        logger.info(f"  Frames: {self.output_dir / 'frames'}")
        logger.info("=" * 60 + "\n")

        return manifest

    # --------------------------
    # Discovery (pages)
    # --------------------------

    def _discover_frames(self) -> List[FrameMetadata]:
        """
        Discover all available page-level frames from input directory.
        """
        if self.is_preview_structure:
            return self._discover_frames_preview()
        else:
            return self._discover_frames_jobs()

    def _discover_frames_preview(self) -> List[FrameMetadata]:
        """
        Discover frames from preview_results structure.

        preview_results/
          preview_{id}/
            before/
              {pdfname}_page_1.png
              {pdfname}_page_1.text.json
            after/
              ...
        """
        frame_pool: List[FrameMetadata] = []

        if self.input_dir.name.startswith("preview_"):
            preview_dirs = [self.input_dir]
        else:
            preview_dirs = list(self.input_dir.glob("preview_*"))

        for preview_dir in preview_dirs:
            if not preview_dir.is_dir():
                continue

            job_id = preview_dir.name

            for pdf_type in ["before", "after"]:
                type_dir = preview_dir / pdf_type
                if not type_dir.exists():
                    continue

                for img_path in sorted(type_dir.glob("*.png")):
                    text_json_path = img_path.with_suffix("").with_suffix(
                        ".text.json"
                    )

                    stem = img_path.stem  # {pdf_name}_page_1
                    if "_page_" in stem:
                        pdf_name = stem.rsplit("_page_", 1)[0]
                        page_num = 1
                    else:
                        pdf_name = stem
                        page_num = 1

                    frame_id = f"{job_id}_{pdf_type}_{pdf_name}_p{page_num}"

                    frame = FrameMetadata(
                        frame_id=frame_id,
                        job_id=job_id,
                        job_name=pdf_name,
                        pdf_type=pdf_type,
                        page_number=page_num,
                        image_path=str(img_path),
                        text_json_path=str(text_json_path)
                        if text_json_path.exists()
                        else "",
                        complexity_score=0.0,
                        stratum="",
                        regions=[],
                        sampled_at="",
                        sampling_reason="",
                        provenance={
                            "preview_dir": str(preview_dir),
                            "structure_type": "preview_results",
                            "discovered_at": datetime.now().isoformat(),
                        },
                    )

                    frame_pool.append(frame)

        return frame_pool

    def _discover_frames_jobs(self) -> List[FrameMetadata]:
        """
        Discover frames from jobs structure.

        jobs/
          {jobid_jobname}/
            before/pages/page_001.png
            before/pages/page_001.text.json
            after/pages/page_001.png
            ...
        """
        frame_pool: List[FrameMetadata] = []

        for job_dir in self.input_dir.iterdir():
            if not job_dir.is_dir():
                continue

            dir_name = job_dir.name
            if "_" in dir_name:
                job_id, job_name = dir_name.split("_", 1)
            else:
                job_id = dir_name
                job_name = dir_name

            for pdf_type in ["before", "after"]:
                pages_dir = job_dir / pdf_type / "pages"
                if not pages_dir.exists():
                    continue

                for img_path in sorted(pages_dir.glob("page_*.png")):
                    try:
                        page_num = int(img_path.stem.split("_")[1])
                    except Exception:
                        page_num = 1

                    text_json_path = pages_dir / f"page_{page_num:03d}.text.json"

                    frame_id = f"{job_id}_{pdf_type}_p{page_num}"

                    frame = FrameMetadata(
                        frame_id=frame_id,
                        job_id=job_id,
                        job_name=job_name,
                        pdf_type=pdf_type,
                        page_number=page_num,
                        image_path=str(img_path),
                        text_json_path=str(text_json_path)
                        if text_json_path.exists()
                        else "",
                        complexity_score=0.0,
                        stratum="",
                        regions=[],
                        sampled_at="",
                        sampling_reason="",
                        provenance={
                            "job_dir": str(job_dir),
                            "structure_type": "jobs",
                            "discovered_at": datetime.now().isoformat(),
                        },
                    )

                    frame_pool.append(frame)

        return frame_pool

    # --------------------------
    # Analysis (pages → regions)
    # --------------------------

    def _analyze_all_frames(
        self, page_frames: List[FrameMetadata]
    ) -> List[FrameMetadata]:
        """
        Analyze complexity for all pages and create region-level frames.

        Returns:
            region_frames: list of FrameMetadata, each representing one region.
        """
        region_frames: List[FrameMetadata] = []
        min_text_blocks_per_region = 3  # tweak this to control sparsity

        for i, page_frame in enumerate(page_frames):
            if (i + 1) % 10 == 0:
                logger.info(
                    f"    Analyzed {i + 1}/{len(page_frames)} page images..."
                )

            try:
                img_path = Path(page_frame.image_path)
                img = cv2.imread(str(img_path))
                if img is None:
                    raise ValueError(f"Could not load image {img_path}")

                height, width = img.shape[:2]

                # 1) Visual complexity into regions
                _, region_metrics = self.complexity_analyzer.analyze_frame(img_path)

                # 2) Text density per region
                if page_frame.text_json_path and Path(
                    page_frame.text_json_path
                ).exists():
                    region_metrics = self.text_analyzer.analyze_text_density(
                        Path(page_frame.text_json_path),
                        width,
                        height,
                        region_metrics,
                    )

                # 3) Convert regions → region-level frames
                for region in region_metrics:
                    if region.text_block_count < min_text_blocks_per_region:
                        continue

                    region_score = self.complexity_analyzer._compute_complexity_score(
                        region.complexity
                    )

                    region_frame_id = f"{page_frame.frame_id}_{region.region_id}"

                    region_frame = FrameMetadata(
                        frame_id=region_frame_id,
                        job_id=page_frame.job_id,
                        job_name=page_frame.job_name,
                        pdf_type=page_frame.pdf_type,
                        page_number=page_frame.page_number,
                        image_path=page_frame.image_path,  # still full page (cropped later)
                        text_json_path=page_frame.text_json_path,
                        complexity_score=region_score,
                        stratum="",
                        regions=[asdict(region)],  # single region
                        sampled_at="",
                        sampling_reason="",
                        provenance={
                            **page_frame.provenance,
                            "region_id": region.region_id,
                            "region_coords": {
                                "x": region.x,
                                "y": region.y,
                                "width": region.width,
                                "height": region.height,
                            },
                        },
                    )

                    region_frames.append(region_frame)

            except Exception as e:
                logger.warning(f"Error analyzing page {page_frame.frame_id}: {e}")

        logger.info(
            f"  Created {len(region_frames)} region-level frame candidates from {len(page_frames)} pages"
        )
        return region_frames

    # --------------------------
    # Export cropped frames
    # --------------------------

    def _export_frames(
        self, sampled_frames: List[FrameMetadata], sampling_id: str
    ) -> None:
        """
        Export sampled region-level frames as cropped PNGs + metadata.
        """
        frames_dir = self.output_dir / "frames"
        frames_dir.mkdir(exist_ok=True)

        for frame in sampled_frames:
            src_img = Path(frame.image_path)
            img = cv2.imread(str(src_img))
            if img is None:
                logger.warning(f"Could not load image for export: {src_img}")
                continue

            if not frame.regions:
                logger.warning(
                    f"No region info for frame {frame.frame_id}, skipping."
                )
                continue

            # Single region
            region = frame.regions[0]
            x = int(region["x"])
            y = int(region["y"])
            w = int(region["width"])
            h = int(region["height"])

            h_img, w_img = img.shape[:2]
            x = max(0, min(x, w_img - 1))
            y = max(0, min(y, h_img - 1))
            w = max(1, min(w, w_img - x))
            h = max(1, min(h, h_img - y))

            crop = img[y : y + h, x : x + w]

            dst_img = frames_dir / f"{frame.frame_id}.png"
            cv2.imwrite(str(dst_img), crop)

            frame.image_path = str(dst_img)
            frame.sampled_at = datetime.now().isoformat()
            frame.sampling_reason = f"stratified_sampling_{sampling_id}"

            metadata_path = self.output_dir / "metadata" / f"{frame.frame_id}.json"
            with open(metadata_path, "w") as f:
                json.dump(asdict(frame), f, indent=2)

    # --------------------------
    # Manifest
    # --------------------------

    def _create_manifest(
        self,
        sampling_id: str,
        region_frame_pool: List[FrameMetadata],
        sampled_frames: List[FrameMetadata],
        strata: Dict[str, List[FrameMetadata]],
        start_time: datetime,
    ) -> SamplingManifest:
        """
        Create sampling manifest summarizing the process.
        """
        stratum_dist = {
            "high_complexity": len(
                [f for f in sampled_frames if f.stratum == "high_complexity"]
            ),
            "medium_complexity": len(
                [f for f in sampled_frames if f.stratum == "medium_complexity"]
            ),
            "low_complexity": len(
                [f for f in sampled_frames if f.stratum == "low_complexity"]
            ),
        }

        if sampled_frames:
            scores = np.array([f.complexity_score for f in sampled_frames])
            complexity_dist = {
                "mean": float(np.mean(scores)),
                "median": float(np.median(scores)),
                "std": float(np.std(scores)),
                "min": float(np.min(scores)),
                "max": float(np.max(scores)),
            }
        else:
            complexity_dist = {
                "mean": 0.0,
                "median": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
            }

        manifest = SamplingManifest(
            sampling_id=sampling_id,
            created_at=datetime.now().isoformat(),
            total_available_frames=len(region_frame_pool),
            target_sample_count=self.target_sample_count,
            actual_sample_count=len(sampled_frames),
            sampling_strategy="stratified_by_complexity_regions",
            stratification_criteria={
                "complexity_thresholds": self.sampler.thresholds,
                "min_per_stratum": self.sampler.min_per_stratum,
                "grid_size": self.complexity_analyzer.grid_size,
                "input_structure_type": "preview_results"
                if self.is_preview_structure
                else "jobs",
            },
            frames=sampled_frames,
            stratum_distribution=stratum_dist,
            complexity_distribution=complexity_dist,
            warnings=[],
        )

        return manifest

    # --------------------------
    # Utils
    # --------------------------

    def _generate_sampling_id(self) -> str:
        content = f"sampling_{datetime.now().isoformat()}"
        return hashlib.md5(content.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------

if __name__ == "__main__":
    input_dir = "./jobs"
    output_dir = "./dataset_samples"
    target_count = 250

    if len(sys.argv) > 1:
        input_dir = sys.argv[1]
    if len(sys.argv) > 2:
        output_dir = sys.argv[2]
    if len(sys.argv) > 3:
        target_count = int(sys.argv[3])

    pipeline = FrameSamplingPipeline(
        input_dir=input_dir,
        output_dir=output_dir,
        target_sample_count=target_count,
    )

    manifest = pipeline.run_sampling()

    print("\n" + "=" * 60)
    print("Sampling Statistics:")
    print("=" * 60)
    print(f"Total Region Candidates: {manifest.total_available_frames}")
    print(f"Target Sample: {manifest.target_sample_count}")
    print(f"Actual Sample: {manifest.actual_sample_count}")
    print("\nStratum Distribution:")
    for stratum, count in manifest.stratum_distribution.items():
        print(f"  {stratum}: {count}")
    print("\nComplexity Distribution:")
    for metric, value in manifest.complexity_distribution.items():
        print(f"  {metric}: {value:.4f}")
    print("=" * 60 + "\n")


# python3 stratified_sampling.py preview_results/preview_1765275166.035938

"""
Stratified Sampling Pipeline for Map Symbol Detection Dataset
Analyzes extracted images and text data to create a diverse training set
"""

import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
from collections import Counter
import shutil

class MapDatasetSampler:
    """
    Implements stratified sampling for map symbol detection dataset creation
    """
    
    def __init__(self, preview_results_dir: str, output_dir: str = "./sampled_dataset"):
        self.preview_dir = Path(preview_results_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize tracking
        self.image_metadata = []
        
    def analyze_all_images(self):
        """
        Analyze all extracted images and their text data
        Returns metadata for stratification
        """
        print("🔍 Analyzing all extracted images...")
        
        for pdf_type in ["before", "after"]:
            type_dir = self.preview_dir / pdf_type
            
            if not type_dir.exists():
                print(f"⚠️  Directory not found: {type_dir}")
                continue
            
            # Process each image-text pair
            for img_path in sorted(type_dir.glob("*.png")):
                text_json_path = img_path.with_suffix('.text.json')
                
                if not text_json_path.exists():
                    print(f"⚠️  Missing text data for {img_path.name}")
                    continue
                
                # Load text data
                with open(text_json_path, 'r') as f:
                    text_data = json.load(f)
                
                # Load image
                img = cv2.imread(str(img_path))
                
                # Calculate metrics
                metrics = self._calculate_image_metrics(img, text_data)
                
                self.image_metadata.append({
                    'image_path': str(img_path),
                    'text_json_path': str(text_json_path),
                    'pdf_type': pdf_type,
                    'pdf_name': text_data['pdf_name'],
                    **metrics
                })
        
        # Convert to DataFrame for easier analysis
        self.df = pd.DataFrame(self.image_metadata)
        
        print(f"✅ Analyzed {len(self.df)} images")
        print(f"   Before: {len(self.df[self.df['pdf_type']=='before'])}")
        print(f"   After: {len(self.df[self.df['pdf_type']=='after'])}")
        
        return self.df
    
    def _calculate_image_metrics(self, img: np.ndarray, text_data: dict) -> dict:
        """
        Calculate metrics for stratification:
        - Visual complexity (edge density, color variance)
        - Text density (symbols/labels per area)
        - Symbol indicators (keywords in text)
        """
        height, width = img.shape[:2]
        area = height * width
        
        # 1. Visual Complexity Metrics
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Edge density
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.count_nonzero(edges) / area
        
        # Color variance
        color_std = np.std(img)
        
        # 2. Text Density Metrics
        text_blocks = text_data.get('text_blocks', [])
        text_block_count = len(text_blocks)
        text_density = text_block_count / (area / 10000)  # per 100x100 pixel area
        
        # 3. Symbol Indicators (from your meeting notes)
        symbol_keywords = {
            'equalizer': 0,
            'amplifier': 0,
            'tap': 0,
            'node': 0,
            'splitter': 0,
            'splice': 0,
            'cable': 0
        }
        
        # Count keyword occurrences in text
        all_text = ' '.join([tb['text'].lower() for tb in text_blocks])
        for keyword in symbol_keywords:
            symbol_keywords[keyword] = all_text.count(keyword)
        
        total_symbol_mentions = sum(symbol_keywords.values())
        
        # 4. Detect numeric labels (like "20-tap", "11-tap")
        numeric_label_count = sum(1 for tb in text_blocks 
                                   if any(char.isdigit() for char in tb['text']))
        
        return {
            'edge_density': round(edge_density, 6),
            'color_std': round(color_std, 2),
            'text_block_count': text_block_count,
            'text_density': round(text_density, 4),
            'numeric_label_count': numeric_label_count,
            'symbol_mention_count': total_symbol_mentions,
            **{f'has_{k}': (v > 0) for k, v in symbol_keywords.items()},
            'complexity_score': round(edge_density * 10000 + color_std, 2)
        }
    
    def stratified_sample(self, 
                         target_count: int = 250,
                         min_complexity: float = None,
                         ensure_symbol_coverage: bool = True) -> pd.DataFrame:
        """
        Perform stratified sampling to select diverse images
        
        Args:
            target_count: Number of images to sample (default 250)
            min_complexity: Minimum complexity score threshold
            ensure_symbol_coverage: Ensure all symbol types are represented
        """
        print(f"\n📊 Performing stratified sampling (target: {target_count} images)...")
        
        df = self.df.copy()
        
        # 1. Filter by complexity if specified
        if min_complexity:
            df = df[df['complexity_score'] >= min_complexity]
            print(f"   After complexity filter: {len(df)} images")
        
        # 2. Create stratification bins
        # Bin by complexity quartiles
        df['complexity_bin'] = pd.qcut(df['complexity_score'], 
                                        q=4, 
                                        labels=['low', 'medium', 'high', 'very_high'],
                                        duplicates='drop')
        
        # Bin by text density
        df['density_bin'] = pd.qcut(df['text_density'], 
                                     q=3, 
                                     labels=['sparse', 'medium', 'dense'],
                                     duplicates='drop')
        
        # 3. Stratified sampling
        sampled_frames = []
        
        # Calculate samples per stratum
        strata = df.groupby(['complexity_bin', 'density_bin', 'pdf_type'])
        samples_per_stratum = max(1, target_count // len(strata))
        
        for (comp, dens, ptype), group in strata:
            n_samples = min(samples_per_stratum, len(group))
            
            # Priority sampling: prefer images with symbol mentions
            if ensure_symbol_coverage:
                # Sort by symbol mentions (descending) and sample
                group_sorted = group.sort_values('symbol_mention_count', ascending=False)
                samples = group_sorted.head(n_samples)
            else:
                samples = group.sample(n=n_samples, random_state=42)
            
            sampled_frames.append(samples)
            print(f"   {comp}/{dens}/{ptype}: sampled {n_samples}/{len(group)}")
        
        # 4. Combine samples
        sampled_df = pd.concat(sampled_frames, ignore_index=True)
        
        # 5. If we haven't reached target, add high-priority images
        if len(sampled_df) < target_count:
            remaining = target_count - len(sampled_df)
            
            # Get images not yet sampled, sorted by priority
            not_sampled = df[~df['image_path'].isin(sampled_df['image_path'])]
            not_sampled_sorted = not_sampled.sort_values(
                ['symbol_mention_count', 'complexity_score'], 
                ascending=[False, False]
            )
            
            additional = not_sampled_sorted.head(remaining)
            sampled_df = pd.concat([sampled_df, additional], ignore_index=True)
            print(f"   Added {len(additional)} high-priority images")
        
        print(f"\n✅ Sampled {len(sampled_df)} images")
        print(f"   Distribution:")
        print(f"   - Before: {len(sampled_df[sampled_df['pdf_type']=='before'])}")
        print(f"   - After: {len(sampled_df[sampled_df['pdf_type']=='after'])}")
        
        # Symbol coverage report
        symbol_cols = [col for col in sampled_df.columns if col.startswith('has_')]
        print(f"\n   Symbol Coverage:")
        for col in symbol_cols:
            count = sampled_df[col].sum()
            symbol_name = col.replace('has_', '')
            print(f"   - {symbol_name}: {count} images")
        
        return sampled_df
    
    def export_sampled_dataset(self, sampled_df: pd.DataFrame, version: str = "v1.0"):
        """
        Export sampled images to organized directory structure for Roboflow
        """
        print(f"\n📦 Exporting sampled dataset (version: {version})...")
        
        # Create version directory
        version_dir = self.output_dir / version
        images_dir = version_dir / "images"
        metadata_dir = version_dir / "metadata"
        
        images_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy selected images
        for idx, row in sampled_df.iterrows():
            src_img = Path(row['image_path'])
            src_json = Path(row['text_json_path'])
            
            # Create unique filename
            pdf_stem = Path(row['pdf_name']).stem
            dst_img = images_dir / f"{row['pdf_type']}_{pdf_stem}_page1.png"
            dst_json = metadata_dir / f"{row['pdf_type']}_{pdf_stem}_page1.json"
            
            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_json, dst_json)
        
        # Save sampling manifest
        manifest = {
            'version': version,
            'created_at': pd.Timestamp.now().isoformat(),
            'total_images': len(sampled_df),
            'before_count': len(sampled_df[sampled_df['pdf_type']=='before']),
            'after_count': len(sampled_df[sampled_df['pdf_type']=='after']),
            'sampling_method': 'stratified',
            'stratification_factors': ['complexity_score', 'text_density', 'pdf_type'],
            'images': sampled_df.to_dict(orient='records')
        }
        
        manifest_path = version_dir / "sampling_manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        # Save summary statistics
        summary_path = version_dir / "dataset_summary.txt"
        with open(summary_path, 'w') as f:
            f.write(f"Dataset Version: {version}\n")
            f.write(f"Total Images: {len(sampled_df)}\n")
            f.write(f"Created: {pd.Timestamp.now()}\n\n")
            
            f.write("=== Distribution ===\n")
            f.write(sampled_df['pdf_type'].value_counts().to_string())
            f.write("\n\n")
            
            f.write("=== Complexity Distribution ===\n")
            f.write(sampled_df['complexity_bin'].value_counts().to_string())
            f.write("\n\n")
            
            f.write("=== Statistics ===\n")
            f.write(sampled_df[['edge_density', 'text_density', 'complexity_score']].describe().to_string())
        
        print(f"✅ Dataset exported to: {version_dir}")
        print(f"   Images: {images_dir}")
        print(f"   Metadata: {metadata_dir}")
        print(f"   Manifest: {manifest_path}")
        
        return version_dir
    
    def generate_qa_report(self, sampled_df: pd.DataFrame):
        """
        Generate QA report for annotation planning
        """
        print("\n📋 Generating QA Report...")
        
        report = {
            'total_images': len(sampled_df),
            'avg_text_blocks_per_image': sampled_df['text_block_count'].mean(),
            'avg_complexity_score': sampled_df['complexity_score'].mean(),
            'complexity_range': {
                'min': sampled_df['complexity_score'].min(),
                'max': sampled_df['complexity_score'].max()
            },
            'symbol_coverage': {},
            'annotation_time_estimate_hours': len(sampled_df) * 0.25  # 15 min per image
        }
        
        # Symbol coverage
        symbol_cols = [col for col in sampled_df.columns if col.startswith('has_')]
        for col in symbol_cols:
            symbol = col.replace('has_', '')
            report['symbol_coverage'][symbol] = int(sampled_df[col].sum())
        
        print(f"\n📊 QA Report:")
        print(f"   Total images: {report['total_images']}")
        print(f"   Avg text blocks: {report['avg_text_blocks_per_image']:.1f}")
        print(f"   Complexity range: {report['complexity_range']['min']:.1f} - {report['complexity_range']['max']:.1f}")
        print(f"   Estimated annotation time: {report['annotation_time_estimate_hours']:.1f} hours")
        print(f"\n   Symbol Coverage:")
        for symbol, count in report['symbol_coverage'].items():
            print(f"   - {symbol}: {count} images")
        
        return report


# Usage Example
if __name__ == "__main__":
    # Initialize sampler with your preview results
    sampler = MapDatasetSampler(
        preview_results_dir="./preview_results/preview_1765779679.764223"  # Update with your job_id
    )
    
    # Step 1: Analyze all images
    df = sampler.analyze_all_images()
    
    # Step 2: Perform stratified sampling (target 200-300 images)
    sampled_df = sampler.stratified_sample(
        target_count=250,
        min_complexity=None,  # Set threshold if needed
        ensure_symbol_coverage=True
    )
    
    # Step 3: Export for annotation
    version_dir = sampler.export_sampled_dataset(sampled_df, version="v1.0")
    
    # Step 4: Generate QA report
    qa_report = sampler.generate_qa_report(sampled_df)
    
    print("\n✅ Sampling pipeline complete!")
    print(f"📁 Next: Upload images from {version_dir}/images to Roboflow")
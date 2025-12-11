"""
Filesystem Watch Mode for PDF Ingestion Pipeline

Monitors a watch directory for new job folders and automatically processes them.

Directory structure expected:
watch_dir/
  job_folder_1/
    before.pdf
    after.pdf
  job_folder_2/
    before.pdf
    after.pdf
"""

import time
import logging
from pathlib import Path
from typing import Set, Optional
from datetime import datetime
import json
import shutil

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileSystemEvent

from pdf_ingest_main import PDFIngestionPipeline


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class JobFolderHandler(FileSystemEventHandler):
    """
    Handler for filesystem events in watch directory
    """
    
    def __init__(self, 
                 pipeline: PDFIngestionPipeline,
                 watch_dir: Path,
                 processed_file: Path,
                 min_file_age_seconds: int = 5):
        """
        Initialize the handler
        
        Args:
            pipeline: PDFIngestionPipeline instance
            watch_dir: Directory to watch
            processed_file: File to track processed jobs
            min_file_age_seconds: Minimum file age before processing (to avoid partial files)
        """
        self.pipeline = pipeline
        self.watch_dir = watch_dir
        self.processed_file = processed_file
        self.min_file_age_seconds = min_file_age_seconds
        
        # Load processed jobs
        self.processed_jobs: Set[str] = self._load_processed_jobs()
        
        logger.info(f"Initialized JobFolderHandler - watching: {watch_dir}")
    
    def on_created(self, event: FileSystemEvent):
        """Called when a file or directory is created"""
        if event.is_directory:
            # Give system time to finish copying files
            time.sleep(self.min_file_age_seconds)
            self._process_job_folder(Path(event.src_path))
    
    def on_modified(self, event: FileSystemEvent):
        """Called when a file or directory is modified"""
        if event.is_directory:
            # Check if this is a new complete job folder
            time.sleep(self.min_file_age_seconds)
            self._process_job_folder(Path(event.src_path))
    
    def _process_job_folder(self, job_folder: Path):
        """
        Process a job folder if it contains before.pdf and after.pdf
        
        Args:
            job_folder: Path to potential job folder
        """
        try:
            # Skip if already processed
            if job_folder.name in self.processed_jobs:
                return
            
            # Check if folder contains required PDFs
            before_pdf = job_folder / "before.pdf"
            after_pdf = job_folder / "after.pdf"
            
            if not before_pdf.exists() or not after_pdf.exists():
                logger.debug(f"Folder {job_folder.name} doesn't contain both PDFs yet")
                return
            
            # Check file age (ensure files are completely written)
            before_age = time.time() - before_pdf.stat().st_mtime
            after_age = time.time() - after_pdf.stat().st_mtime
            
            if before_age < self.min_file_age_seconds or after_age < self.min_file_age_seconds:
                logger.debug(f"Files in {job_folder.name} are too recent, waiting...")
                return
            
            logger.info(f"\n{'='*60}")
            logger.info(f"New job folder detected: {job_folder.name}")
            logger.info(f"{'='*60}")
            
            # Process the job
            job_name = job_folder.name
            job_id, manifest = self.pipeline.process_job(
                before_pdf_path=str(before_pdf),
                after_pdf_path=str(after_pdf),
                job_name=job_name
            )
            
            # Mark as processed
            self.processed_jobs.add(job_folder.name)
            self._save_processed_jobs()
            
            # Create completion marker
            completion_marker = job_folder / ".processed"
            with open(completion_marker, 'w') as f:
                json.dump({
                    "job_id": job_id,
                    "job_name": job_name,
                    "processed_at": datetime.now().isoformat(),
                    "output_directory": str(self.pipeline.output_base_dir / f"{job_id}_{job_name}"),
                    "status": "completed"
                }, f, indent=2)
            
            logger.info(f"\n{'='*60}")
            logger.info(f"Job Processing Complete: {job_name}")
            logger.info(f"Job ID: {job_id}")
            logger.info(f"Output: {self.pipeline.output_base_dir / f'{job_id}_{job_name}'}")
            logger.info(f"Overall Quality: {manifest.overall_quality}")
            logger.info(f"{'='*60}\n")
            
        except Exception as e:
            logger.error(f"Error processing job folder {job_folder.name}: {str(e)}", exc_info=True)
            
            # Create error marker
            error_marker = job_folder / ".error"
            with open(error_marker, 'w') as f:
                json.dump({
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                }, f, indent=2)
    
    def _load_processed_jobs(self) -> Set[str]:
        """Load list of already processed jobs"""
        if self.processed_file.exists():
            try:
                with open(self.processed_file, 'r') as f:
                    data = json.load(f)
                    return set(data.get("processed_jobs", []))
            except Exception as e:
                logger.warning(f"Error loading processed jobs file: {e}")
        
        return set()
    
    def _save_processed_jobs(self):
        """Save list of processed jobs"""
        try:
            with open(self.processed_file, 'w') as f:
                json.dump({
                    "processed_jobs": list(self.processed_jobs),
                    "last_updated": datetime.now().isoformat()
                }, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving processed jobs file: {e}")


class FilesystemWatchMode:
    """
    Main class for filesystem watch mode
    """
    
    def __init__(self,
                 watch_dir: str = "./watch",
                 output_dir: str = "./jobs",
                 target_dpi: int = 300):
        """
        Initialize filesystem watch mode
        
        Args:
            watch_dir: Directory to watch for new jobs
            output_dir: Directory for processed job outputs
            target_dpi: Target DPI for image rendering
        """
        self.watch_dir = Path(watch_dir)
        self.output_dir = Path(output_dir)
        self.target_dpi = target_dpi
        
        # Create directories
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize pipeline
        self.pipeline = PDFIngestionPipeline(
            output_base_dir=str(self.output_dir),
            target_dpi=self.target_dpi
        )
        
        # Processed jobs tracking file
        self.processed_file = self.watch_dir / ".processed_jobs.json"
        
        # Create event handler
        self.event_handler = JobFolderHandler(
            pipeline=self.pipeline,
            watch_dir=self.watch_dir,
            processed_file=self.processed_file
        )
        
        # Create observer
        self.observer = Observer()
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Filesystem Watch Mode Initialized")
        logger.info(f"{'='*60}")
        logger.info(f"Watch Directory: {self.watch_dir.absolute()}")
        logger.info(f"Output Directory: {self.output_dir.absolute()}")
        logger.info(f"Target DPI: {self.target_dpi}")
        logger.info(f"{'='*60}\n")
    
    def start(self):
        """
        Start watching the directory
        """
        logger.info("Starting filesystem watch mode...")
        logger.info(f"Watching: {self.watch_dir.absolute()}")
        logger.info("Place job folders with before.pdf and after.pdf to process")
        logger.info("Press Ctrl+C to stop\n")
        
        # Schedule observer
        self.observer.schedule(
            self.event_handler,
            str(self.watch_dir),
            recursive=False
        )
        
        # Start observer
        self.observer.start()
        
        try:
            # Process any existing folders on startup
            self._process_existing_folders()
            
            # Keep running
            while True:
                time.sleep(1)
                
        except KeyboardInterrupt:
            logger.info("\nShutting down filesystem watch mode...")
            self.observer.stop()
        
        self.observer.join()
        logger.info("Filesystem watch mode stopped")
    
    def _process_existing_folders(self):
        """
        Process any existing job folders that weren't processed yet
        """
        logger.info("Checking for existing job folders...")
        
        for item in self.watch_dir.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                # Check if already processed
                if (item / ".processed").exists() or (item / ".error").exists():
                    continue
                
                # Try to process
                self.event_handler._process_job_folder(item)


def create_sample_job_folder(watch_dir: Path, job_name: str, before_pdf: str, after_pdf: str):
    """
    Helper function to create a sample job folder
    
    Args:
        watch_dir: Watch directory
        job_name: Name for the job folder
        before_pdf: Path to before PDF
        after_pdf: Path to after PDF
    """
    job_folder = watch_dir / job_name
    job_folder.mkdir(parents=True, exist_ok=True)
    
    # Copy PDFs
    shutil.copy(before_pdf, job_folder / "before.pdf")
    shutil.copy(after_pdf, job_folder / "after.pdf")
    
    logger.info(f"Created sample job folder: {job_folder}")


# Main entry point
if __name__ == "__main__":
    import sys
    
    # Parse command line arguments
    watch_dir = "./watch"
    output_dir = "./jobs"
    target_dpi = 300
    
    if len(sys.argv) > 1:
        watch_dir = sys.argv[1]
    if len(sys.argv) > 2:
        output_dir = sys.argv[2]
    if len(sys.argv) > 3:
        target_dpi = int(sys.argv[3])
    
    # Create and start watch mode
    watch_mode = FilesystemWatchMode(
        watch_dir=watch_dir,
        output_dir=output_dir,
        target_dpi=target_dpi
    )
    
    watch_mode.start()
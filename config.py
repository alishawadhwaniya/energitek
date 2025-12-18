"""
Configuration file for Network Map Comparison System
Centralized settings for easy customization
"""

import os
from pathlib import Path

class Config:
    """Main configuration class"""
    
    # ========================================
    # ROBOFLOW API SETTINGS
    # ========================================
    ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "IkWxvblb45hY3NrtrvpS")
    ROBOFLOW_MODEL_ID = "network-map-symbols/2"
    ROBOFLOW_API_URL = f"https://detect.roboflow.com/{ROBOFLOW_MODEL_ID}"
    
    # ========================================
    # DETECTION SETTINGS
    # ========================================
    # Confidence threshold for detections (0.0 - 1.0)
    # Lower = more detections (but more false positives)
    # Higher = fewer detections (but more accurate)
    DETECTION_CONFIDENCE_THRESHOLD = 0.25
    
    # IoU threshold for Non-Maximum Suppression
    DETECTION_IOU_THRESHOLD = 0.45
    
    # Maximum distance (pixels) to associate text with symbols
    TEXT_ASSOCIATION_THRESHOLD = 100.0
    
    # ========================================
    # COMPARISON SETTINGS
    # ========================================
    # Maximum distance (pixels) to consider symbols as "same location"
    # in before/after comparison
    SYMBOL_MATCHING_THRESHOLD = 50.0
    
    # ========================================
    # PDF PROCESSING SETTINGS
    # ========================================
    # DPI for PDF rendering
    # Higher = better quality but larger files and slower processing
    TARGET_DPI = 150
    
    # Page to extract from PDFs (1-indexed)
    PAGE_TO_EXTRACT = 1
    
    # OCR configuration
    TESSERACT_CONFIG = '--psm 6'  # Assume uniform text block
    TESSERACT_MIN_CONFIDENCE = 0  # Minimum confidence for OCR results
    
    # ========================================
    # DIRECTORY SETTINGS
    # ========================================
    BASE_DIR = Path(__file__).parent
    
    # Input directories
    BEFORE_PDF_DIR = BASE_DIR / "before"
    AFTER_PDF_DIR = BASE_DIR / "after"
    
    # Output directories
    OUTPUT_BASE_DIR = BASE_DIR / "jobs"
    TEMP_UPLOAD_DIR = BASE_DIR / "temp_uploads"
    PREVIEW_RESULTS_DIR = BASE_DIR / "preview_results"
    
    # ========================================
    # API SETTINGS
    # ========================================
    API_HOST = "0.0.0.0"
    API_PORT = 8000
    API_RELOAD = True
    API_LOG_LEVEL = "info"
    
    # CORS settings
    CORS_ALLOW_ORIGINS = ["*"]
    CORS_ALLOW_CREDENTIALS = True
    CORS_ALLOW_METHODS = ["*"]
    CORS_ALLOW_HEADERS = ["*"]
    
    # ========================================
    # JOB PROCESSING SETTINGS
    # ========================================
    # Maximum time (seconds) to wait for job completion
    MAX_JOB_TIMEOUT = 3600  # 1 hour
    
    # Polling interval (seconds) for job status checks
    JOB_POLL_INTERVAL = 5
    
    # Auto-cleanup of old jobs (days)
    AUTO_CLEANUP_DAYS = 7
    
    # ========================================
    # VISUALIZATION SETTINGS
    # ========================================
    # Colors for different symbol types (BGR format for OpenCV)
    VISUALIZATION_COLORS = {
        "amplifier": (0, 255, 0),      # Green
        "tap": (255, 0, 0),            # Blue
        "node": (0, 0, 255),           # Red
        "splitter": (255, 255, 0),     # Cyan
        "power": (255, 0, 255),        # Magenta
        "supply": (255, 0, 255),       # Magenta
        "equalizer": (0, 165, 255),    # Orange
        "booster": (0, 255, 255),      # Yellow
        "terminator": (128, 0, 128),   # Purple
        "splice": (0, 128, 128),       # Teal
        "default": (255, 255, 255)     # White
    }
    
    # Line thickness for bounding boxes
    BBOX_THICKNESS = 2
    
    # Font settings for labels
    LABEL_FONT_SCALE = 0.5
    LABEL_FONT_THICKNESS = 1
    
    # ========================================
    # CALLOUT RULES CONFIGURATION
    # ========================================
    # Enable/disable specific callout rules
    ENABLE_CALLOUT_RULES = {
        "equalizer_removal": True,      # J callout
        "amplifier_upgrade": True,      # A callout
        "tap_change": True,             # E callout
        "node_upgrade": True,           # UPGRADE_NODE
        "splitter_change": True,        # G callout
        "power_supply_upgrade": True,   # UPGRADE_POWER_SUPPLY
        "booster_addition": True,       # H callout
        "terminator_change": True,      # ADD_TERM / REMOVE_TERM
    }
    
    # Power supply current threshold (%)
    POWER_SUPPLY_CURRENT_THRESHOLD = 0.80  # 80%
    
    # ========================================
    # LOGGING SETTINGS
    # ========================================
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
    LOG_LEVEL = "INFO"
    
    # ========================================
    # HELPER METHODS
    # ========================================
    @classmethod
    def create_directories(cls):
        """Create necessary directories if they don't exist"""
        dirs = [
            cls.BEFORE_PDF_DIR,
            cls.AFTER_PDF_DIR,
            cls.OUTPUT_BASE_DIR,
            cls.TEMP_UPLOAD_DIR,
            cls.PREVIEW_RESULTS_DIR
        ]
        
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)
        
        print(f"✓ Directories created/verified:")
        for directory in dirs:
            print(f"  - {directory}")
    
    @classmethod
    def validate_configuration(cls):
        """Validate configuration settings"""
        errors = []
        
        # Check Roboflow API key
        if not cls.ROBOFLOW_API_KEY or cls.ROBOFLOW_API_KEY == "YOUR_API_KEY_HERE":
            errors.append("Roboflow API key not configured")
        
        # Check thresholds
        if not 0.0 <= cls.DETECTION_CONFIDENCE_THRESHOLD <= 1.0:
            errors.append("Detection confidence threshold must be between 0.0 and 1.0")
        
        if cls.TARGET_DPI < 72:
            errors.append("Target DPI should be at least 72")
        
        if cls.SYMBOL_MATCHING_THRESHOLD <= 0:
            errors.append("Symbol matching threshold must be positive")
        
        if errors:
            print("⚠ Configuration warnings:")
            for error in errors:
                print(f"  - {error}")
            return False
        
        print("✓ Configuration validated successfully")
        return True
    
    @classmethod
    def print_configuration(cls):
        """Print current configuration"""
        print("\n" + "="*60)
        print("NETWORK MAP COMPARISON SYSTEM - CONFIGURATION")
        print("="*60)
        
        print("\n🔧 Detection Settings:")
        print(f"  Model ID: {cls.ROBOFLOW_MODEL_ID}")
        print(f"  Confidence threshold: {cls.DETECTION_CONFIDENCE_THRESHOLD}")
        print(f"  IoU threshold: {cls.DETECTION_IOU_THRESHOLD}")
        print(f"  Text association threshold: {cls.TEXT_ASSOCIATION_THRESHOLD}px")
        
        print("\n📊 Comparison Settings:")
        print(f"  Symbol matching threshold: {cls.SYMBOL_MATCHING_THRESHOLD}px")
        
        print("\n📄 PDF Processing:")
        print(f"  Target DPI: {cls.TARGET_DPI}")
        print(f"  Page to extract: {cls.PAGE_TO_EXTRACT}")
        
        print("\n📁 Directories:")
        print(f"  Before PDFs: {cls.BEFORE_PDF_DIR}")
        print(f"  After PDFs: {cls.AFTER_PDF_DIR}")
        print(f"  Output: {cls.OUTPUT_BASE_DIR}")
        
        print("\n🌐 API Settings:")
        print(f"  Host: {cls.API_HOST}")
        print(f"  Port: {cls.API_PORT}")
        print(f"  Reload: {cls.API_RELOAD}")
        
        print("\n" + "="*60 + "\n")

# ========================================
# ENVIRONMENT-SPECIFIC CONFIGURATIONS
# ========================================

class DevelopmentConfig(Config):
    """Configuration for development environment"""
    API_RELOAD = True
    LOG_LEVEL = "DEBUG"
    AUTO_CLEANUP_DAYS = 1

class ProductionConfig(Config):
    """Configuration for production environment"""
    API_RELOAD = False
    LOG_LEVEL = "INFO"
    AUTO_CLEANUP_DAYS = 30
    DETECTION_CONFIDENCE_THRESHOLD = 0.30  # Higher confidence for production

class TestingConfig(Config):
    """Configuration for testing environment"""
    DETECTION_CONFIDENCE_THRESHOLD = 0.15  # Lower for testing
    SYMBOL_MATCHING_THRESHOLD = 75.0
    AUTO_CLEANUP_DAYS = 0  # Immediate cleanup

# ========================================
# CONFIGURATION LOADER
# ========================================

def load_config(environment: str = "development") -> Config:
    """
    Load configuration based on environment
    
    Args:
        environment: "development", "production", or "testing"
        
    Returns:
        Configuration object
    """
    configs = {
        "development": DevelopmentConfig,
        "production": ProductionConfig,
        "testing": TestingConfig
    }
    
    config_class = configs.get(environment.lower(), Config)
    
    # Create directories
    config_class.create_directories()
    
    # Validate configuration
    config_class.validate_configuration()
    
    return config_class

# Example usage
if __name__ == "__main__":
    # Load development config
    config = load_config("development")
    
    # Print configuration
    config.print_configuration()
    
    # Test environment variable override
    print("\n🔑 Testing environment variable override:")
    print(f"  ROBOFLOW_API_KEY from env: {os.getenv('ROBOFLOW_API_KEY', 'Not set')}")
    print(f"  Using: {config.ROBOFLOW_API_KEY}")
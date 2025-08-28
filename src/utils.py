"""Utility functions for the sentiment analysis project."""
import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, Union

import joblib

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
RANDOM_SEED = 42

# Project directories
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
MODELS_DIR = PROJECT_ROOT / 'models'
REPORTS_DIR = PROJECT_ROOT / 'reports'
FIGURE_DIR = REPORTS_DIR / 'figures'

# Ensure required directories exist
for directory in [MODELS_DIR, FIGURE_DIR, DATA_DIR / 'processed']:
    directory.mkdir(parents=True, exist_ok=True)

def save_metrics(metrics: Dict[str, Any], filename: str = 'metrics.json') -> None:
    """Save evaluation metrics to a JSON file.
    
    Args:
        metrics: Dictionary containing metrics to save
        filename: Name of the output file (default: 'metrics.json')
    """
    filepath = REPORTS_DIR / filename
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"Metrics saved to {filepath}")

def save_model(model: Any, filename: str) -> None:
    """Save a trained model to disk.
    
    Args:
        model: Trained model to save
        filename: Name of the output file (should end with .joblib)
    """
    filepath = MODELS_DIR / filename
    joblib.dump(model, filepath)
    logger.info(f"Model saved to {filepath}")

def load_model(filename: str) -> Any:
    """Load a trained model from disk.
    
    Args:
        filename: Name of the model file to load
        
    Returns:
        Loaded model
    """
    filepath = MODELS_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    return joblib.load(filepath)

def save_figure(fig, filename: str) -> None:
    """Save a matplotlib figure to disk.
    
    Args:
        fig: Matplotlib figure to save
        filename: Name of the output file (should include extension, e.g., '.png')
    """
    filepath = FIGURE_DIR / filename
    fig.savefig(filepath, bbox_inches='tight', dpi=300)
    logger.info(f"Figure saved to {filepath}")

def get_data_path(filename: str = None, raw: bool = False) -> Path:
    """Get the full path to a data file.
    
    Args:
        filename: Name of the data file
        raw: If True, look in raw data directory, otherwise in processed
        
    Returns:
        Full path to the data file
    """
    if raw:
        return DATA_DIR / 'raw' / filename if filename else DATA_DIR / 'raw'
    return DATA_DIR / 'processed' / filename if filename else DATA_DIR / 'processed'

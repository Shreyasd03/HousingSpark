#!/usr/bin/env python3
"""
Path Configuration Module - Centralized data path management.

This module defines all data storage paths for the housing market data pipeline,
following the medallion architecture pattern (Bronze → Silver → Gold).

The paths are relative to the project root and work regardless of where
the scripts are executed from.

Data Layer Structure:
- Raw: Original TSV files from data sources
- Bronze: Initial structured data (Parquet format)
- Silver: Cleaned and validated data (Delta/Parquet format)
- Gold: Feature-engineered data ready for ML (Parquet format)
"""

from pathlib import Path

# Project root directory - works regardless of execution location
ROOT = Path(__file__).resolve().parents[1]

# Data layer paths following medallion architecture
RAW_FILE   = ROOT / "data" / "raw"   / "zip_code_market_tracker.tsv000"
BRONZE_DIR = ROOT / "data" / "bronze" / "zip_code_market_tracker"
SILVER_DIR = ROOT / "data" / "silver" / "zip_code_market_tracker"
GOLD_DIR   = ROOT / "data" / "gold"   / "zip_code_market_tracker_features"

def as_posix(p: Path) -> str:
    """
    Convert Path object to absolute forward-slash path string.
    
    This is required for Spark compatibility on Windows systems,
    as Spark expects forward slashes in file paths.
    
    Args:
        p: Path object to convert
        
    Returns:
        Absolute path string with forward slashes
    """
    return str(p.resolve().as_posix())

def ensure_dirs() -> None:
    """
    Create all required data directories if they don't exist.
    
    This function is idempotent - it can be called multiple times
    without side effects. Creates the directory structure for:
    - Bronze layer (raw structured data)
    - Silver layer (cleaned data)
    - Gold layer (feature-engineered data)
    """
    BRONZE_DIR.mkdir(parents=True, exist_ok=True)
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
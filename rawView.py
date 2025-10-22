#!/usr/bin/env python3
"""
Raw Data Viewer - Quick inspection tool for raw TSV housing market data.

This script provides a simple way to examine the structure and content
of raw housing market data files, particularly Redfin ZIP code market tracker data.

Features:
- Loads raw TSV data with proper parsing options
- Displays schema and sample data
- Shows row count for data validation
- Uses local Spark configuration for quick exploration

Usage:
    python rawView.py
"""

from pyspark.sql import SparkSession

# Initialize Spark session for data exploration
# Using local mode with all available cores for quick processing
spark = (SparkSession.builder
         .appName("RedfinZipData")
         .master("local[*]")
         .getOrCreate())

# Path to the raw TSV data file
path = "data/raw/zip_code_market_tracker.tsv000"

# Read TSV file with appropriate parsing options
# Note: TSV files use tab separation, not commas
df = (spark.read
      .option("header", True)          # First row contains column names
      .option("sep", "\t")             # Tab-separated values
      .option("quote", "")             # Handle empty quotes that may appear
      .option("inferSchema", True)     # Automatically detect data types (good for exploration)
      .csv(path))

# Display data structure and content
print("=== DATA SCHEMA ===")
df.printSchema()

print("\n=== SAMPLE DATA (first 5 rows) ===")
df.show(5, truncate=False)

print(f"\n=== DATA SUMMARY ===")
print(f"Total row count: {df.count():,}")
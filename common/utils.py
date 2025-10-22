#!/usr/bin/env python3
"""
Utility Functions - Common data processing utilities for the housing market pipeline.

This module provides reusable functions for data transformation, column normalization,
and I/O operations used across the Bronze, Silver, and Gold data layers.
"""

from pyspark.sql import DataFrame, functions as F, types as T

# ---------- Column Processing Utilities ----------

def normalize_col(name: str) -> str:
    """
    Normalize column names to a consistent format.
    
    Converts column names to lowercase, removes quotes, and replaces
    spaces with underscores for consistent naming across the pipeline.
    
    Args:
        name: Original column name
        
    Returns:
        Normalized column name (lowercase, no spaces, no quotes)
        
    Example:
        'Median Sale Price' -> 'median_sale_price'
        '"Region Name"' -> 'region_name'
    """
    n = name.strip().strip('"')
    return n.lower().replace(" ", "_")

def add_year_month(df: DataFrame, date_col: str = "period_begin") -> DataFrame:
    """
    Add year and month columns extracted from a date column.
    
    Converts the specified date column to proper DateType and extracts
    year and month as integer columns for partitioning and analysis.
    
    Args:
        df: Input DataFrame
        date_col: Name of the date column to process (default: "period_begin")
        
    Returns:
        DataFrame with added 'year' and 'month' columns
        
    Note:
        The original date column is converted to DateType if it isn't already.
    """
    return (
        df.withColumn(date_col, F.to_date(F.col(date_col)))
          .withColumn("year", F.year(F.col(date_col)))
          .withColumn("month", F.month(F.col(date_col)))
    )

def extract_zip_from_region(colname: str = "region") -> F.Column:
    """
    Extract ZIP code from Redfin region field format.
    
    Redfin stores ZIP codes in the region field with format 'Zip Code: 03584'.
    This function extracts the 5-digit ZIP code using regex.
    
    Args:
        colname: Name of the region column (default: "region")
        
    Returns:
        Spark Column with extracted ZIP code (empty string if no match)
        
    Example:
        'Zip Code: 12345' -> '12345'
        'City Name' -> ''
    """
    return F.regexp_extract(F.col(colname), r"Zip Code:\s*(\d{5})", 1)

def cast_columns(df: DataFrame, to_types: dict[str, T.DataType]) -> DataFrame:
    """
    Cast multiple columns to specified Spark data types.
    
    Applies type casting to multiple columns at once using a mapping
    of column names to Spark data types. Preserves null values.
    
    Args:
        df: Input DataFrame
        to_types: Dictionary mapping column names to Spark data types
        
    Returns:
        DataFrame with columns cast to specified types
        
    Example:
        cast_columns(df, {"price": T.DoubleType(), "count": T.IntegerType()})
    """
    for c, t in to_types.items():
        df = df.withColumn(c, F.col(c).cast(t))
    return df

# ---------- I/O Operations ----------

def write_partitioned_parquet(
    df: DataFrame,
    out_path: str,
    partitions: list[str] = None,
    mode: str = "overwrite",
) -> None:
    """
    Write DataFrame as partitioned Parquet files.
    
    Writes a DataFrame to Parquet format with optional partitioning.
    Partitioning improves query performance for large datasets.
    
    Args:
        df: DataFrame to write
        out_path: Output directory path
        partitions: List of column names to partition by (optional)
        mode: Write mode - "overwrite", "append", etc.
    """
    if partitions:
        (
            df.repartition(*partitions)
              .write.mode(mode)
              .partitionBy(*partitions)
              .parquet(out_path)
        )
    else:
        df.write.mode(mode).parquet(out_path)

# ---------- Data Validation Utilities ----------

def quick_counts(df: DataFrame) -> None:
    """
    Print basic data statistics for pipeline validation.
    
    Displays row counts and distinct ZIP code counts to help
    validate data processing steps in the pipeline.
    
    Args:
        df: DataFrame to analyze
    """
    total = df.count()
    distinct_zips = df.select("zip").distinct().count() if "zip" in df.columns else None
    print(f"Rows: {total:,}")
    if distinct_zips is not None:
        print(f"Distinct ZIPs: {distinct_zips:,}")
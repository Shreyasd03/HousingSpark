#!/usr/bin/env python3
"""
Bronze Data Intake - Raw TSV to Bronze Parquet transformation.

This script processes raw housing market data (TSV format) and converts it
into a structured Bronze layer (Parquet format) for further processing.

Key Features:
- Reads raw TSV files with proper parsing options
- Normalizes column names and data types
- Adds year/month columns for partitioning
- Writes data in yearly chunks to optimize storage
- Configures Spark for Windows environment with Hadoop dependencies

Data Flow:
    Raw TSV → Bronze Parquet (partitioned by year)
    
Usage:
    python jobs/bronzeIntake.py
"""

from pathlib import Path
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from common.paths import RAW_FILE, BRONZE_DIR, as_posix, ensure_dirs
from common.utils import normalize_col, add_year_month


def build_spark():
    """
    Configure Spark session optimized for Windows environment and large data processing.
    
    Sets up Hadoop environment variables and Spark configurations for:
    - Windows-specific Hadoop paths and temporary directories
    - Memory management for large dataset processing
    - Parquet file optimization for better performance
    - Safe output committing to prevent data corruption
    """
    # Configure Windows-specific environment variables
    os.environ["HADOOP_HOME"] = r"C:\hadoop"
    os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ.get("PATH", "")
    os.environ["SPARK_LOCAL_DIRS"] = r"C:\tmp\spark"

    builder = (
        SparkSession.builder
        .appName("RedfinZip_BronzeIngest")
        .master("local[*]")  # Use all available cores
        # Memory configuration for large dataset processing
        .config("spark.driver.memory", "6g")
        .config("spark.executor.memory", "6g")
        .config("spark.local.dir", "file:/C:/tmp/spark")
        .config("spark.sql.shuffle.partitions", "200")
        # File size optimization for better performance
        .config("spark.sql.files.maxRecordsPerFile", "80000")
        .config("spark.sql.files.maxPartitionBytes", str(64 * 1024 * 1024))  # 64MB
        # Parquet optimization settings
        .config("spark.hadoop.parquet.enable.dictionary", "false")
        .config("spark.hadoop.parquet.page.size", "1048576")     # 1MB
        .config("spark.hadoop.parquet.block.size", "134217728")  # 128MB
        # Safe output committing to prevent data corruption
        .config("spark.hadoop.mapreduce.fileoutputcommitter.algorithm.version", "2")
        .config("spark.sql.sources.commitProtocolClass",
                "org.apache.spark.internal.io.HadoopMapReduceCommitProtocol")
        .config("spark.sql.parquet.output.committer.class",
                "org.apache.parquet.hadoop.ParquetOutputCommitter")
    )

    spark = builder.getOrCreate()

    # Additional Hadoop configuration for Windows compatibility
    # Disable native Hadoop paths that can cause issues on Windows
    hconf = spark.sparkContext._jsc.hadoopConfiguration()
    hconf.set("fs.file.impl.disable.cache", "true")
    hconf.set("hadoop.tmp.dir", r"C:\tmp\hadoop")
    # Optional: Force local filesystem implementation
    # hconf.set("fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")

    # Log configuration values for debugging
    def _get(key):
        v = hconf.get(key)
        print(f"HADOOP CONF {key} = {v}")
    
    # Display key configuration settings
    for k in [
        "io.native.lib.available",
        "mapreduce.fileoutputcommitter.algorithm.version",
        "fs.file.impl.disable.cache",
        "hadoop.tmp.dir",
        "parquet.enable.dictionary",
        "parquet.page.size",
        "parquet.block.size",
    ]:
        _get(k)

    return spark


def main():
    """
    Main processing function for bronze data intake.
    
    Processes raw TSV data and converts it to Bronze Parquet format:
    1. Sets up required directories
    2. Reads raw TSV file with proper parsing
    3. Normalizes column names and adds date columns
    4. Writes data in yearly chunks for optimal storage
    5. Validates the output data
    """
    # Ensure all required directories exist
    ensure_dirs()
    Path(r"C:\tmp\spark").mkdir(parents=True, exist_ok=True)
    Path(r"C:\tmp\hadoop").mkdir(parents=True, exist_ok=True)

    # Validate input file exists
    raw_path = Path(RAW_FILE)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw file not found: {raw_path}")

    # Initialize Spark session
    spark = build_spark()

    # Read raw TSV file with appropriate parsing options
    print(f"Reading RAW TSV → {raw_path} ({raw_path.stat().st_size/1e9:.2f} GB)")
    df_raw = (
        spark.read
        .option("header", True)      # First row contains column names
        .option("sep", "\t")         # Tab-separated values
        .option("quote", '"')        # Handle quoted fields
        .option("escape", '"')       # Handle escaped quotes
        .option("nullValue", "NA")   # Treat "NA" as null values
        .csv(as_posix(raw_path))
    )

    # Normalize column names and add date columns
    df = df_raw.toDF(*[normalize_col(c) for c in df_raw.columns])
    bronze = add_year_month(df, "period_begin").persist()  # Cache for multiple operations

    # Write data in yearly chunks for better performance and storage
    out = as_posix(BRONZE_DIR)
    print(f"Writing BRONZE parquet in yearly chunks → {out}")

    # Get all years present in the data
    years = [r["year"] for r in bronze.select("year").distinct().orderBy("year").collect()]
    print("Years detected:", years)

    # Process each year separately to optimize memory usage
    for y in years:
        print(f"  → Writing year {y} (append)")
        part = bronze.filter(F.col("year") == y).repartition(200)
        (
            part.write
            .mode("append")
            .option("maxRecordsPerFile", 80_000)
            .parquet(out)
        )
        part.unpersist(blocking=False)  # Free memory after each year

    # Clean up cached data
    bronze.unpersist(blocking=False)

    # Validate the output by reading back and showing summary
    b = spark.read.parquet(out)
    print("Bronze row count:", f"{b.count():,}")
    b.select("year", "month").distinct().orderBy("year", "month").show(12, truncate=False)
    print("Done.")


if __name__ == "__main__":
    main()

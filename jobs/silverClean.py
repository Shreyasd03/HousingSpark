"""
silverClean.py — Bronze ➜ Silver transformation for housing market datasets (Redfin-like).

Goals
- Prepare data for modeling housing costs by ZIP code or city.
- Accept rows that identify location by ZIP OR by CITY+STATE.
- Normalize state codes, extract ZIPs from strings like "Zip Code: 12345".
- Prioritize period_begin for the modeling date; robust parsing fallbacks.
- Drop ONLY exact duplicates; keep distinct segments (property_type, seasonality, duration).
- Partition by (state, year). Quarantine is best-effort Parquet (single file).
- Local-safe mode keeps concurrency small for dev laptops.
- Optional Delta wiring (works with or without delta-spark installed).

Usage (PowerShell one-liners)
-----------------------------
# Delta (requires delta-spark installed) with local-safe defaults
python jobs/silverClean.py --bronze-path "C:/.../data/bronze/zip_code_market_tracker" --bronze-format parquet --silver-path "C:/.../data/silver/zip_code_market_tracker" --silver-format delta --mode overwrite --local-safe

# Parquet (no Delta needed)
python jobs/silverClean.py --bronze-path "C:/.../data/bronze/zip_code_market_tracker" --bronze-format parquet --silver-path "C:/.../data/silver/zip_code_market_tracker_parquet" --silver-format parquet --mode overwrite --local-safe

If you need Delta:
    pip install delta-spark==3.2.0    # for Spark 3.5.x; use 3.1.x for Spark 3.4.x
"""

import argparse
import sys
import re
import os
from typing import List

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

# -------------------------------
# Config & constants
# -------------------------------
US_STATES = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","ID","IL","IN","IA","KS","KY",
    "LA","ME","MD","MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ","NM","NY","NC","ND",
    "OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VA","VT","WA","WI","WV","DC","PR","VI"
}

STATE_NAME_TO_CODE = {
    "alabama":"AL","alaska":"AK","arizona":"AZ","arkansas":"AR","california":"CA","colorado":"CO","connecticut":"CT",
    "delaware":"DE","florida":"FL","georgia":"GA","hawaii":"HI","idaho":"ID","illinois":"IL","indiana":"IN",
    "iowa":"IA","kansas":"KS","kentucky":"KY","louisiana":"LA","maine":"ME","maryland":"MD","massachusetts":"MA",
    "michigan":"MI","minnesota":"MN","mississippi":"MS","missouri":"MO","montana":"MT","nebraska":"NE","nevada":"NV",
    "new hampshire":"NH","new jersey":"NJ","new mexico":"NM","new york":"NY","north carolina":"NC","north dakota":"ND",
    "ohio":"OH","oklahoma":"OK","oregon":"OR","pennsylvania":"PA","rhode island":"RI","south carolina":"SC",
    "south dakota":"SD","tennessee":"TN","texas":"TX","utah":"UT","vermont":"VT","virginia":"VA","washington":"WA",
    "west virginia":"WV","wisconsin":"WI","wyoming":"WY","district of columbia":"DC","puerto rico":"PR","virgin islands":"VI"
}

EXPECTED_NUMERIC = {
    "median_price": T.DoubleType(),
    "median_list_price": T.DoubleType(),
    "median_sale_price": T.DoubleType(),
    "price_per_sqft": T.DoubleType(),
    "inventory": T.LongType(),
    "active_listings": T.LongType(),
    "new_listings": T.LongType(),
    "homes_sold": T.LongType(),
    "pending_sales": T.LongType(),
    "dom": T.IntegerType(),  # days on market
    "months_supply": T.DoubleType(),
    "price_drop_share": T.DoubleType(),

    # Common Redfin-ish fields (best-effort)
    "median_ppsf": T.DoubleType(),
    "median_list_ppsf": T.DoubleType(),
    "median_list_price_yoy": T.DoubleType(),
    "median_sale_price_yoy": T.DoubleType(),
    "median_list_price_mom": T.DoubleType(),
    "median_sale_price_mom": T.DoubleType(),
}

# -------------------------------
# Helpers
# -------------------------------
def snake(s: str) -> str:
    s = re.sub(r'[^0-9a-zA-Z]+', '_', s.strip())
    s = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', s)
    s = re.sub(r'__+', '_', s).strip('_')
    return s.lower()

def normalize_columns(df):
    mapping = {c: snake(c) for c in df.columns}
    for old, new in mapping.items():
        if old != new:
            df = df.withColumnRenamed(old, new)
    return df

def configure_delta_if_needed(builder: SparkSession.builder, enable_delta: bool):
    """
    If enable_delta True, initialize Delta session extensions best-effort.
    """
    if not enable_delta:
        return builder.getOrCreate()

    builder = (
        builder
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    )
    try:
        from delta import configure_spark_with_delta_pip
        return configure_spark_with_delta_pip(builder).getOrCreate()
    except Exception as e:
        print(f"[WARN] Delta not fully configured via delta-spark ({e}). "
              f"Proceeding; Delta writes may fail if package not on classpath.", file=sys.stderr)
        return builder.getOrCreate()

def build_spark(app_name="silverClean", local_safe=False, enable_delta=False):
    # Ensure executors use current Python (fixes Windows venv worker issues)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
    )

    if local_safe:
        builder = (
            builder
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.default.parallelism", "4")
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.sql.files.maxPartitionBytes", "32m")
            .config("spark.sql.files.maxRecordsPerFile", "50000")
        )
    else:
        builder = builder.config("spark.sql.shuffle.partitions", "200")

    return configure_delta_if_needed(builder, enable_delta)

def parse_args():
    p = argparse.ArgumentParser(description="Bronze -> Silver cleaner for housing datasets (ZIP or CITY granularity)")

    g_in = p.add_mutually_exclusive_group(required=True)
    g_in.add_argument("--bronze-path", type=str, help="Path to Bronze dataset (folder)")
    g_in.add_argument("--bronze-table", type=str, help="Table name for Bronze (e.g., bronze.zip_code_market_tracker)")

    p.add_argument("--bronze-format", type=str, default="parquet", choices=["parquet","delta"],
                   help="File format when reading from --bronze-path (default parquet)")

    g_out = p.add_mutually_exclusive_group(required=True)
    g_out.add_argument("--silver-path", type=str, help="Path to write Silver dataset (folder)")
    g_out.add_argument("--silver-table", type=str, help="Table name to write Silver (e.g., silver.zip_code_market_tracker)")

    p.add_argument("--silver-format", type=str, default="delta", choices=["delta","parquet"],
                   help="Silver output format (default delta)")

    p.add_argument("--mode", type=str, default="overwrite", choices=["overwrite","append"],
                   help="Write mode (default overwrite)")

    p.add_argument("--quarantine-path", type=str, default=None,
                   help="If set, writes rejected rows to this path (Parquet, coalesce(1))")

    p.add_argument("--sample", type=float, default=None, help="Optional sample fraction for testing (0-1]")

    p.add_argument("--local-safe", action="store_true",
                   help="Use low parallelism & smaller file sizes (great for laptops)")

    return p.parse_args()

def to_nulls(df):
    for f in df.schema.fields:
        if isinstance(f.dataType, T.StringType):
            df = df.withColumn(f.name, F.when(F.col(f.name) == "", None).otherwise(F.col(f.name)))
    return df

def normalize_state(df):
    # Prefer two-letter codes columns first, then map full names → codes
    pref = ["state_code","st","usps_state","state"]
    state_col = next((c for c in pref if c in df.columns), None)
    if not state_col:
        return df, None

    s = F.col(state_col).cast("string")
    mapping = F.create_map(*sum([[F.lit(k), F.lit(v)] for k, v in STATE_NAME_TO_CODE.items()], []))

    code = F.when(F.upper(s).isin(list(US_STATES)), F.upper(s)) \
            .otherwise(mapping.getItem(F.lower(s)))
    df = df.withColumn("state", code).drop(*([state_col] if state_col!="state" else []))
    return df, "state"

def normalize_zip_from_any(df):
    """
    Create/normalize `zip` if possible:
      - If 'zip' exists: normalize in place.
      - Else if 'region' exists and (region_type indicates ZIP or region text contains 5 digits),
        create 'zip' from 'region'.
    """
    def normalize(expr):
        # Extract a 5-digit sequence and left-pad to 5
        return F.lpad(F.regexp_extract(expr.cast("string"), r'(\d{5})', 1), 5, "0")

    cols = set(df.columns)
    if "zip" in cols:
        return df.withColumn("zip", normalize(F.col("zip"))), True

    if "region" in cols:
        looks_like_zip = F.regexp_extract(F.col("region").cast("string"), r'(\d{5})', 1)
        if "region_type" in cols:
            rt = F.lower(F.col("region_type"))
            is_zipish = rt.isin("zip","zip code","postal","postal code")
            df = df.withColumn("zip",
                F.when(is_zipish | (looks_like_zip != F.lit("")), normalize(F.col("region")))
            )
        else:
            df = df.withColumn("zip",
                F.when(looks_like_zip != F.lit(""), normalize(F.col("region")))
            )
        return df, True

    return df, False

def parse_dates(df):
    # Prefer period_begin if present, else fallbacks
    candidates = ["period_begin","date","period","month","as_of","report_date","dt","period_end"]
    pick = next((c for c in candidates if c in df.columns), None)
    if not pick:
        return df, None

    c = F.col(pick).cast("string")
    parsed = F.coalesce(
        F.to_date(c, "yyyy-MM-dd"),
        F.to_date(c, "yyyy/MM/dd"),
        F.to_date(c, "MM/dd/yyyy"),
        F.to_date(c, "yyyy-MM"),
        F.to_date(c, "yyyy/MM"),
        F.to_date(F.regexp_replace(c, r'(\d{4})(\d{2})(\d{2})', r'\1-\2-\3'), "yyyy-MM-dd"),
        F.to_date(F.regexp_replace(c, r'(\d{4})(\d{2})', r'\1-\2'), "yyyy-MM"),
    )

    df = df.withColumn("date", parsed).drop(*([pick] if pick!="date" else []))
    df = df.withColumn("year", F.year("date")).withColumn("month", F.month("date"))
    return df, "date"

def cast_numeric(df):
    for col, dtype in EXPECTED_NUMERIC.items():
        if col in df.columns:
            df = df.withColumn(col, F.col(col).cast(dtype))
    return df

def trim_strings(df):
    for f in df.schema.fields:
        if isinstance(f.dataType, T.StringType):
            df = df.withColumn(f.name, F.trim(F.col(f.name)))
    return df

def choose_keys(df):
    # No-op now; kept for compatibility if needed later
    return []

def dedupe(df):
    """
    Drop only exact duplicate rows (across all columns).
    This keeps distinct segments (property_type, seasonality, period_duration, etc.).
    """
    before = df.count()
    df2 = df.dropDuplicates(df.columns)
    after = df2.count()
    return df2, (before - after)

# -------------------------------
# Main
# -------------------------------
def main():
    args = parse_args()
    enable_delta = (args.silver_format == "delta")
    spark = build_spark(local_safe=args.local_safe, enable_delta=enable_delta)

    # Read Bronze
    if args.bronze_path:
        print(f"[INFO] Reading Bronze from path: {args.bronze_path} (format={args.bronze_format})")
        df = spark.read.format(args.bronze_format).load(args.bronze_path)
    else:
        print(f"[INFO] Reading Bronze table: {args.bronze_table}")
        df = spark.table(args.bronze_table)

    if args.sample and 0 < args.sample <= 1:
        df = df.sample(False, args.sample)
        print(f"[INFO] Using sample fraction: {args.sample}")

    # Normalize & clean
    df = normalize_columns(df)
    df = trim_strings(df)
    df = to_nulls(df)
    df, state_col = normalize_state(df)
    df, date_col = parse_dates(df)
    df, zip_created = normalize_zip_from_any(df)
    df = cast_numeric(df)

    # Validity flags (ZIP or CITY+STATE accepted)
    has_state = F.col("state").isin(list(US_STATES)) if "state" in df.columns else F.lit(True)
    has_date  = F.col("date").isNotNull()

    zip_ok   = (F.col("zip").isNotNull() & (F.length("zip")==5)) if "zip" in df.columns else F.lit(False)
    city_ok  = (F.col("city").isNotNull() & has_state) if "city" in df.columns else F.lit(False)
    region_ok = F.lit(False)
    if "region" in df.columns and "region_type" in df.columns:
        region_ok = F.when(F.lower(F.col("region_type")).isin("zip","zip code","city"),
                           F.col("region").isNotNull()).otherwise(F.lit(False))

    location_ok = zip_ok | city_ok | region_ok
    valid = has_date & location_ok

    df_valid = df.filter(valid)
    df_bad   = df.filter(~valid).withColumn("_reject_reason",
        F.concat_ws("; ",
            F.when(~has_date,    F.lit("bad_date")).otherwise(F.lit(None)),
            F.when(~location_ok, F.lit("missing_location")).otherwise(F.lit(None)),
            F.when(~has_state,   F.lit("bad_state")).otherwise(F.lit(None)),
        )
    )

    # Exact-duplicate removal only
    df_valid, deduped = dedupe(df_valid)

    # Annotate
    df_valid = df_valid.withColumn("ingest_date", F.current_date())

    # Repartition for output
    parts = []
    if "state" in df_valid.columns: parts.append("state")
    if "year" in df_valid.columns: parts.append("year")

    if args.local_safe:
        if parts:
            df_valid = df_valid.repartition(4, *[F.col(p) for p in parts])
        else:
            df_valid = df_valid.coalesce(2)
    else:
        if parts:
            df_valid = df_valid.repartition(200, *[F.col(p) for p in parts])

    # Write Silver
    writer = df_valid.write.mode(args.mode)
    if args.silver_path:
        writer = writer.format(args.silver_format)
        if parts:
            writer = writer.partitionBy(*parts)
        print(f"[INFO] Writing Silver to path: {args.silver_path} (format={args.silver_format}, mode={args.mode})")
        writer.save(args.silver_path)
    else:
        print(f"[INFO] Writing Silver table: {args.silver_table} (format={args.silver_format}, mode={args.mode})")
        spark.sql("CREATE DATABASE IF NOT EXISTS silver")
        df_valid.write.format(args.silver_format).mode(args.mode).saveAsTable(args.silver_table)

    # Quarantine bad rows (best-effort & tiny Parquet)
    bad_count = df_bad.count()
    if args.quarantine_path:
        if bad_count > 0:
            print(f"[INFO] Writing {bad_count} rejected rows to quarantine: {args.quarantine_path}")
            try:
                df_bad.coalesce(1).write.mode("overwrite").format("parquet").save(args.quarantine_path)
            except Exception as e:
                print(f"[WARN] Quarantine write skipped due to error: {e}", file=sys.stderr)
        else:
            print("[INFO] No rejected rows; skipping quarantine write.")

    # Metrics
    in_count = (df.count() if 'df' in locals() else 0)
    out_count = df_valid.count()
    print("\n================ CLEAN SUMMARY ================")
    print(f"Input rows:           {in_count}")
    print(f"Valid rows:           {out_count}")
    print(f"Rejected rows:        {bad_count}")
    print(f"Duplicates removed:   {deduped}")
    print(f"Partitions used:      {parts or '(none)'}")
    print("===============================================\n")

    spark.stop()

if __name__ == "__main__":
    main()

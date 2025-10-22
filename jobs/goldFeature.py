"""
goldFeature.py — Build model-ready, leakage-safe features from Silver for ZIP or City forecasting.

Key features
- Geo standardization: geo_type ∈ {zip, city}, geo_id = zip or "City, ST"
- Optional segment filter (e.g., All Residential, 90d, unadjusted)
- Time-series features per geo: lags (1/3/6/12), rolling means/std (3/6/12)
- Momentum: MoM / YoY deltas (safe, uses lags)
- Label: lead(target, horizon)
- Time-based splits: train/valid/test via --splits
- Parquet (default) or Delta output
- Local-safe Spark settings for laptops
"""
import argparse, sys, os, re
from typing import Dict, List, Tuple

from pyspark.sql import SparkSession
from pyspark.sql import functions as F, types as T, Window

def configure_delta_if_needed(builder: SparkSession.builder, enable_delta: bool):
    if not enable_delta:
        return builder.getOrCreate()
    builder = (builder
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    )
    try:
        from delta import configure_spark_with_delta_pip
        return configure_spark_with_delta_pip(builder).getOrCreate()
    except Exception as e:
        print(f"[WARN] Delta not fully configured via delta-spark ({e}). Proceeding without full Delta plumbing.", file=sys.stderr)
        return builder.getOrCreate()

def build_spark(app="goldFeature", local_safe=False, enable_delta=False):
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    b = (SparkSession.builder.appName(app)
         .config("spark.sql.sources.partitionOverwriteMode","dynamic"))
    if local_safe:
        b = (b
            .config("spark.sql.shuffle.partitions","4")
            .config("spark.default.parallelism","4")
            .config("spark.sql.adaptive.enabled","true")
            .config("spark.sql.files.maxPartitionBytes","32m")
            .config("spark.sql.files.maxRecordsPerFile","50000"))
    else:
        b = b.config("spark.sql.shuffle.partitions","200")
    return configure_delta_if_needed(b, enable_delta)

def parse_kv_list(s: str):
    d = {}
    for part in filter(None, [p.strip() for p in (s or "").split(";")]):
        if "=" in part:
            k,v = part.split("=",1)
            d[k.strip()] = v.strip()
    return d

def parse_args():
    p = argparse.ArgumentParser(description="Create time-series ML features from Silver for ZIP/City forecasting")
    g_in = p.add_mutually_exclusive_group(required=True)
    g_in.add_argument("--silver-path", type=str)
    g_in.add_argument("--silver-table", type=str)
    p.add_argument("--silver-format", type=str, default="parquet", choices=["parquet","delta"])

    g_out = p.add_mutually_exclusive_group(required=True)
    g_out.add_argument("--gold-path", type=str)
    g_out.add_argument("--gold-table", type=str)
    p.add_argument("--gold-format", type=str, default="parquet", choices=["parquet","delta"])

    p.add_argument("--geo-mode", type=str, default="zip", choices=["zip","city","auto"])
    p.add_argument("--target", type=str, default="median_sale_price")
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--segment", type=str, default="property_type=All Residential;is_seasonally_adjusted=false;period_duration=90")
    p.add_argument("--splits", type=str, default="train_end=2019-12;valid_end=2021-12;test_end=2023-12")
    p.add_argument("--local-safe", action="store_true")
    p.add_argument("--log-target", action="store_true")
    return p.parse_args()

def apply_segment_filters(df, segment_kv):
    for k,v in segment_kv.items():
        if k not in df.columns: 
            continue
        vl = v.lower()
        if vl in ("true","false"):
            cond = F.col(k) == (vl == "true")
        elif re.fullmatch(r"-?\d+", v):
            cond = F.col(k) == int(v)
        elif re.fullmatch(r"-?\d+\.\d*", v):
            cond = F.col(k) == float(v)
        else:
            cond = F.lower(F.col(k).cast("string")) == F.lit(v.lower())
        df = df.filter(cond)
    return df

def add_geo(df, mode: str):
    if mode == "zip":
        return (df
            .filter(F.col("zip").isNotNull())
            .withColumn("geo_type", F.lit("zip"))
            .withColumn("geo_id", F.col("zip"))
        )
    if mode == "city":
        return (df
            .filter(F.col("city").isNotNull() & F.col("state").isNotNull())
            .withColumn("geo_type", F.lit("city"))
            .withColumn("geo_id", F.concat_ws(", ", F.col("city"), F.col("state")))
        )
    zip_df = (df.filter(F.col("zip").isNotNull())
                .withColumn("geo_type", F.lit("zip"))
                .withColumn("geo_id", F.col("zip")))
    city_df = (df.filter(F.col("city").isNotNull() & F.col("state").isNotNull())
                .withColumn("geo_type", F.lit("city"))
                .withColumn("geo_id", F.concat_ws(", ", F.col("city"), F.col("state"))))
    return zip_df.unionByName(city_df, allowMissingColumns=True)

def build_features(df, target: str, horizon: int):
    """
    Build time-series features for machine learning.
    
    Creates lag features, rolling statistics, momentum indicators,
    and seasonal features for time-series forecasting.
    """
    # Validate required columns exist
    if "date" not in df.columns: 
        raise ValueError("Input dataframe must contain 'date'")
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in Silver")

    # Ensure date column is proper DateType
    df = df.withColumn("date", F.to_date("date"))
    
    # Define candidate feature columns for time-series analysis
    CANDIDATES = [
        "median_sale_price","median_list_price","inventory","new_listings",
        "homes_sold","pending_sales","price_per_sqft","months_supply",
        "price_drop_share","median_ppsf","median_list_ppsf"
    ]
    drivers = [c for c in CANDIDATES if c in df.columns]
    
    # Define window for time-series operations (partitioned by geography, ordered by date)
    w = Window.partitionBy("geo_type","geo_id").orderBy(F.col("date").asc())

    # Create lag features (1, 3, 6, 12 months back)
    LAGS = [1,3,6,12]
    for c in set([target] + drivers):
        for l in LAGS:
            df = df.withColumn(f"lag{l}_{c}", F.lag(F.col(c), l).over(w))

    # Create rolling statistics (3, 6, 12 month windows)
    ROLLS = [3,6,12]
    for c in set([target] + drivers):
        for r in ROLLS:
            win = w.rowsBetween(-r+1, 0)  # Rolling window of r periods
            df = df.withColumn(f"roll{r}_{c}_ma", F.avg(F.col(c)).over(win))      # Rolling mean
            df = df.withColumn(f"roll{r}_{c}_std", F.stddev_pop(F.col(c)).over(win))  # Rolling std

    # Create momentum features
    df = df.withColumn("mom_target", (F.col(target) - F.col(f"lag1_{target}")) / F.col(f"lag1_{target}"))  # Month-over-month
    df = df.withColumn("yoy_target", (F.col(target) - F.col(f"lag12_{target}")) / F.col(f"lag12_{target}"))  # Year-over-year

    # Add temporal features (year, month, seasonal indicators)
    df = (df
        .withColumn("year", F.year("date"))
        .withColumn("month", F.month("date"))
        .withColumn("month_sin", F.sin(2*F.pi()*F.col("month")/12.0))  # Seasonal sine
        .withColumn("month_cos", F.cos(2*F.pi()*F.col("month")/12.0))  # Seasonal cosine
    )

    # Create target variables (current and future values)
    df = df.withColumn("y", F.col(target))  # Current target
    df = df.withColumn("y_fut", F.lead(F.col(target), horizon).over(w))  # Future target (prediction target)
    
    # Ensure state column exists (for city-level data)
    if "state" not in df.columns:
        df = df.withColumn("state", F.lit(None).cast("string"))

    # Create log-transformed targets (useful for price prediction)
    df = df.withColumn("y_log", F.log1p("y"))
    df = df.withColumn("y_fut_log", F.log1p("y_fut"))

    # Remove rows with missing required features
    required = [f"lag{l}_{target}" for l in [1,3,6,12]] + [f"roll{r}_{target}_ma" for r in [3,6,12]] + ["y_fut"]
    df = df.dropna("any", subset=[c for c in required if c in df.columns])

    return df, drivers

def apply_splits(df, splits_kv):
    train_end = splits_kv.get("train_end","2019-12")
    valid_end = splits_kv.get("valid_end","2021-12")
    test_end  = splits_kv.get("test_end","2023-12")

    df = df.withColumn("_cmp", F.to_date(F.date_format("date", "yyyy-MM-01")))
    df = df.withColumn("split",
        F.when(F.col("_cmp") <= F.to_date(F.lit(train_end + "-01")), "train")
         .when((F.col("_cmp") > F.to_date(F.lit(train_end + "-01"))) & (F.col("_cmp") <= F.to_date(F.lit(valid_end + "-01"))), "valid")
         .when((F.col("_cmp") > F.to_date(F.lit(valid_end + "-01"))) & (F.col("_cmp") <= F.to_date(F.lit(test_end + "-01"))), "test")
         .otherwise("holdout")
    ).drop("_cmp")
    return df

def main():
    args = parse_args()
    enable_delta = (args.gold_format == "delta")
    spark = build_spark(local_safe=args.local_safe, enable_delta=enable_delta)

    if args.silver_path:
        print(f"[INFO] Reading Silver from path: {args.silver_path} (format={args.silver_format})")
        df = spark.read.format(args.silver_format).load(args.silver_path)
    else:
        print(f"[INFO] Reading Silver table: {args.silver_table}")
        df = spark.table(args.silver_table)

    seg = parse_kv_list(args.segment)
    if seg:
        print(f"[INFO] Applying segment filter: {seg}")
        df = apply_segment_filters(df, seg)

    df = add_geo(df, args.geo_mode)

    df_feat, drivers = build_features(df, args.target, args.horizon)

    split_cfg = parse_kv_list(args.splits)
    df_feat = apply_splits(df_feat, split_cfg)

    meta_cols = ["geo_type","geo_id","state","date","year","month"]
    label_cols = ["y","y_fut","y_log","y_fut_log"]
    keep_raw = [c for c in drivers if c in df_feat.columns]
    feat_cols = sorted([c for c in df_feat.columns if c.startswith("lag") or c.startswith("roll") or c in ["mom_target","yoy_target","month_sin","month_cos"]])

    final_cols = [c for c in (meta_cols + keep_raw + label_cols + feat_cols + ["split"]) if c in df_feat.columns]
    out = df_feat.select(*final_cols)

    parts = [c for c in ["geo_type","state","year"] if c in out.columns]

    if args.local_safe:
        if parts:
            out = out.repartition(4, *[F.col(p) for p in parts])
        else:
            out = out.coalesce(2)
    else:
        if parts:
            out = out.repartition(200, *[F.col(p) for p in parts])

    if args.gold_path:
        print(f"[INFO] Writing GOLD to path: {args.gold_path} (format={args.gold_format})")
        w = out.write.mode("overwrite").format(args.gold_format)
        if parts: w = w.partitionBy(*parts)
        w.save(args.gold_path)
    else:
        print(f"[INFO] Writing GOLD table: {args.gold_table} (format={args.gold_format})")
        spark.sql("CREATE DATABASE IF NOT EXISTS gold")
        out.write.mode("overwrite").format(args.gold_format).saveAsTable(args.gold_table)

    total = out.count()
    by_split = out.groupBy("split").count().orderBy("split").collect()
    print("\n============== GOLD SUMMARY ==============")
    print(f"Rows written: {total}")
    for r in by_split:
        print(f"{r['split']}: {r['count']}")
    print("=========================================\n")

    spark.stop()

if __name__ == "__main__":
    main()

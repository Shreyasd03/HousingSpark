
#!/usr/bin/env python3
"""
Prediction script for the trained Gradient-Boosted Trees baseline (gbt_baseline).

Modes
-----
1) Batch scoring: score a dataset (Parquet/CSV/JSON) and write Parquet.
2) Single lookup: pass a ZIP (or City/State) + Year/Month; it looks up a row in your GOLD
   features table and prints a single prediction.

New
---
- --inverse exp : apply exp() to the prediction before printing (useful if model predicts log target)
- --currency     : format printed number as dollars (e.g., $1,234,567)
- --quiet        : reduce Spark / driver logs (sets Spark log level to ERROR)

Examples
--------
# Single lookup (ZIP) using GOLD, inverse log -> dollars, quiet logs
python prediction.py --model-path data/models/gbt_baseline \  --lookup-path data/gold/zip_code_market_tracker_features/geo_type=zip \  --zip 95123 --year 2024 --month 9 --inverse exp --currency --quiet
"""

from __future__ import annotations
import argparse
import os
import math
import logging
from typing import Optional

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, year as year_of, month as month_of, to_date, lit
from pyspark.ml import PipelineModel
from pyspark.ml.regression import GBTRegressionModel


def build_spark(app_name: str,
                driver_memory: str = "4g",
                shuffle_partitions: int = 64,
                quiet: bool = False,
                extra_confs: Optional[dict] = None) -> SparkSession:
    builder = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", shuffle_partitions)
        .config("spark.driver.memory", driver_memory)
        .config("spark.ui.showConsoleProgress", "false" if quiet else "true")
        # Windows/helpful local configs
        .config("spark.hadoop.fs.file.impl.disable.cache", "true")
    )
    if extra_confs:
        for k, v in extra_confs.items():
            builder = builder.config(k, v)
    spark = builder.getOrCreate()
    # Quiet Python-side logs
    if quiet:
        spark.sparkContext.setLogLevel("ERROR")
        logging.getLogger("py4j").setLevel(logging.ERROR)
        logging.getLogger("pyspark").setLevel(logging.ERROR)
    else:
        spark.sparkContext.setLogLevel("WARN")
    return spark


def infer_format(path: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit.lower()
    ext = os.path.splitext(path)[1].lower()
    if ext in (".parquet", ".pq"):
        return "parquet"
    if ext in (".csv", ".tsv"):
        return "csv"
    if ext in (".json", ):
        return "json"
    return "parquet"


def read_frame(spark: SparkSession, path: str, fmt: str, header: bool, sep: str) -> DataFrame:
    if fmt == "parquet":
        return spark.read.parquet(path)
    if fmt == "csv":
        return spark.read.option("header", header).option("inferSchema", True).option("sep", sep).csv(path)
    if fmt == "json":
        return spark.read.json(path)
    raise ValueError(f"Unsupported format: {fmt}")


def write_frame(df: DataFrame, path: str, mode: str, partition_by: Optional[str], coalesce_n: Optional[int]):
    writer = df.write.mode(mode)
    if partition_by:
        writer = writer.partitionBy(partition_by)
    if coalesce_n:
        df = df.coalesce(coalesce_n)
    writer.parquet(path)


def load_models(model_path: str, preprocess_path: Optional[str]) -> PipelineModel:
    """Load a PipelineModel for scoring.
    If model_path is a bare GBTRegressionModel, require --preprocess-path and stitch them.
    """
    try:
        return PipelineModel.load(model_path)
    except Exception:
        # Fall back to bare GBT model
        gbt = GBTRegressionModel.load(model_path)
        if not preprocess_path:
            raise RuntimeError(
                "--model-path appears to be a bare GBT model, but --preprocess-path was not provided. "
                "Either pass an end-to-end PipelineModel to --model-path, or also provide --preprocess-path."
            )
        preprocess = PipelineModel.load(preprocess_path)
        # Stitch preprocess -> gbt
        from pyspark.ml import Pipeline
        stages = list(preprocess.stages)
        stages.append(gbt)
        return PipelineModel.fromPipeline(Pipeline(stages=stages)).copy(preprocess.extractParamMap())


def main():
    ap = argparse.ArgumentParser(description="gbt_baseline prediction — batch or single lookup against GOLD")
    # Batch
    ap.add_argument("--input-path", required=False, help="Path to input dataset (parquet/csv/json)")
    ap.add_argument("--model-path", required=True, help="Path to saved PipelineModel or GBTRegressionModel")
    ap.add_argument("--output-path", required=False, help="Destination folder for predictions (parquet). Required for batch mode.")
    ap.add_argument("--preprocess-path", default=None, help="If --model-path is bare GBT, path to preprocess PipelineModel")
    ap.add_argument("--input-format", choices=["parquet", "csv", "json"], default=None, help="Force input format (else inferred by extension)")
    ap.add_argument("--csv-header", action="store_true", help="CSV has header row (default: False)")
    ap.add_argument("--csv-sep", default=",", help="CSV delimiter (default: ',')")

    # Single lookup (GOLD table)
    ap.add_argument("--lookup-path", default="data/gold", help="Path to GOLD features parquet for single lookups (default: data/gold)")
    ap.add_argument("--zip", dest="zip_code", help="ZIP code for single prediction (matches geo_id/zip-like columns)")
    ap.add_argument("--city", help="City name for single prediction (requires --state if ambiguous)")
    ap.add_argument("--state", help="State/region code when using --city (e.g., CA)")
    ap.add_argument("--year", type=int, help="Target year for single prediction")
    ap.add_argument("--month", type=int, choices=list(range(1, 13)), help="Target month (1-12) for single prediction")

    ap.add_argument("--prediction-col", default="prediction", help="Name of the prediction column (default: prediction)")
    ap.add_argument("--id-col", default=None, help="Optional id column to carry through in batch mode")

    ap.add_argument("--mode", choices=["error", "append", "overwrite", "ignore"], default="overwrite", help="Save mode for output (default: overwrite)")
    ap.add_argument("--partition-by", default=None, help="Optional partition column in the output")
    ap.add_argument("--coalesce", type=int, default=None, help="Optionally coalesce output to N files")

    # New UX flags
    ap.add_argument("--inverse", choices=["none", "exp"], default="none",
                    help="Apply inverse transform to predictions before printing (single mode). 'exp' -> math.exp(value)")
    ap.add_argument("--currency", action="store_true",
                    help="Format printed value as dollars (applies after --inverse).")
    ap.add_argument("--quiet", action="store_true", help="Reduce Spark/Python logs (sets Spark log level to ERROR)")

    ap.add_argument("--driver-memory", default="4g")
    ap.add_argument("--shuffle-partitions", type=int, default=64)

    args = ap.parse_args()

    single_mode = any([args.zip_code, args.city])
    if not single_mode and not (args.input_path and args.output_path):
        raise SystemExit("Batch mode requires --input-path and --output-path. "
                         "Single mode requires --zip or --city plus --lookup-path, --year, and --month.")

    spark = build_spark(
        app_name="gbt_baseline_prediction",
        driver_memory=args.driver_memory,
        shuffle_partitions=args.shuffle_partitions,
        quiet=args.quiet,
    )

    try:
        model = load_models(args.model_path, args.preprocess_path)
    except Exception as e:
        raise SystemExit(f"Failed to load model(s): {e}")

    # Try to set predictionCol on the regressor inside the pipeline
    try:
        for st in getattr(model, "stages", []):
            if isinstance(st, GBTRegressionModel):
                st.setPredictionCol(args.prediction_col)
    except Exception:
        pass

    if single_mode:
        if not args.lookup_path:
            raise SystemExit("Single mode requires --lookup-path to your GOLD features parquet.")
        if not (args.year and args.month):
            raise SystemExit("Single mode requires --year and --month.")

        dfq = spark.read.parquet(args.lookup_path)

        # Normalize date if present and not a date type
        if "date" in dfq.columns and dfq.schema["date"].dataType.simpleString() != "date":
            dfq = dfq.withColumn("date", to_date(col("date")))

        # Support common GOLD aliases for location columns (ZIP focus: include geo_id)
        zip_cols   = [c for c in ["geo_id", "postal_code", "zip", "zipcode", "RegionName"] if c in dfq.columns]
        city_cols  = [c for c in ["city", "City", "metro_city"] if c in dfq.columns]
        state_cols = [c for c in ["state", "State", "state_id", "state_code"] if c in dfq.columns]

        if args.zip_code and zip_cols:
            dfq = dfq.filter(col(zip_cols[0]) == lit(args.zip_code))
        elif args.city and city_cols:
            dfq = dfq.filter(col(city_cols[0]) == lit(args.city))
            if args.state and state_cols:
                dfq = dfq.filter(col(state_cols[0]) == lit(args.state))
        else:
            raise SystemExit("Could not match location. Provide --zip (matches geo_id/zip) or --city [and --state].")

        # Filter by year/month supporting (year,month), 'ym', or 'date'
        if "year" in dfq.columns and "month" in dfq.columns:
            dfq = dfq.filter((col("year") == lit(args.year)) & (col("month") == lit(args.month)))
        elif "ym" in dfq.columns:
            ym_val = f"{args.year}-{args.month:02d}"
            dfq = dfq.filter(col("ym") == lit(ym_val))
        elif "date" in dfq.columns:
            dfq = dfq.filter((year_of(col("date")) == lit(args.year)) & (month_of(col("date")) == lit(args.month)))
        else:
            raise SystemExit("Need either (year, month), 'ym', or a 'date' column in GOLD.")

        sample = dfq.limit(1)
        if sample.rdd.isEmpty():
            raise SystemExit("No matching row found in GOLD for provided keys.")

        scored = model.transform(sample)
        if args.prediction_col not in scored.columns:
            raise SystemExit(f"Prediction column '{args.prediction_col}' not found after transform. Check your pipeline.")
        value = scored.select(col(args.prediction_col)).first()[args.prediction_col]

        # Inverse transform & formatting
        raw_value = value
        if args.inverse == "exp":
            value = math.exp(value)
        if args.currency:
            display = f"${value:,.0f}"
        else:
            display = f"{value}"

        # Compose label
        loc_label = args.zip_code or args.city
        print(f"Prediction for {loc_label}, {args.year}-{args.month:02d} -> {display} (raw={raw_value})")

    else:
        fmt = infer_format(args.input_path, args.input_format)
        df = read_frame(spark, args.input_path, fmt, header=args.csv_header, sep=args.csv_sep)

        scored = model.transform(df)

        keep_cols = [c for c in df.columns]
        if args.id_col and args.id_col in df.columns:
            keep_cols = [args.id_col] + [c for c in df.columns if c != args.id_col]

        if args.prediction_col not in scored.columns:
            raise SystemExit(f"Prediction column '{args.prediction_col}' not found after transform. Check your pipeline.")

        output_df = scored.select(*[col(c) for c in keep_cols], col(args.prediction_col))
        write_frame(output_df, args.output_path, args.mode, args.partition_by, args.coalesce)
        print(f"Wrote predictions -> {args.output_path}")

    spark.stop()


if __name__ == "__main__":
    main()

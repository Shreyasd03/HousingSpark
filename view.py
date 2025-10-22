
#!/usr/bin/env python3
"""
bronzeView.py — quick inspector for your Bronze table/dataset.
Patched with clearer startup diagnostics if Spark fails.
"""
import argparse, sys, os, shutil, subprocess
from typing import List

def die_with_spark_help(msg: str, code: int = 3):
    print("=== Spark startup failed ===", file=sys.stderr)
    print(msg, file=sys.stderr)
    print("\nTroubleshooting checklist:", file=sys.stderr)
    print(" 1) Java installed (8/11/17 supported) — `java -version` works?", file=sys.stderr)
    print(" 2) Set JAVA_HOME to your JDK root (no quotes).", file=sys.stderr)
    print(" 3) Set SPARK_HOME to your Spark folder; ensure spark-submit works.", file=sys.stderr)
    print(" 4) On Windows: set HADOOP_HOME and put winutils.exe in %HADOOP_HOME%\\bin.", file=sys.stderr)
    print(" 5) PATH includes %JAVA_HOME%\\bin, %SPARK_HOME%\\bin, %HADOOP_HOME%\\bin.", file=sys.stderr)
    print("\nTip: run spark_diag.py for a quick environment report.", file=sys.stderr)
    sys.exit(code)

try:
    from pyspark.sql import SparkSession, functions as F, types as T
except Exception as e:
    die_with_spark_help(f"Importing pyspark failed: {e!r}.")

def build_spark(app_name: str = "bronzeView"):
    try:
        spark = (
            SparkSession.builder
            .appName(app_name)
            .config("spark.sql.shuffle.partitions", "200")
            .getOrCreate()
        )
        return spark
    except Exception as e:
        # Print quick env info to stderr to help debug
        info = []
        info.append(f"JAVA_HOME={os.environ.get('JAVA_HOME')}")
        info.append(f"SPARK_HOME={os.environ.get('SPARK_HOME')}")
        info.append(f"HADOOP_HOME={os.environ.get('HADOOP_HOME')}")
        info.append(f"java on PATH: {shutil.which('java')}")
        info.append(f"spark-submit on PATH: {shutil.which('spark-submit')}")
        try:
            out = subprocess.run(["java","-version"], capture_output=True, text=True)
            info.append("java -version:\n" + (out.stdout or out.stderr))
        except Exception as je:
            info.append(f"java -version failed: {je}")
        die_with_spark_help("SparkSession.builder.getOrCreate() raised: "
                            f"{e.__class__.__name__}: {e}\n\n" + "\n".join(info))

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Peek at a Bronze dataset/table (Parquet/Delta).")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--path", type=str, help="Filesystem path to the dataset (e.g., Parquet/Delta folder).")
    g.add_argument("--table", type=str, help="Spark SQL table name (e.g., bronze.my_table).")
    p.add_argument("--format", type=str, default="parquet", choices=["parquet", "delta"],
                   help="File format when using --path (default: parquet).")
    p.add_argument("--limit", type=int, default=20, help="Number of rows to show (default: 20).")
    p.add_argument("--where", type=str, default=None, help="Optional SQL filter to apply.")
    p.add_argument("--columns", type=str, default=None, help="Comma-separated list of columns to select before show.")
    p.add_argument("--profile", action="store_true", help="Compute quick profile.")
    p.add_argument("--sampleFraction", type=float, default=None, help="Sample fraction (0-1] before profiling.")
    return p.parse_args()

def pretty_header(title: str):
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88 + "\n")

def main():
    args = parse_args()
    spark = build_spark()

    if args.path:
        pretty_header(f"LOAD DATASET FROM PATH: {args.path} (format={args.format})")
        df = spark.read.format(args.format).load(args.path)
    else:
        pretty_header(f"LOAD SPARK TABLE: {args.table}")
        try:
            df = spark.table(args.table)
        except Exception as e:
            print(f"Could not load table '{args.table}': {e}", file=sys.stderr)
            sys.exit(2)

    pretty_header("SCHEMA")
    df.printSchema()

    if args.columns:
        cols: List[str] = [c.strip() for c in args.columns.split(",") if c.strip()]
        df = df.select(*cols)
    if args.where:
        df = df.filter(args.where)

    try:
        pretty_header("COUNT (may take time)")
        print(df.count())
    except Exception as e:
        print(f"(Skipped count): {e}", file=sys.stderr)

    likely_parts = [c for c in df.columns if c.lower() in {"year","month","day","dt","date","ingest_date","partition_date"}]
    if likely_parts:
        pretty_header("LIKELY PARTITION COLUMNS (distinct up to 50)")
        for c in likely_parts:
            try:
                vals = [r[0] for r in df.select(c).distinct().orderBy(c).limit(50).collect()]
                print(f"{c}: {vals}")
            except Exception as e:
                print(f"{c}: (could not compute distincts) {e}")

    pretty_header(f"SAMPLE ROWS (limit={args.limit})")
    df.show(args.limit, truncate=False)

    if args.profile:
        pdf = df.sample(False, args.sampleFraction) if args.sampleFraction and 0 < args.sampleFraction <= 1 else df
        try:
            pretty_header("NULL COUNTS PER COLUMN")
            from pyspark.sql import functions as F
            exprs = [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in pdf.columns]
            nulls = pdf.agg(*exprs).collect()[0].asDict()
            for k, v in nulls.items(): print(f"{k}: {v}")
        except Exception as e:
            print(f"(Skipped null counts): {e}", file=sys.stderr)

        try:
            pretty_header("BASIC STATS FOR NUMERIC COLUMNS (describe)")
            from pyspark.sql import types as T
            numeric_types = (T.ByteType, T.ShortType, T.IntegerType, T.LongType, T.FloatType, T.DoubleType, T.DecimalType)
            num_cols = [f.name for f in pdf.schema.fields if isinstance(f.dataType, numeric_types)]
            if num_cols:
                pdf.select(*num_cols).describe().show(truncate=False)
            else:
                print("(No numeric columns detected)")
        except Exception as e:
            print(f"(Skipped describe): {e}", file=sys.stderr)

    if args.table:
        try:
            pretty_header("CATALOG METADATA")
            cols = spark.catalog.listColumns(args.table)
            part_cols = [c.name for c in cols if c.isPartition]
            if part_cols:
                print("Partition columns:", part_cols)
                try:
                    parts = spark.sql(f"SHOW PARTITIONS {args.table}").limit(100).collect()
                    if parts:
                        print("Sample partitions:")
                        for r in parts[:20]:
                            print("  ", list(r.asDict().values())[0])
                except Exception as e:
                    print(f"(SHOW PARTITIONS not supported): {e}")
            else:
                print("(No partition columns registered in catalog)")
        except Exception as e:
            print(f"(Could not read catalog metadata): {e}")

    pretty_header("DONE")
    spark.stop()

if __name__ == "__main__":
    main()

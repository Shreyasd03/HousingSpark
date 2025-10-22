
import os
import sys
import json
import math
import argparse
from pathlib import Path
from typing import List, Tuple

# --- Force PySpark to use this interpreter (driver + executors) ---
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit

def build_spark(app: str = "train_gbt", local_safe: bool = False) -> SparkSession:
    """
    Create a SparkSession with stability tweaks for Windows and local dev.
    When local_safe=True, cap Spark to 4 cores to avoid 100% CPU usage.
    """
    b = (
        SparkSession.builder
        .appName(app)
        # Ensure Spark uses the same Python interpreter as the driver
        .config("spark.pyspark.python", sys.executable)
        .config("spark.pyspark.driver.python", sys.executable)
        # Stability configurations for Windows development
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")  # Disable Arrow for stability
        .config("spark.python.worker.reuse", "false")                  # Fresh workers for each task
        .config("spark.python.worker.faulthandler.enabled", "true")     # Better error reporting
        .config("spark.sql.adaptive.enabled", "true")                  # Adaptive query execution
    )
    if local_safe:
        # Limit parallelism for laptop development to prevent system overload
        b = (
            b
            .config("spark.master", "local[4]")           # Use only 4 cores
            .config("spark.default.parallelism", "4")     # Limit default parallelism
            .config("spark.sql.shuffle.partitions", "4")   # Reduce shuffle partitions
        )
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")  # Reduce log verbosity
    return spark

def infer_feature_cols(df: DataFrame, label_col: str, extra_exclude: List[str]) -> List[str]:
    """
    Automatically identify numeric columns suitable for ML features.
    
    Excludes the target variable and other non-feature columns,
    returning only numeric columns that can be used as model features.
    """
    # Define numeric data types that can be used as features
    numeric_types = (DoubleType, FloatType, IntegerType, LongType, ShortType, DecimalType)
    
    # Columns to exclude from features (target variables and metadata)
    exclude = set([label_col, "y_fut", "y_fut_log"] + (extra_exclude or []))
    cols = []
    
    # Iterate through all columns and select numeric ones
    for f in df.schema.fields:
        if f.name in exclude:
            continue
        if isinstance(f.dataType, numeric_types):
            cols.append(f.name)
    return cols

def split_dataset(df: DataFrame, seed: int = 42) -> Tuple[DataFrame, DataFrame, DataFrame]:
    """
    Split dataset into train/validation/test sets with caching.
    
    Uses a 70/15/15 split ratio which is common for ML model development.
    Caches the splits to avoid recomputation during training.
    """
    train, valid, test = df.randomSplit([0.7, 0.15, 0.15], seed=seed)
    return train.cache(), valid.cache(), test.cache()

def add_linear_space(df_pred: DataFrame, label_col: str, use_log_target: bool, eps: float = 1e-9) -> DataFrame:
    """
    Add columns: y_true, y_pred in linear space (dollars), even if model trained on logs.
    """
    if use_log_target:
        y_true = F.exp(F.col(label_col))
        y_pred = F.exp(F.col("prediction"))
    else:
        y_true = F.col(label_col)
        y_pred = F.col("prediction")
    return df_pred.withColumn("y_true", y_true).withColumn("y_pred", y_pred)

def compute_metrics(df_pred: DataFrame, label_col: str, use_log_target: bool, mape_floor: float = 5_000.0) -> dict:
    """
    - Log-space: RMSE, MAE, R2 on (label_col, prediction)
    - Linear-space (dollars): MAE$, RMSE$, R2$, MAPE, robust MAPE (denom floor), SMAPE
    """
    metrics = {}

    # --- LOG-SPACE ---
    eval_rmse_log = RegressionEvaluator(labelCol=label_col, predictionCol="prediction", metricName="rmse")
    eval_mae_log  = RegressionEvaluator(labelCol=label_col, predictionCol="prediction", metricName="mae")
    eval_r2_log   = RegressionEvaluator(labelCol=label_col, predictionCol="prediction", metricName="r2")

    metrics["logRMSE"] = float(eval_rmse_log.evaluate(df_pred))
    metrics["logMAE"]  = float(eval_mae_log.evaluate(df_pred))
    metrics["R2_log"]  = float(eval_r2_log.evaluate(df_pred))

    # --- LINEAR-SPACE ---
    df_lin = add_linear_space(df_pred, label_col, use_log_target)

    # Aggregation for MAE and RMSE
    agg = df_lin.select(
        F.abs(F.col("y_pred") - F.col("y_true")).alias("ae"),
        F.pow(F.col("y_pred") - F.col("y_true"), F.lit(2.0)).alias("se"),
        F.col("y_true").alias("y")
    ).agg(
        F.avg("ae").alias("mae"),
        F.sqrt(F.avg("se")).alias("rmse"),
        F.avg("y").alias("y_mean")
    ).collect()[0]

    mae_d = float(agg["mae"])
    rmse_d = float(agg["rmse"])
    y_mean = float(agg["y_mean"])

    # R2 in linear space via RegressionEvaluator (works on numeric cols)
    eval_r2_lin = RegressionEvaluator(labelCol="y_true", predictionCol="y_pred", metricName="r2")
    r2_d = float(eval_r2_lin.evaluate(df_lin))

    # MAPE (standard): mean(|y - yhat| / y), avoid divide-by-zero
    mape = df_lin.select(
        (F.abs(F.col("y_pred") - F.col("y_true")) / F.when(F.col("y_true") != 0, F.abs(F.col("y_true"))).otherwise(F.lit(float("nan")))).alias("ape")
    ).agg(F.avg("ape").alias("mape")).collect()[0]["mape"]
    mape = float(mape) if mape is not None and not math.isnan(mape) else float("nan")

    # Robust MAPE: floor denominator to reduce explosion at small y
    mape_floor = float(mape_floor)
    robust_mape = df_lin.select(
        (F.abs(F.col("y_pred") - F.col("y_true")) / F.greatest(F.abs(F.col("y_true")), F.lit(mape_floor))).alias("r_ape")
    ).agg(F.avg("r_ape").alias("robust_mape")).collect()[0]["robust_mape"]
    robust_mape = float(robust_mape) if robust_mape is not None else float("nan")

    # SMAPE: 2*|y - yhat| / (|y| + |yhat| + eps)
    eps = 1e-9
    smape = df_lin.select(
        (F.lit(2.0) * F.abs(F.col("y_pred") - F.col("y_true")) / (F.abs(F.col("y_pred")) + F.abs(F.col("y_true")) + F.lit(eps))).alias("smape_i")
    ).agg(F.avg("smape_i").alias("smape")).collect()[0]["smape"]
    smape = float(smape) if smape is not None else float("nan")

    metrics.update({
        "MAE_dollars": mae_d,
        "RMSE_dollars": rmse_d,
        "R2_dollars": r2_d,
        "MAPE": mape,
        "Robust_MAPE_floor": mape_floor,
        "Robust_MAPE": robust_mape,
        "SMAPE": smape
    })
    return metrics

def train_model(train: DataFrame, valid: DataFrame, feature_cols: List[str], label_col: str, seed: int = 42):
    """
    Train GBT with a small hyperparameter search using TrainValidationSplit.
    Reduce parallelism=1 to limit CPU usage.
    """
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="skip")
    gbt = GBTRegressor(labelCol=label_col, featuresCol="features", seed=seed, lossType="squared",
                       maxDepth=6, maxIter=200, stepSize=0.1, subsamplingRate=0.8)

    pipeline = Pipeline(stages=[assembler, gbt])

    evaluator = RegressionEvaluator(labelCol=label_col, predictionCol="prediction", metricName="rmse")

    paramGrid = (ParamGridBuilder()
                 .addGrid(gbt.maxDepth, [5, 7])
                 .addGrid(gbt.maxIter, [150, 250, 300])
                 .addGrid(gbt.stepSize, [0.05, 0.1])
                 .addGrid(gbt.subsamplingRate, [0.6, 0.8])
                 .build())

    tvs = TrainValidationSplit(
        estimator=pipeline,
        estimatorParamMaps=paramGrid,
        evaluator=evaluator,
        trainRatio=0.8,
        parallelism=1  # throttle CPU usage during tuning
    )

    fitted = tvs.fit(train)
    best = fitted.bestModel  # PipelineModel
    # Evaluate on validation to report
    valid_pred = best.transform(valid)
    valid_rmse = float(evaluator.evaluate(valid_pred))

    return best, valid_rmse, assembler

def top_feature_importances(model, assembler: VectorAssembler, top_k: int = 15) -> List[Tuple[str, float]]:
    try:
        # The regressor is the last stage
        reg = model.stages[-1]
        fi = reg.featureImportances
        names = assembler.getInputCols()
        pairs = list(zip(names, fi.toArray().tolist()))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_k]
    except Exception:
        return []

def save_json(path: str, obj: dict):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def parse_args():
    parser = argparse.ArgumentParser(description="Train a GBT regressor on housing features")
    parser.add_argument("--gold-path", required=True, help="Path to input GOLD dataset")
    parser.add_argument("--gold-format", default="parquet", choices=["parquet", "delta", "csv"], help="Input format")
    parser.add_argument("--model-dir", required=True, help="Directory to save the model and metrics")
    parser.add_argument("--use-log-target", action="store_true", help="Use log target (y_fut_log) instead of y_fut")
    parser.add_argument("--local-safe", action="store_true", help="Reduce partitions and cap CPU for local runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mape-floor", type=float, default=5000.0, help="Denominator floor for Robust MAPE")
    return parser.parse_args()

def main():
    args = parse_args()

    spark = build_spark(app="train_gbt", local_safe=args.local_safe)

    # Read
    fmt = args.gold_format.lower()
    if fmt == "parquet":
        df = spark.read.parquet(args.gold_path)
    elif fmt == "delta":
        df = spark.read.format("delta").load(args.gold_path)
    elif fmt == "csv":
        df = spark.read.option("header", True).option("inferSchema", True).csv(args.gold_path)
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    label_col = "y_fut_log" if args.use_log_target else "y_fut"

    # Basic info
    print(f"[INFO] Reading GOLD from: {args.gold_path} (format={fmt})")
    print(f"[INFO] Using label: {label_col}  (log-space={args.use_log_target})")

    # Train/Valid/Test split
    train, valid, test = split_dataset(df, seed=args.seed)
    print(f"[INFO] Rows: train={train.count():,}  valid={valid.count():,}  test={test.count():,}")

    # Infer features
    feature_cols = infer_feature_cols(train, label_col, extra_exclude=[])
    if not feature_cols:
        raise RuntimeError("No numeric feature columns found to train on.")
    print(f"[INFO] #Features: {len(feature_cols)}")

    # Train with small hyperparam search
    model, valid_rmse, assembler = train_model(train, valid, feature_cols, label_col, seed=args.seed)
    print(f"[INFO] Validation RMSE (log-space): {valid_rmse:.4f}")

    # Evaluate and report
    def eval_split(name: str, part: DataFrame):
        if part.rdd.isEmpty():
            print(f"[WARN] Split '{name}' is empty; skipping metrics")
            return {}

        pred = model.transform(part).select(label_col, "prediction")
        m = compute_metrics(pred, label_col, use_log_target=args.use_log_target, mape_floor=args.mape_floor)

        # Pretty line
        lr, la, r2l = m["logRMSE"], m["logMAE"], m["R2_log"]
        mae_d, rmse_d, r2_d, mape, r_mape, smape = m["MAE_dollars"], m["RMSE_dollars"], m["R2_dollars"], m["MAPE"], m["Robust_MAPE"], m["SMAPE"]
        print(f"{name.upper():>6} | logRMSE={lr:.4f}  logMAE={la:.4f}  R2={r2l:.3f}  |  MAE$={mae_d:,.0f}  RMSE$={rmse_d:,.0f}  R2$={r2_d:.3f}  MAPE={mape*100:.3f}%  rMAPE={r_mape*100:.3f}%  SMAPE={smape*100:.3f}%")
        return m

    metrics = {
        "train": eval_split("train", train),
        "valid": eval_split("valid", valid),
        "test":  eval_split("test",  test),
        "label_column": label_col,
        "used_log_target": bool(args.use_log_target),
        "feature_count": len(feature_cols),
        "features": feature_cols,
    }

    # Feature importances
    fi = top_feature_importances(model, assembler, top_k=20)
    if fi:
        print("[INFO] Top feature importances:")
        for name, score in fi[:10]:
            print(f"    {name:>30s} : {score:.6f}")
        metrics["feature_importances_top20"] = [{"feature": n, "importance": float(s)} for n, s in fi]

    # Save model and metrics
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.write().overwrite().save(str(model_dir))

    metrics_path = model_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[OK] Saved model to: {model_dir}")
    print(f"[OK] Saved metrics to: {metrics_path}")

    spark.stop()

if __name__ == "__main__":
    main()

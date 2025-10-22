## HousingSpark

### Overview
**HousingSpark** is a PySpark-based data processing and machine learning pipeline for housing market analysis and prediction.  
It processes large housing datasets into curated analytical tables and uses them to train and serve predictive models for housing prices at the ZIP code or city level.

The system follows a structured data pipeline design (Bronze → Silver → Gold) and supports end-to-end workflows for data ingestion, transformation, feature engineering, and price prediction.

---

### Data Source

The dataset used for this project originates from **Redfin’s Housing Market Data** (ZIP-level monthly metrics).  
It includes indicators such as:

- Median sale price  
- Median list price  
- Homes sold and pending sales  
- Inventory and new listings  
- Price per square foot metrics  

This data is publicly available at the [Redfin Data Center](https://www.redfin.com/news/data-center/) and was preprocessed for analysis and feature engineering.  
The pipeline can also be adapted for similar sources, such as **Zillow Research** datasets.

> **Note:**  
> The raw data files (Bronze, Silver, and Gold tables) are **not included in this repository** due to size and licensing considerations.  
> Only sample schema references and model artifacts are retained for demonstration. Users can recreate the data layers by downloading the public Redfin data and processing it with the included scripts.

---

### Environment Setup

#### 1. Create and activate a virtual environment
```bash
python -m venv .venv311
.venv311\Scripts\activate   # On Windows
```

#### 2. Install dependencies
Install the required libraries manually:
```bash
pip install pyspark pandas numpy scikit-learn matplotlib
```

#### 3. Configure environment variables (Windows PowerShell)
```powershell
$env:JAVA_HOME="C:\Program Files\Java\jdk-17"
$env:HADOOP_HOME="C:\hadoop"
$env:SPARK_LOCAL_IP="127.0.0.1"
```

---

### Running a Prediction

Use your trained model and the GOLD dataset to generate housing price predictions.

Example command:
```bash
python prediction.py ^
  --model-path ".\data\models\gbt_baseline" ^
  --lookup-path ".\data\gold\zip_code_market_tracker_features\geo_type=zip" ^
  --zip 95123 ^
  --year 2024 ^
  --month 9
```

Example output:
```
Predicted median sale price for 95123, 2024-09 → $1,191,457
```

The dollar amount represents the **predicted median home sale price** for the given ZIP code and date, calculated by exponentiating the model’s log-transformed output.

---

### Viewing Tables

To inspect your GOLD data table:
```bash
python view.py --path ".\data\gold\zip_code_market_tracker_features\geo_type=zip"
```
This displays the schema, partition columns, and a sample of rows to help verify that the data matches expected formats.

---

### Notes

- The data pipeline assumes **monthly ZIP-level housing market data** (e.g., `median_sale_price`, `inventory`, `pending_sales`).
- The model (`gbt_baseline`) is a **Gradient Boosted Trees regressor**, trained using lag and rolling statistical features from the GOLD dataset.
- Logs have been quieted for readability; Spark initialization and warnings are suppressed where possible.

---

### Future Improvements

- **Model Accuracy**:  
  Retrain models with expanded datasets and improved hyperparameter tuning. Experiment with newer frameworks such as LightGBM or XGBoost for enhanced predictive accuracy.

- **Feature Engineering**:  
  Integrate additional signals like interest rates, local employment statistics, or macroeconomic trends.

- **Automation and Versioning**:  
  Implement automatic retraining pipelines and model version tracking using MLflow or DVC.

- **Data Validation**:  
  Introduce validation frameworks (e.g., Great Expectations) to ensure high data quality between pipeline layers.

- **Visualization Dashboard**:  
  Develop a dashboard for interactive analysis of housing price trends and prediction outputs.

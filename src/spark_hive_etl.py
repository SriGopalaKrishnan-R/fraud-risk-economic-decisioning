"""Local PySpark, HiveQL, and MapReduce RDD pipeline for Project 01: Fraud Risk."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _configure_java_and_python() -> None:
    """Ensure JAVA_HOME and PySpark Python executables are configured on Windows."""
    if not os.environ.get("JAVA_HOME"):
        default_jdk = Path(r"C:\Program Files\Microsoft\jdk-17.0.21.103-hotspot")
        if default_jdk.exists():
            os.environ["JAVA_HOME"] = str(default_jdk)
            os.environ["PATH"] = f"{default_jdk / 'bin'};{os.environ.get('PATH', '')}"
    os.environ["PYSPARK_PYTHON"] = "python"
    os.environ["PYSPARK_DRIVER_PYTHON"] = "python"


def main() -> None:
    _configure_java_and_python()
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    proj_dir = Path(__file__).resolve().parent.parent
    local_data = proj_dir / "data" / "creditcard.csv"
    data_path = local_data if local_data.exists() else proj_dir.parent / "data" / "creditcard.csv"
    out_dir = proj_dir / "outputs"
    out_dir.mkdir(exist_ok=True)

    builder = (
        SparkSession.builder
        .appName("CFR_Fraud_Risk_Spark_Hive_ETL")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
    )
    # Use full Hive metastore when HADOOP_HOME is present (Linux/cluster); in-memory Spark SQL locally on Windows
    if os.environ.get("HADOOP_HOME"):
        builder = builder.config("spark.sql.warehouse.dir", (out_dir / "spark_warehouse").as_uri()).enableHiveSupport()

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    try:
        df = spark.read.csv(str(data_path), header=True, inferSchema=True)
        if os.environ.get("HADOOP_HOME"):
            spark.sql("CREATE DATABASE IF NOT EXISTS cfr_fraud_db")
            spark.sql("USE cfr_fraud_db")
        df.createOrReplaceTempView("fraud_transactions_raw")

        # 1. HiveQL / Spark SQL hourly cohort aggregation
        hourly_df = spark.sql("""
            SELECT
                CAST(FLOOR((Time / 3600.0) % 24) AS INT) AS hour_of_day,
                COUNT(*) AS tx_count,
                SUM(Class) AS fraud_count,
                ROUND(100.0 * AVG(Class), 4) AS fraud_rate_pct,
                ROUND(SUM(CASE WHEN Class = 1 THEN Amount ELSE 0.0 END), 2) AS fraud_exposure_eur
            FROM fraud_transactions_raw
            GROUP BY CAST(FLOOR((Time / 3600.0) % 24) AS INT)
            ORDER BY hour_of_day
        """)
        hourly_pd = hourly_df.toPandas()
        hourly_pd.to_csv(out_dir / "spark_hive_hourly_summary.csv", index=False)

        # 2. Spark SQL causal trailing window features (zero future leakage)
        w_causal = Window.orderBy("Time").rowsBetween(-99, 0)
        w_lag = Window.orderBy("Time")
        feat_spark = (
            df.withColumn("tx_time_delta", F.col("Time") - F.coalesce(F.lag("Time", 1).over(w_lag), F.col("Time")))
              .withColumn("trailing_100_avg_amt", F.avg("Amount").over(w_causal))
              .withColumn("trailing_100_std_amt", F.greatest(F.coalesce(F.stddev_samp("Amount").over(w_causal), F.lit(1.0)), F.lit(1.0)))
              .withColumn("amt_zscore_100_spark", (F.col("Amount") - F.col("trailing_100_avg_amt")) / F.col("trailing_100_std_amt"))
        )
        feat_sample = feat_spark.select(
            "Time", "Amount", "Class", "tx_time_delta", "trailing_100_avg_amt", "amt_zscore_100_spark"
        ).limit(25).toPandas()
        feat_sample.to_csv(out_dir / "spark_window_features_sample.csv", index=False)

        # 3. MapReduce-style RDD aggregation by amount tier
        def map_amount_tier(row):
            amt = float(row["Amount"])
            cls = int(row["Class"])
            tier = "1_Micro (<=10)" if amt <= 10 else ("2_Small (10-100)" if amt <= 100 else ("3_Medium (100-500)" if amt <= 500 else "4_High (>500)"))
            return (tier, (1, cls, amt if cls == 1 else 0.0))

        mr_rows = (
            df.select("Amount", "Class").rdd
              .map(map_amount_tier)
              .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2]))
              .sortByKey()
              .collect()
        )
        print("Spark + Hive Hourly Summary (top 5 hours by fraud rate):")
        print(hourly_pd.sort_values("fraud_rate_pct", ascending=False).head(5).to_string(index=False))
        print("\nMapReduce RDD Amount-Tier Totals:")
        for tier, (n_tx, n_fraud, f_amt) in mr_rows:
            print(f"  {tier}: tx={n_tx:,}, frauds={n_fraud}, fraud_amt={f_amt:.2f} EUR")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

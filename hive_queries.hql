-- HiveQL Analytics and Feature Engineering Queries for CFR Fraud Risk
-- Database: cfr_fraud_db

CREATE DATABASE IF NOT EXISTS cfr_fraud_db;
USE cfr_fraud_db;

-- 1. Hourly fraud rate and dollar exposure aggregation
SELECT
    CAST(FLOOR((Time / 3600.0) % 24) AS INT) AS hour_of_day,
    COUNT(*) AS tx_count,
    SUM(Class) AS fraud_count,
    ROUND(100.0 * AVG(Class), 4) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN Class = 1 THEN Amount ELSE 0.0 END), 2) AS fraud_exposure_eur
FROM fraud_transactions_raw
GROUP BY CAST(FLOOR((Time / 3600.0) % 24) AS INT)
ORDER BY hour_of_day;

-- 2. Causal trailing 100-transaction window features (no future leakage)
SELECT
    Time,
    Amount,
    Class,
    Time - COALESCE(LAG(Time, 1) OVER (ORDER BY Time), Time) AS tx_time_delta,
    AVG(Amount) OVER (
        ORDER BY Time
        ROWS BETWEEN 99 PRECEDING AND CURRENT ROW
    ) AS trailing_100_avg_amt,
    STDDEV_SAMP(Amount) OVER (
        ORDER BY Time
        ROWS BETWEEN 99 PRECEDING AND CURRENT ROW
    ) AS trailing_100_std_amt
FROM fraud_transactions_raw;

# Credit Card Fraud Detection and Economic Decisioning

## Why I Built This
Catching fraud on a payment network is a balancing act. If you set the risk threshold too aggressively, you block real cardholders at checkout and lose both transaction revenue and customer trust. If you leave it too loose, chargeback losses pile up fast.

For this project, I used real European credit card transaction data (`creditcard.csv`, 284,807 transactions with 492 confirmed frauds, or 0.1727%) to build a fraud scoring pipeline and connect it directly to a transaction-level profit and loss decision engine. Rather than just flagging transactions as fraud or not fraud, the engine decides between approving, sending a 2FA challenge, or declining based on the dollar value at risk and customer friction cost.

## How the Pipeline Works

1. **Temporal Split Without Leakage**
   Because the dataset spans about 48 hours of transactions, I sorted everything chronologically and split it into 70% training (199,364 rows, 384 frauds), 10% validation and calibration (28,481 rows, 33 frauds), and 20% out-of-time test (56,962 rows, 75 frauds).

2. **SQL, PySpark, MapReduce, and Feature Engineering**
   I used DuckDB SQL, PySpark (`src/spark_hive_etl.py`), and HiveQL (`hive_queries.hql`) to aggregate hourly fraud rates and compute causal backward-looking features. These include Spark SQL trailing 100-transaction window averages and z-scores, MapReduce RDD amount-tier aggregations, cyclical hour-of-day encodings, micro-transaction flags for card testing (10 EUR or less), inter-transaction time gaps, and summary distance norms across the anonymized PCA components.

3. **Model Comparison and Calibration**
   I benchmarked four model families on the out-of-time test split: balanced Logistic Regression, a two-layer Neural Network (MLP), HistGradientBoosting, and XGBoost. Because raw weighted XGBoost probabilities are pushed away from true base rates, I applied Platt sigmoid calibration on the validation split so the predicted probabilities reflect actual fraud odds.

4. **Active Learning for Fraud Ops Queues**
   Manual fraud investigation is expensive. I simulated an active learning loop starting from 1,500 labeled transactions and queried up to 12,000 labels using uncertainty sampling versus random sampling.

5. **Bayesian Expected Value 3-Tier Engine**
   Using a unit-economics model (2.0% interchange revenue on approved spend, 25 EUR friction cost on false declines, 85% pass rate and 1.50 EUR cost on 2FA challenges, and 90% fraud block rate for 2FA), the engine picks whichever action (Approve, Step-Up 2FA, or Hard Decline) maximizes expected net value for each individual transaction.

## Results on the Out-of-Time Test Set

### Model Performance (56,962 Transactions, 75 Frauds)

| Model | PR-AUC | ROC-AUC | Brier Score | Precision at 0.5 | Recall at 0.5 |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.8065 | 0.9804 | 0.03815 | 2.50% | 92.00% |
| Neural Network (MLP) | 0.7851 | 0.9737 | 0.00042 | 88.89% | 74.67% |
| HistGradientBoosting | 0.7622 | 0.9698 | 0.00414 | 27.96% | 78.67% |
| XGBoost (Raw) | 0.7931 | 0.9851 | 0.00084 | 65.17% | 77.33% |
| XGBoost (Platt Calibrated) | 0.7931 | 0.9851 | 0.00040 | 90.16% | 73.33% |

### Active Learning Savings
At 2,500 reviewed labels, uncertainty sampling discovered 52 frauds and reached 0.7861 PR-AUC, while random sampling found 18 frauds and reached 0.6942 PR-AUC. By 6,000 reviewed labels, uncertainty sampling reached 0.8008 PR-AUC (117 frauds found) compared to 0.7630 for random sampling (25 frauds found).

### Decision Policy Comparison

| Policy | Fraud Dollars Saved | Good Spend Disrupted | False Declines (of 56,887) | Net Gain vs Approve All |
| --- | --- | --- | --- | --- |
| Approve All | 0.00% | 0.000% | 0 (0.00 bps) | 0.00 EUR |
| Naive Cutoff (0.50) | 52.46% | 0.011% | 6 (1.05 bps) | 3,721.54 EUR |
| 3-Tier Static | 52.46% | 0.014% | 8 (1.41 bps) | 3,590.20 EUR |
| Bayesian EV 3-Tier | 65.36% | 0.020% | 2 (0.35 bps) | 3,449.79 EUR |

The main takeaway here is how much better the customer experience gets when you route borderline transactions to 2FA instead of declining them outright. The Bayesian EV engine drops false declines down to just 2 out of 56,887 legitimate transactions (0.35 basis points) while lifting fraud-dollar capture from 52.5% to 65.4%.

## Visualizations

### Fraud Patterns by Time and Ticket Size
![Fraud EDA](figures/01_eda_fraud_patterns.png)

### Out-of-Time Model Curves and Active Learning
![Model Benchmark and Active Learning](figures/02_model_benchmark_and_active_learning.png)

### Threshold Sweep and 3-Tier Policy Economics
![Economic Decision Engine](figures/03_economic_decision_engine.png)

### TreeSHAP Drivers, Calibration, and Stability (PSI)
![SHAP Calibration Stability](figures/04_shap_calibration_stability.png)

Top model drivers from exact TreeSHAP are `V4` (1.247), `v_fraud_composite` (0.968), `V14` (0.868), `v_l2_norm` (0.770), and `V12` (0.742). Out-of-time PSI stays low across the board, with the calibrated score at 0.060 and transaction amount at 0.012.

## How to Run

Place `creditcard.csv` inside `data/` before running locally (`data/creditcard.csv` is excluded from Git because GitHub rejects files over 100 MB).

```bash
pip install -r requirements.txt
python run_pipeline.py
python src/spark_hive_etl.py
```

The Spark and MapReduce pipeline (`src/spark_hive_etl.py`, matching `hive_queries.hql`) runs locally on PySpark 4.3.0 with OpenJDK 17. It computes hourly fraud exposure with Spark SQL, builds causal trailing 100-transaction window features (`Window.orderBy("Time").rowsBetween(-99, 0)`), and aggregates amount tiers via RDD `map` and `reduceByKey`. On Windows without `HADOOP_HOME` (`winutils.exe`), Spark SQL executes via the local in-memory catalog and switches automatically to `enableHiveSupport()` when `HADOOP_HOME` is present on a cluster.

-- Queries for a Databricks AI/BI (Lakeview) dashboard on top of fraud_predictions.
-- Dashboards -> Create dashboard -> Data -> "Create from SQL", add each query as a dataset,
-- then add a widget for each one. Replace `workspace.fraud_detection` if you used another catalog/schema.

-- 1. KPI counters
SELECT COUNT(*)                                             AS transactions,
       SUM(is_fraud)                                        AS fraud_cases,
       ROUND(SUM(CASE WHEN is_fraud = 1 THEN amt END), 0)   AS fraud_losses,
       ROUND(SUM(CASE WHEN is_fraud = 1 AND is_fraud_pred = 1 THEN amt END)
             / SUM(CASE WHEN is_fraud = 1 THEN amt END) * 100, 1) AS pct_fraud_dollars_caught,
       SUM(is_fraud_pred)                                   AS alerts,
       ROUND(SUM(is_fraud * is_fraud_pred) / SUM(is_fraud_pred) * 100, 1) AS alert_precision_pct
FROM workspace.fraud_detection.fraud_predictions;

-- 2. Daily fraud vs. caught (line chart)
SELECT DATE(trans_date_trans_time) AS day,
       COUNT(*) AS transactions, SUM(is_fraud) AS fraud, SUM(is_fraud * is_fraud_pred) AS caught
FROM workspace.fraud_detection.fraud_predictions
GROUP BY 1 ORDER BY 1;

-- 3. Fraud by merchant category (bar chart)
SELECT category, SUM(is_fraud) AS fraud_cases, ROUND(AVG(is_fraud) * 100, 3) AS fraud_rate_pct,
       ROUND(SUM(CASE WHEN is_fraud = 1 THEN amt END), 0) AS fraud_losses
FROM workspace.fraud_detection.fraud_predictions
GROUP BY category ORDER BY fraud_losses DESC;

-- 4. Hour-of-day x weekday heatmap
SELECT HOUR(trans_date_trans_time) AS hour, DATE_FORMAT(trans_date_trans_time, 'E') AS weekday,
       ROUND(AVG(is_fraud) * 100, 2) AS fraud_rate_pct
FROM workspace.fraud_detection.fraud_predictions
GROUP BY 1, 2;

-- 5. Fraud rate by state (map: US states)
SELECT state, ROUND(AVG(is_fraud) * 100, 3) AS fraud_rate_pct, SUM(is_fraud) AS fraud_cases
FROM workspace.fraud_detection.fraud_predictions
GROUP BY state;

-- 6. Review queue: open high-risk alerts (table)
SELECT trans_date_trans_time, cc_num, merchant, category, amt, city, state,
       ROUND(fraud_score, 4) AS fraud_score, risk_level
FROM workspace.fraud_detection.fraud_predictions
WHERE risk_level IN ('HIGH', 'MEDIUM')
ORDER BY fraud_score DESC
LIMIT 200;

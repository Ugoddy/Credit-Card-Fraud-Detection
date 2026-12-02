# Databricks stage

The Databricks stage re-runs the pipeline on a **Lakehouse**: Delta tables in a medallion layout, Spark window functions for the features, MLflow experiment tracking, the **Unity Catalog** model registry, and Spark batch scoring. It all runs as one scheduled job.

```
Volume (CSV) ─► transactions_bronze ─► transactions_silver ─► transactions_features ─► MLflow + UC model @champion ─► fraud_predictions ─► SQL dashboard
   01_ingest            01_ingest              02_features                    03_train                       04_batch_scoring
```

| Notebook | What it does |
|---|---|
| `_setup.py` | Reads the catalog/schema widgets and makes the `fraud_detection` package importable |
| `01_ingest.py` | Loads CSVs from a UC volume into Bronze, then cleans and validates them into Silver |
| `02_features.py` | PySpark velocity features (`fraud_detection/spark_features.py`) produce the Gold table |
| `03_train.py` | Compares 3 models as MLflow runs and registers the best one as `fraud_model@champion` |
| `04_batch_scoring.py` | Loads `@champion` as a Spark UDF, scores every transaction and writes `fraud_predictions` |
| `dashboard_queries.sql` | Six queries for a Databricks AI/BI dashboard |

All four notebooks were run end to end on local PySpark 4.3 with MLflow 3.18. Only the Databricks-only calls (`dbutils`, volumes, `OPTIMIZE`) were stubbed. `tests/test_spark_features.py` checks that the Spark features match the pandas ones exactly.

---

## Option A: click-through in the UI (easiest)

1. Sign up for **Databricks Free Edition** at https://www.databricks.com/learn/free-edition.
2. **Workspace → Create → Git folder** and paste your GitHub repo URL. This brings in the code, including the `fraud_detection` package the notebooks import.
3. Get the data (optional). Download the Kaggle dataset, then go to **Catalog → workspace → Create schema** `fraud_detection`. Inside it, **Create volume** `raw` and upload `fraudTrain.csv` + `fraudTest.csv`.
   *If you skip this step, notebook 01 generates synthetic data instead.*
4. Open the notebooks in `databricks/notebooks/` and run them **in order (01 → 04)** on *Serverless* compute.
5. Look at the results:
   - **Experiments** (left menu): the `credit-card-fraud-detection` runs, with metrics for each model
   - **Catalog → workspace → fraud_detection → Models**: `fraud_model`, with the `@champion` alias
   - **Catalog → … → Tables**: `transactions_bronze/silver/features`, `fraud_predictions`
6. Build the dashboard: **Dashboards → Create dashboard → Data → Create from SQL**. Paste each query from `databricks/dashboard_queries.sql` and add a chart for each.

## Option B: deploy as a job with Asset Bundles (CI/CD style)

`databricks.yml` at the repo root defines the job **ingest → features → train → batch_score** on serverless compute, scheduled daily (paused by default).

```bash
# install the CLI: https://docs.databricks.com/dev-tools/cli/install.html
databricks auth login --host https://<your-workspace>.cloud.databricks.com
databricks bundle validate
databricks bundle deploy            # uploads code + creates the job
databricks bundle run fraud_pipeline
```

To use a different catalog, run `databricks bundle deploy --var="catalog=main"`.

## Notes

- **Pandas vs Spark:** features are computed in Spark (where the scale is). Training uses scikit-learn on the driver, which is fine for the ~1.85M Kaggle rows. The trained model is then applied in parallel through `mlflow.pyfunc.spark_udf`.
- **Model packaging:** `code_paths` ships the `fraud_detection` package inside the MLflow model, so it loads on any cluster. `pyfunc_predict_fn="predict_proba"` makes the UDF return probabilities rather than 0/1 labels.
- **Classic clusters:** add a `job_clusters` block to `databricks.yml` and set `job_cluster_key` on each task.

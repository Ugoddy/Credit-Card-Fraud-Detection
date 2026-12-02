# Databricks notebook source
# MAGIC %md
# MAGIC ### Shared setup
# MAGIC Run by every pipeline notebook with `%run ./_setup`: it reads the catalog and schema widgets and makes the `fraud_detection` package importable from the repo.

# COMMAND ----------

import os
import sys
from pathlib import Path

dbutils.widgets.text("catalog", "workspace", "Unity Catalog")
dbutils.widgets.text("schema", "fraud_detection", "Schema")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
DB = f"{CATALOG}.{SCHEMA}"
RAW_VOLUME = f"/Volumes/{CATALOG}/{SCHEMA}/raw"
MODEL_NAME = f"{DB}.fraud_model"

# repo root = first parent folder that contains the fraud_detection package
_here = Path(os.getcwd())
REPO_ROOT = next(p for p in [_here, *_here.parents] if (p / "fraud_detection").is_dir())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

print(f"Using {DB} | repo root: {REPO_ROOT}")

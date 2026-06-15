# ====
# template.py
# ====

# script to automatically generate the structure of project 

# ----
# python template.py
# ----

# imports 
import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='[%(asctime)s]: %(message)s:')

# Ensure this script resolves to the root directory
PROJECT_ROOT = Path(__file__).parent.resolve()

list_of_files = [
    # --- src core ---
    "src/__init__.py",
    "src/logger_exception.py",
    "src/utils.py",

    # --- src/components ---
    "src/components/__init__.py",
    "src/components/data_ingestion.py",
    "src/components/data_validation.py",
    "src/components/data_transformation.py",
    "src/components/model_selection.py",
    "src/components/model_trainer.py",

    # --- src/pipeline ---
    "src/pipeline/__init__.py",
    "src/pipeline/train_pipeline.py",
    "src/pipeline/predict_pipeline.py",

    # --- artifacts/data ---
    "artifacts/data/train.csv",
    "artifacts/data/test.csv",

    # --- artifacts/models ---
    "artifacts/models/model.pkl",

    # --- artifacts/reports ---
    "artifacts/reports/status.json",
    "artifacts/reports/threshold.json",
    "artifacts/reports/champion_meta.json",

    # --- artifacts/rules ---
    "artifacts/rules/schema.yaml",
    "artifacts/rules/transformation.yaml",
    "artifacts/rules/scaling_params.json",
    "artifacts/rules/model_columns.json",

    # --- artifacts/transformed ---
    "artifacts/transformed/train.npy",
    "artifacts/transformed/test.npy",

    # --- artifacts/logs  ---
    # "artifacts/logs/",
    # "artifacts/uploads/",

    # --- UI_templates ---
    "UI_templates/index.html",
    "UI_templates/single_prediction.html",
    "UI_templates/batch_prediction.html",
    "UI_templates/model_status.html",

    # --- root level ---
    "app.py",
    "Dockerfile",
    ".dockerignore",
    "requirements.txt",
    "setup.py",
    "README.md",
    "eda.ipynb",
]

for filepath in list_of_files:
    absolute_path = PROJECT_ROOT / filepath
    filedir = absolute_path.parent

    # Create directory structure if it doesn't exist
    if filedir != PROJECT_ROOT:
        os.makedirs(filedir, exist_ok=True)

    # Create empty file if missing
    if not absolute_path.exists():
        with open(absolute_path, "w") as f:
            pass
        logging.info(f"Creating empty file: {filepath}")
    else:
        logging.info(f"Skipping: {filepath} already exists")
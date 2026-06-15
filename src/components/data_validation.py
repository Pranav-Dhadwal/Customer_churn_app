# ==============================================================================
# data_validation.py
# ==============================================================================
# Validates the split training data artifact against our master schema.yaml configuration.
# 
# 
# DataValidationConfig : path configurations
# load_schema : loads schema and returns columns 
# validate_all_rules : call load_schema, make report, check duplicated, check missing cols and type mismatch add to reprot, dump report to validation status, log the anomalities if any
# 
# if type or col mismatch = validation fail else pass 
# 
# Execute as module:     python -m src.components.data_validation
# ==============================================================================

import os
import sys
import yaml
import json
import pandas as pd
from dataclasses import dataclass
from src.logger_exception import logger, CustomException

@dataclass
class DataValidationConfig:
    status_file_path: str = os.path.join("artifacts", "reports", "status.json")
    schema_file_path: str = os.path.join("artifacts", "rules", "schema.yaml")

class DataValidation:
    def __init__(self):
        self.validation_config = DataValidationConfig()

    def load_schema(self) -> dict:
        """Loads and returns the defined schema from the yaml configuration file."""
        try:
            with open(self.validation_config.schema_file_path, "r") as f:
                schema = yaml.safe_load(f)
            return schema["columns"]
        except Exception as e:
            raise CustomException(e, sys)

    def validate_all_rules(self, df_path: str) -> bool:
        """Performs a full data quality audit tracking names, types, nulls, and duplicates."""
        logger.info(f"Starting Data Validation for file: {df_path}")
        
        df = pd.read_csv(df_path)
        schema_columns = self.load_schema()
        all_cols = list(df.columns)

        os.makedirs(os.path.dirname(self.validation_config.status_file_path), exist_ok=True)

        validation_report = {
            "validation_status": True,
            "validated_file": df_path,
            "dataset_metrics": {
                "total_rows": len(df),
                "total_columns": len(all_cols),
                "duplicate_rows_count": int(df.duplicated().sum())
            },
            "errors": {
                "missing_columns": [],
                "type_mismatches": {}
            },
            "null_value_report": {} 
        }

        # If any duplicate records exist, flag the status as false
        if validation_report["dataset_metrics"]["duplicate_rows_count"] > 0:
            validation_report["validation_status"] = False

        # Audit columns, check data types, and count nulls
        for col, expected_type in schema_columns.items():
            if col not in all_cols:
                validation_report["errors"]["missing_columns"].append(col)
                validation_report["validation_status"] = False
            else:
                # 1. Check Data Types (with object/str safety normalization)
                actual_type = str(df[col].dtype)
                
                exp = 'str' if expected_type in ['object', 'str'] else expected_type
                act = 'str' if any(t in actual_type for t in ['object', 'str', 'O']) else actual_type
                
                if 'int' in expected_type: exp = 'int'
                if 'int' in actual_type: act = 'int'
                if 'float' in expected_type: exp = 'float'
                if 'float' in actual_type: act = 'float'

                if exp != act:
                    validation_report["errors"]["type_mismatches"][col] = {
                        "expected": expected_type,
                        "got": actual_type
                    }
                    validation_report["validation_status"] = False

                # 2. Track Null Values directly mapping column name keys
                null_count = int(df[col].isnull().sum())
                if null_count > 0:
                    validation_report["null_value_report"][col] = {
                        "missing_records": null_count,
                        "missing_percentage": f"{round((null_count / len(df)) * 100, 2)}%"
                    }

        # Write the comprehensive nested dictionary report to artifacts/status.json
        with open(self.validation_config.status_file_path, "w") as f:
            json.dump(validation_report, f, indent=4)
                
        # Consolidate log messaging based on findings
        if validation_report["validation_status"]:
            logger.info("Data Validation successful! Dataset matches schema rules perfectly.")
        else:
            num_missing = len(validation_report["errors"]["missing_columns"])
            num_mismatched = len(validation_report["errors"]["type_mismatches"])
            dup_count = validation_report["dataset_metrics"]["duplicate_rows_count"]
            null_cols = list(validation_report["null_value_report"].keys())
            
            log_msg = f"Data Validation failed! Quality metrics summary:"
            if dup_count > 0:
                log_msg += f"\n  - Duplication: Found {dup_count} duplicate row(s)"
            if num_missing > 0:
                log_msg += f"\n  - Missing Columns: {validation_report['errors']['missing_columns']}"
            if num_mismatched > 0:
                log_msg += f"\n  - Type Mismatches: {list(validation_report['errors']['type_mismatches'].keys())}"
            if len(null_cols) > 0:
                log_msg += f"\n  - Null Column Names: {null_cols}"
                
            logger.error(log_msg)

        return validation_report["validation_status"]

if __name__ == "__main__":
    try:
        train_csv_path = os.path.join("artifacts", "data", "train.csv")
        validator = DataValidation()
        status = validator.validate_all_rules(train_csv_path)
    except Exception as e:
        logger.error(str(e))
# ==============================================================================
# data_transformation.py
# ==============================================================================
# Cleans, scales, and encodes train/test CSVs into numpy arrays for model training.
#
# DataTransformationConfig : path configurations 
# _load_yaml_config : load the rules regarding data transformation , which to drop which to keep, num col, cat cols and target col 
# _fix_total_charges : designed to fix the total charges column that had empty string resuted to col having object col insted of int or float
# initiate_data_transformation : first load train and test files, fix toatal charges and save updated files, run validation if fail stop else continue 
#                                then add target value to train/test data and drop as per rules and apply scalar on numerical and on hot encoding on categorical col 
#                                encode the cols to ensure order remail same, convert the train test to numpy arrays and save them inside transformed
#                                also save the scalar info along the way
#
# Execute as module:     python -m src.components.data_transformation
# ==============================================================================

import os
import sys
import yaml
import json
import pandas as pd
import numpy as np
from dataclasses import dataclass
from src.logger_exception import logger, CustomException
from src.components.data_validation import DataValidation


@dataclass
class DataTransformationConfig:
    transformation_yaml_path: str = os.path.join("artifacts", "rules", "transformation.yaml")
    model_columns_path: str       = os.path.join("artifacts", "rules", "model_columns.json")
    scaling_params_path: str      = os.path.join("artifacts", "rules", "scaling_params.json")
    train_data_path: str          = os.path.join("artifacts", "data", "train.csv")
    test_data_path: str           = os.path.join("artifacts", "data", "test.csv")
    train_arr_path: str           = os.path.join("artifacts", "transformed", "train.npy")
    test_arr_path: str            = os.path.join("artifacts", "transformed", "test.npy")


class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()

    def _load_yaml_config(self) -> tuple:
        """Reads column lists from transformation.yaml."""
        try:
            with open(self.config.transformation_yaml_path, "r") as f:
                config = yaml.safe_load(f)
            return (
                config.get("numerical_columns", []),
                config.get("categorical_columns", []),
                config.get("drop_columns", []),
                config.get("target_column", ["Churn Value"])[0]
            )
        except Exception as e:
            raise CustomException(e, sys)

    def _fix_total_charges(self, df: pd.DataFrame) -> pd.DataFrame:
        """Converts Total Charges from object to float.
        New customers (Tenure Months == 0) with empty Total Charges are filled with 0.0.
        """
        if "Total Charges" in df.columns:
            df["Total Charges"] = df["Total Charges"].replace(r'^\s*$', np.nan, regex=True)
            df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
            df.loc[df["Tenure Months"] == 0, "Total Charges"] = 0.0
        return df

    def initiate_data_transformation(self):
        """Cleans, validates, scales, and encodes train/test data into numpy arrays."""
        try:
            logger.info("Loading train and test datasets...")
            train_df = pd.read_csv(self.config.train_data_path)
            test_df  = pd.read_csv(self.config.test_data_path)

            # --- STEP 1: CLEAN and DROP DUPLICATES ---
            logger.info("Fixing Total Charges dtype...")
            train_df = self._fix_total_charges(train_df)
            test_df  = self._fix_total_charges(test_df)

            # dropping duplicated
            train_df.drop_duplicates(inplace=True)
            test_df.drop_duplicates(inplace=True)

            # Save cleaned CSVs back so validation sees correct types
            train_df.to_csv(self.config.train_data_path, index=False)
            test_df.to_csv(self.config.test_data_path, index=False)
            logger.info("Cleaned CSVs saved back to artifacts.")

            # --- STEP 2: VALIDATE ---
            logger.info("Running data validation on cleaned data...")
            validator = DataValidation()
            if not validator.validate_all_rules(self.config.train_data_path):
                logger.error("Transformation halted — validation failed.")
                return None

            # --- STEP 3: FEATURE / TARGET SPLIT ---
            logger.info("Splitting features and target...")
            num_cols, cat_cols, drop_cols, target_col = self._load_yaml_config()

            # Explicitly drop leakage/redundant columns
            train_df.drop(columns=[c for c in drop_cols if c in train_df.columns], inplace=True)
            test_df.drop(columns=[c for c in drop_cols if c in test_df.columns], inplace=True)

            y_train = train_df[target_col].values
            y_test  = test_df[target_col].values

            X_train = train_df[num_cols + cat_cols].copy()
            X_test  = test_df[num_cols + cat_cols].copy()

            # --- STEP 4: SCALE NUMERICAL COLUMNS ---
            logger.info("Scaling numerical columns using train statistics...")
            scaling_params = {}
            for col in num_cols:
                mean_val = float(X_train[col].mean())
                std_val  = float(X_train[col].std()) if X_train[col].std() != 0 else 1.0

                scaling_params[col] = {"mean": mean_val, "std": std_val}

                X_train[col] = (X_train[col] - mean_val) / std_val
                X_test[col]  = (X_test[col]  - mean_val) / std_val

            os.makedirs(os.path.dirname(self.config.scaling_params_path), exist_ok=True)
            with open(self.config.scaling_params_path, "w") as f:
                json.dump(scaling_params, f, indent=4)
            logger.info(f"Scaling params saved to {self.config.scaling_params_path}")

            # --- STEP 5: ONE-HOT ENCODING ---
            logger.info("Applying one-hot encoding to categorical columns...")
            X_train_encoded = pd.get_dummies(X_train, columns=cat_cols, drop_first=True, dtype=float, dummy_na=True)
            X_test_encoded  = pd.get_dummies(X_test,  columns=cat_cols, drop_first=True, dtype=float, dummy_na=True)

            # Align test to train column structure
            X_train_encoded, X_test_encoded = X_train_encoded.align(X_test_encoded, join='left', axis=1, fill_value=0.0)

            # --- STEP 6: SAVE MODEL COLUMNS ---
            model_columns = list(X_train_encoded.columns)
            with open(self.config.model_columns_path, "w") as f:
                json.dump(model_columns, f, indent=4)
            logger.info(f"Model columns saved to {self.config.model_columns_path}")

            # --- STEP 7: EXPORT NUMPY ARRAYS ---
            logger.info("Exporting final numpy arrays...")
            train_arr = np.c_[X_train_encoded.values, y_train]
            test_arr  = np.c_[X_test_encoded.values,  y_test]

            os.makedirs(os.path.dirname(self.config.train_arr_path), exist_ok=True)
            np.save(self.config.train_arr_path, train_arr)
            np.save(self.config.test_arr_path,  test_arr)

            logger.info("Transformation complete.")
            return train_arr, test_arr

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    try:
        transformer = DataTransformation()
        transformer.initiate_data_transformation()
    except Exception as e:
        logger.error(str(e))
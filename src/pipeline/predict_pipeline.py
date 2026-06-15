# ==============================================================================
# predict_pipeline.py
# ==============================================================================
# Inference engine for single and batch predictions.
# Loads model and artifacts once at init, applies same transformations as training.
#
# Usage:
#   python -m src.pipeline.predict_pipeline
# ==============================================================================

import os
import sys
import json
import yaml
import numpy as np
import pandas as pd
from dataclasses import dataclass
from src.logger_exception import logger, CustomException
from src.utils import load_object


@dataclass
class PredictPipelineConfig:
    model_path:               str = os.path.join("artifacts", "models", "model.pkl")
    threshold_path:           str = os.path.join("artifacts", "reports", "threshold.json")
    transformation_yaml_path: str = os.path.join("artifacts", "rules", "transformation.yaml")
    scaling_params_path:      str = os.path.join("artifacts", "rules", "scaling_params.json")
    model_columns_path:       str = os.path.join("artifacts", "rules", "model_columns.json")


class PredictPipeline:
    def __init__(self):
        self.config = PredictPipelineConfig()

        if not os.path.exists(self.config.model_path):
            raise Exception("model.pkl missing — run training pipeline first.")
        self.model = load_object(file_path=self.config.model_path)

        if os.path.exists(self.config.threshold_path):
            with open(self.config.threshold_path, "r") as f:
                meta = json.load(f)
            self.threshold = meta.get("threshold", 0.5)
            logger.info(f"Loaded decision threshold: {self.threshold:.3f}")
        else:
            self.threshold = 0.5
            logger.warning("threshold.json missing — defaulting to 0.5.")

        if not os.path.exists(self.config.scaling_params_path):
            raise Exception("scaling_params.json missing — run training pipeline first.")
        with open(self.config.scaling_params_path, "r") as f:
            self.scaling_params = json.load(f)

        if not os.path.exists(self.config.model_columns_path):
            raise Exception("model_columns.json missing — run training pipeline first.")
        with open(self.config.model_columns_path, "r") as f:
            self.expected_columns = json.load(f)

        with open(self.config.transformation_yaml_path, "r") as f:
            config = yaml.safe_load(f)
        self.num_cols = config.get("numerical_columns", [])
        self.cat_cols = config.get("categorical_columns", [])

    def _fix_total_charges(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies same Total Charges fix as training transformation."""
        if "Total Charges" in df.columns:
            df["Total Charges"] = df["Total Charges"].replace(r'^\s*$', np.nan, regex=True)
            df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
            if "Tenure Months" in df.columns:
                df.loc[df["Tenure Months"] == 0, "Total Charges"] = 0.0
        return df

    def _flag_invalid_rows(self, df: pd.DataFrame) -> tuple:
        """
        Separates valid and invalid rows.
        Invalid = any null in a critical column after cleaning.
        Returns (valid_df, invalid_df with reason column).
        """
        critical_cols = [c for c in self.num_cols if c in df.columns]
        null_mask = df[critical_cols].isnull().any(axis=1)

        invalid_df = df[null_mask].copy()
        invalid_df["invalid_reason"] = df[critical_cols].isnull().apply(
            lambda row: f"Null in: {', '.join(row.index[row].tolist())}", axis=1
        )
        valid_df = df[~null_mask].copy()

        if len(invalid_df) > 0:
            logger.warning(f"{len(invalid_df)} invalid row(s) flagged and excluded from prediction.")

        return valid_df, invalid_df

    def predict(self, features: pd.DataFrame) -> dict:
        """
        Runs inference on input DataFrame.
        Invalid rows are flagged and returned separately — pipeline never halts on bad data.
        """
        try:
            logger.info(f"PredictPipeline triggered for {len(features)} row(s).")

            X_raw = features[self.num_cols + self.cat_cols].copy()

            # Step 1: Fix Total Charges
            X_raw = self._fix_total_charges(X_raw)

            # Step 2: Flag and separate invalid rows
            valid_df, invalid_df = self._flag_invalid_rows(X_raw)

            if len(valid_df) == 0:
                logger.error("No valid rows to predict on after null check.")
                return {
                    "predictions": [],
                    "probabilities": [],
                    "risk_tiers": [],
                    "confidence_levels": [],
                    "invalid_rows": invalid_df.to_dict(orient="records")
                }

            # Step 3: Scale numerical columns using training params
            logger.info("Applying scaling parameters...")
            for col in self.num_cols:
                if col in self.scaling_params and col in valid_df.columns:
                    mean_val = self.scaling_params[col]["mean"]
                    std_val  = self.scaling_params[col]["std"]
                    valid_df[col] = (valid_df[col] - mean_val) / std_val

            # Step 4: One-hot encode — must match drop_first=True from training
            logger.info("Encoding categorical columns...")
            X_encoded = pd.get_dummies(valid_df, columns=self.cat_cols, drop_first=True, dtype=float, dummy_na=True)

            # Step 5: Align to training column structure
            X_encoded = X_encoded.reindex(columns=self.expected_columns, fill_value=0.0)

            # Step 6: Predict
            probabilities = self.model.predict_proba(X_encoded.values)[:, 1]

            predictions      = []
            prob_percentages = []
            risk_tiers       = []
            confidence_levels = []

            for prob in probabilities:
                prob_percentages.append(f"{prob * 100:.1f}%")
                predictions.append("LIKELY TO CHURN" if prob >= self.threshold else "LIKELY TO STAY")

                distance = abs(prob - self.threshold)
                if distance >= 0.30:
                    confidence_levels.append("HIGH CONFIDENCE")
                elif distance >= 0.15:
                    confidence_levels.append("MEDIUM CONFIDENCE")
                else:
                    confidence_levels.append("LOW CONFIDENCE")

                if prob >= 0.80:
                    risk_tiers.append("HIGH RISK")
                elif prob >= 0.40:
                    risk_tiers.append("MEDIUM RISK")
                else:
                    risk_tiers.append("LOW RISK")

            return {
                "predictions":      predictions,
                "probabilities":    prob_percentages,
                "risk_tiers":       risk_tiers,
                "confidence_levels": confidence_levels,
                "invalid_rows":     invalid_df.to_dict(orient="records")
            }

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    try:
        mock_data = {
            "Gender": ["Female"],
            "Senior Citizen": ["No"],
            "Partner": ["Yes"],
            "Dependents": ["Yes"],
            "Tenure Months": [72],
            "Phone Service": ["Yes"],
            "Multiple Lines": ["No"],
            "Internet Service": ["DSL"],
            "Online Security": ["Yes"],
            "Online Backup": ["Yes"],
            "Device Protection": ["Yes"],
            "Tech Support": ["Yes"],
            "Streaming TV": ["No"],
            "Streaming Movies": ["No"],
            "Contract": ["Two year"],
            "Paperless Billing": ["No"],
            "Payment Method": ["Bank transfer (automatic)"],
            "Monthly Charges": [10.0],
            "Total Charges": [1200.0]
        }

        input_df = pd.DataFrame(mock_data)
        pipeline = PredictPipeline()
        result   = pipeline.predict(input_df)

        print("\n" + "=" * 50)
        print("INFERENCE SUCCESSFUL")
        print("=" * 50)
        print(f"Probability   : {result['probabilities'][0]}")
        print(f"Risk Tier     : {result['risk_tiers'][0]}")
        print(f"Prediction    : {result['predictions'][0]}")
        print(f"Confidence    : {result['confidence_levels'][0]}")
        print("=" * 50)

    except Exception as e:
        print(f"Error: {e}")
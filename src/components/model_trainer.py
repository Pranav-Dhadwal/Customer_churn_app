# ==============================================================================
# model_trainer.py
# ==============================================================================
# Final training stage. model_selection.py already ran the race — champion won.
# This module:
#   1. Loads transformed numpy arrays
#   2. Tunes the champion with a focused search space
#   3. Checks for overfitting via train/CV recall gap — halts if exceeded
#   4. Finds the optimal decision threshold via precision-recall curve
#   5. Saves model.pkl + threshold.json + updates champion_meta.json
#
# Usage:
#   1. Activate environment:  churn_env\Scripts\activate
#   2. Execute as module:     python -m src.components.model_trainer
# ==============================================================================

import os
import sys
import json
import numpy as np
from dataclasses import dataclass
from scipy.stats import randint, uniform, loguniform
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    recall_score,
    precision_score,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    cohen_kappa_score,
    log_loss,
    brier_score_loss,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from src.logger_exception import logger, CustomException
from src.utils import save_object

@dataclass
class ModelTrainerConfig:
    train_arr_path:     str = os.path.join("artifacts", "transformed", "train.npy")
    test_arr_path:      str = os.path.join("artifacts", "transformed", "test.npy")
    model_output_path:  str = os.path.join("artifacts", "models", "model.pkl")
    threshold_path:     str = os.path.join("artifacts", "reports", "threshold.json")
    meta_path:          str = os.path.join("artifacts", "reports", "champion_meta.json")
    model_columns_path: str = os.path.join("artifacts", "rules", "model_columns.json")

class ModelTrainer:
    N_ITER          = 30
    CV_FOLDS        = 5
    RANDOM_STATE    = 42
    MIN_RECALL_TARGET = 0.85
    OVERFIT_TOLERANCE = 0.08

    def __init__(self):
        self.config = ModelTrainerConfig()
        self._cv = StratifiedKFold(
            n_splits=self.CV_FOLDS, shuffle=True, random_state=self.RANDOM_STATE
        )
        self._factory = {
            "XGBoost": {
                "base_estimator": XGBClassifier(eval_metric="logloss", random_state=self.RANDOM_STATE, verbosity=0, tree_method="hist"),
                "params": {
                    "learning_rate": loguniform(0.005, 0.1), "n_estimators": randint(200, 1000),
                    "max_depth": randint(3, 8), "min_child_weight": randint(1, 11),
                    "scale_pos_weight": uniform(2.0, 4.0), "subsample": uniform(0.6, 0.4),
                    "colsample_bytree": uniform(0.6, 0.4), "reg_alpha": loguniform(1e-3, 5.0),
                    "reg_lambda": loguniform(1e-3, 10.0),
                }
            },
            "GradientBoosting": {
                "base_estimator": GradientBoostingClassifier(random_state=self.RANDOM_STATE),
                "params": {
                    "learning_rate": loguniform(0.005, 0.1), "n_estimators": randint(200, 1000),
                    "max_depth": randint(3, 8), "min_samples_split": randint(2, 20),
                    "min_samples_leaf": randint(1, 15), "subsample": uniform(0.6, 0.4)
                }
            },
            "RandomForest": {
                "base_estimator": RandomForestClassifier(class_weight="balanced", random_state=self.RANDOM_STATE, n_jobs=-1),
                "params": {
                    "n_estimators": randint(200, 1000), "max_depth": [None] + list(range(5, 40, 5)),
                    "min_samples_split": randint(2, 20), "min_samples_leaf": randint(1, 15), "max_features": uniform(0.1, 0.8)
                }
            },
            "LogisticRegression": {
                "base_estimator": LogisticRegression(solver="saga", penalty="elasticnet", max_iter=7000, class_weight="balanced", random_state=self.RANDOM_STATE),
                "params": {
                    "C": loguniform(0.005, 20), "l1_ratio": uniform(0.0, 1.0)
                }
            }
        }

    def _extract_feature_importance(self, model, model_name, feature_names):
        """Universal feature importance extractor."""
        try:
            if model_name == "XGBoost":
                model.get_booster().feature_names = feature_names
                importance = model.get_booster().get_score(importance_type="gain")
                return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10])
            elif model_name in ["RandomForest", "GradientBoosting"]:
                feat_imp = dict(zip(feature_names, model.feature_importances_))
                return dict(sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)[:10])
            elif model_name == "LogisticRegression":
                feat_imp = dict(zip(feature_names, np.abs(model.coef_[0])))
                return dict(sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)[:10])
            return {"note": "Feature importance not implemented"}
        except Exception as e:
            logger.warning(f"Feature importance extraction failed: {e}")
            return {"error": "Extraction failed"}

    def _tune(self, X_train, y_train, model_name):
        search = RandomizedSearchCV(
            estimator=self._factory[model_name]["base_estimator"],
            param_distributions=self._factory[model_name]["params"],
            n_iter=self.N_ITER, cv=self._cv, scoring="recall", n_jobs=-1,
            random_state=self.RANDOM_STATE, return_train_score=True
        )
        search.fit(X_train, y_train)
        return search.best_estimator_, search.best_params_

    def _check_overfit(self, model, X_train, y_train):
        cv_scores = cross_validate(model, X_train, y_train, cv=self._cv, scoring="recall", return_train_score=True, n_jobs=-1)
        train_rec, cv_rec = cv_scores["train_score"].mean(), cv_scores["test_score"].mean()
        gap = train_rec - cv_rec
        if gap > self.OVERFIT_TOLERANCE:
            raise CustomException(f"Overfitting detected: gap {gap:.4f} > {self.OVERFIT_TOLERANCE}", sys)
        return float(cv_rec), float(gap)

    def _find_threshold(self, model, X_test, y_test):
        y_proba = model.predict_proba(X_test)[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
        candidates = [(t, p, r) for t, p, r in zip(thresholds, precisions[:-1], recalls[:-1]) if r >= self.MIN_RECALL_TARGET]
        
        if candidates:
            best = max(candidates, key=lambda x: 2 * x[1] * x[2] / (x[1] + x[2] + 1e-9))
            return float(best[0])
        f1s = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-9)
        return float(thresholds[f1s.argmax()])

    def initiate_model_trainer(self):
        try:
            with open(self.config.meta_path, "r") as f: meta = json.load(f)
            champion_name = meta["champion_name"]
            
            train_arr, test_arr = np.load(self.config.train_arr_path), np.load(self.config.test_arr_path)
            X_train, y_train = train_arr[:, :-1], train_arr[:, -1]
            X_test, y_test = test_arr[:, :-1], test_arr[:, -1]

            model, best_params = self._tune(X_train, y_train, champion_name)
            cv_rec, overfit_gap = self._check_overfit(model, X_train, y_train)
            threshold = self._find_threshold(model, X_test, y_test)

            y_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_proba >= threshold).astype(int)
            test_rec = float(recall_score(y_test, y_pred))
            generalization_gap = float(cv_rec - test_rec)

            # --- Feature Importance ---
            with open(self.config.model_columns_path, "r") as f: feature_names = json.load(f)
            top_features = self._extract_feature_importance(model, champion_name, feature_names)

            # --- Save Model & Threshold ---
            os.makedirs(os.path.dirname(self.config.model_output_path), exist_ok=True)
            save_object(self.config.model_output_path, model)
            
            with open(self.config.threshold_path, "w") as f:
                json.dump({"model_type": champion_name, "threshold": threshold, "best_params": best_params}, f, indent=2)

            # --- Update Champion Meta ---
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            
            updated_meta = {
                "champion_name": champion_name,
                "best_params": best_params,
                "threshold": threshold,
                "cv_recall": cv_rec,
                "overfit_gap": overfit_gap,
                "generalization_gap": generalization_gap,
                "test_recall": test_rec,
                "precision": float(precision_score(y_test, y_pred)),
                "f1": float(f1_score(y_test, y_pred)),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
                "roc_auc": float(roc_auc_score(y_test, y_proba)),
                "pr_auc": float(average_precision_score(y_test, y_proba)),
                "mcc": float(matthews_corrcoef(y_test, y_pred)),
                "cohen_kappa": float(cohen_kappa_score(y_test, y_pred)),
                "log_loss": float(log_loss(y_test, y_proba)),
                "brier_score": float(brier_score_loss(y_test, y_proba)),
                "true_positives": int(tp),
                "false_positives": int(fp),
                "true_negatives": int(tn),
                "false_negatives": int(fn),
                "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
                "miss_rate": float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0,
                "false_discovery_rate": float(fp / (fp + tp)) if (fp + tp) > 0 else 0.0,
                "feature_importance": top_features,
                "all_models_cv_recall": meta.get("all_models_cv_recall", {}),
            }

            with open(self.config.meta_path, "w") as f:
                json.dump(updated_meta, f, indent=2)
            
            logger.info("Champion meta updated successfully.")
            logger.info(f"Overfit Gap        : {overfit_gap:.4f} (train - CV recall)")
            logger.info(f"Generalization Gap : {generalization_gap:.4f} (CV - test recall)")
            return self.config.model_output_path, threshold

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    try:
        ModelTrainer().initiate_model_trainer()
    except Exception as e:
        logger.error(str(e))
        raise
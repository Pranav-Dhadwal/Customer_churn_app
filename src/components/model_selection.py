# ==============================================================================
# model_selection.py
# ==============================================================================
# Benchmarks multiple models on recall, picks the champion via 5-fold CV.
# 
# min recall - recall focused why ? we need to capture more churners, so recall is best rather than focusing on overall accuracy 
# ModelSelection : basic details of model with minor parameter tuning using RandomizedSearchCV
# Candidate models : GradientBoostingClassifier, RandomForestClassifier, LogisticRegression, XGBClassifier
# train and select champion : will evaluate recall of all models and apply randomizedsearchcv on all model and test the recall, info of higest recall will be stored
# final evaluation of model using numerious metrics and saving data to champion_meta file
# 
# Execute as module:     python -m src.components.model_selection
# ==============================================================================

import os
import sys
import json
import numpy as np
from scipy.stats import randint, uniform, loguniform
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    # metircs break down
    classification_report,
    recall_score,                       # to capture real churners ( True positive )
    accuracy_score,                     # overall accuracy ( churner and non churners combiner accuracy )
    precision_score,                    # how many result were TP out of predicted ones 
    f1_score,                           # balanced score for recall and precison
    roc_auc_score,                      # tells how well our model performing ( operated on both and check how often it is correct )
    confusion_matrix,                   # actual number tell about TP, TN, FP, FN
    average_precision_score,            # PR AUC - tell aggressiveness ( best if close to 1 , worse if closer to 0)
    matthews_corrcoef,                  # evaluate over all model performance ( 1 (best), 0(random guess), -1(worst))  
    balanced_accuracy_score,            # average of recall of both result classes 
    log_loss,                           # tells how confident model is in prediction ( better if close to 0)
    cohen_kappa_score,                  # calculated expected accuracy with observed ( 1, 0, -1)
    brier_score_loss,                   # difference between confidence and actual outcome (better if close to 0)
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier
from src.logger_exception import logger, CustomException

# Minimum CV recall a champion must achieve — pipeline halts if no model meets this
MIN_RECALL_THRESHOLD = 0.80


class ModelSelection:
    META_PATH    = os.path.join("artifacts", "reports", "champion_meta.json")
    N_ITER       = 30
    CV_FOLDS     = 5
    RANDOM_STATE = 42

    def __init__(self):
        self._cv = StratifiedKFold(
            n_splits=self.CV_FOLDS, shuffle=True, random_state=self.RANDOM_STATE
        )

    def _build_models(self, scale_pos_weight: float) -> dict:
        """Builds model definitions with dynamically calculated class imbalance weight."""
        return {
            "GradientBoosting": (
                GradientBoostingClassifier(random_state=self.RANDOM_STATE),
                {
                    "learning_rate":     loguniform(0.01, 0.3),
                    "n_estimators":      randint(100, 600),
                    "max_depth":         randint(2, 7),
                    "min_samples_split": randint(2, 20),
                    "min_samples_leaf":  randint(1, 10),
                    "subsample":         uniform(0.6, 0.4),
                },
            ),
            "XGBoost": (
                XGBClassifier(
                    eval_metric="logloss",
                    scale_pos_weight=scale_pos_weight,  # dynamically calculated
                    random_state=self.RANDOM_STATE,
                    verbosity=0,
                ),
                {
                    "learning_rate":    loguniform(0.01, 0.3),
                    "n_estimators":     randint(100, 600),
                    "max_depth":        randint(3, 10),
                    "subsample":        uniform(0.6, 0.4),
                    "colsample_bytree": uniform(0.6, 0.4),
                    "reg_alpha":        loguniform(1e-4, 10),
                    "reg_lambda":       loguniform(1e-4, 10),
                    "gamma":            uniform(0, 0.5),
                },
            ),
            "RandomForest": (
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=self.RANDOM_STATE,
                    n_jobs=-1,
                ),
                {
                    "n_estimators":      randint(100, 600),
                    "max_depth":         [None] + list(range(5, 31, 5)),
                    "max_features":      uniform(0.1, 0.9),
                    "min_samples_split": randint(2, 20),
                    "min_samples_leaf":  randint(1, 10),
                    "bootstrap":         [True, False],
                },
            ),
            "LogisticRegression": (
                LogisticRegression(
                    solver="saga",
                    penalty="elasticnet",
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=self.RANDOM_STATE,
                ),
                {
                    "C":        loguniform(0.01, 10),
                    "l1_ratio": uniform(0.0, 1.0),
                },
            ),
        }

    def train_and_select_champion(self, train_arr, test_arr):
        try:
            logger.info("Splitting training and test input data")
            X_train, y_train = train_arr[:, :-1], train_arr[:, -1]
            X_test,  y_test  = test_arr[:, :-1],  test_arr[:, -1]

            # Calculate scale_pos_weight dynamically from training data
            neg = np.sum(y_train == 0)
            pos = np.sum(y_train == 1)
            scale_pos_weight = float(neg / pos)
            logger.info(f"Class distribution — Negative: {neg}, Positive: {pos}, scale_pos_weight: {scale_pos_weight:.2f}")

            models = self._build_models(scale_pos_weight)

            best_recall     = 0
            best_model_name = None
            best_model_obj  = None
            best_params     = {}
            results         = {}

            # ------------------------------------------------------------------
            # Tune every candidate with RandomizedSearchCV
            # ------------------------------------------------------------------
            for name, (model, params) in models.items():
                logger.info(f"[{name}] Starting RandomizedSearchCV (n_iter={self.N_ITER}, cv={self.CV_FOLDS}) ...")

                search = RandomizedSearchCV(
                    estimator=model,
                    param_distributions=params,
                    n_iter=self.N_ITER,
                    cv=self._cv,
                    scoring="recall",
                    n_jobs=-1,
                    random_state=self.RANDOM_STATE,
                    verbose=0,
                    return_train_score=True,
                )
                search.fit(X_train, y_train)

                cv_recall = search.best_score_
                logger.info(f"[{name}] CV Recall: {cv_recall:.4f} | Best params: {search.best_params_}")
                results[name] = {"cv_recall": cv_recall, "params": search.best_params_}

                if cv_recall > best_recall:
                    best_recall     = cv_recall
                    best_model_name = name
                    best_model_obj  = search.best_estimator_
                    best_params     = search.best_params_

            # ------------------------------------------------------------------
            # Minimum recall threshold check
            # ------------------------------------------------------------------
            if best_recall < MIN_RECALL_THRESHOLD:
                logger.error(
                    f"No model achieved minimum recall threshold of {MIN_RECALL_THRESHOLD}. "
                    f"Best was {best_model_name} with {best_recall:.4f}. Pipeline halted."
                )
                return None

            # ------------------------------------------------------------------
            # Evaluate champion on held-out test set
            # ------------------------------------------------------------------
            y_pred = best_model_obj.predict(X_test)
            y_prob = best_model_obj.predict_proba(X_test)[:, 1]

            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

            test_recall       = recall_score(y_test, y_pred)
            accuracy          = accuracy_score(y_test, y_pred)
            bal_accuracy      = balanced_accuracy_score(y_test, y_pred)
            precision         = precision_score(y_test, y_pred)
            f1                = f1_score(y_test, y_pred)
            roc_auc           = roc_auc_score(y_test, y_prob)
            pr_auc            = average_precision_score(y_test, y_prob)
            mcc               = matthews_corrcoef(y_test, y_pred)
            kappa             = cohen_kappa_score(y_test, y_pred)
            logloss           = log_loss(y_test, y_prob)
            brier             = brier_score_loss(y_test, y_prob)

            specificity       = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            miss_rate         = fn / (fn + tp) if (fn + tp) > 0 else 0.0
            fdr               = fp / (fp + tp) if (fp + tp) > 0 else 0.0
            generalization_gap = abs(best_recall - test_recall)

            report = classification_report(y_test, y_pred)

            # ------------------------------------------------------------------
            # Log summary
            # ------------------------------------------------------------------
            logger.info("=" * 60)
            logger.info("CV Recall summary across all models:")
            for n, r in sorted(results.items(), key=lambda x: -x[1]["cv_recall"]):
                marker = " <-- champion" if n == best_model_name else ""
                logger.info(f"  {n:25s} {r['cv_recall']:.4f}{marker}")
            logger.info("=" * 60)
            logger.info(f"Champion           : {best_model_name}")
            logger.info(f"CV Recall          : {best_recall:.4f}")
            logger.info(f"Test Recall        : {test_recall:.4f}")
            logger.info(f"Generalization Gap : {generalization_gap:.4f}" + (" ⚠ possible overfit" if generalization_gap > 0.05 else ""))
            logger.info(f"Accuracy           : {accuracy:.4f}")
            logger.info(f"Precision          : {precision:.4f}")
            logger.info(f"F1                 : {f1:.4f}")
            logger.info(f"ROC-AUC            : {roc_auc:.4f}")
            logger.info(f"PR-AUC             : {pr_auc:.4f}")
            logger.info(f"MCC                : {mcc:.4f}")
            logger.info(f"TP={tp}  FP={fp}  TN={tn}  FN={fn}")
            logger.info(f"Classification Report:\n{report}")

            # ------------------------------------------------------------------
            # Build and persist metrics dict
            # ------------------------------------------------------------------
            metrics = {
                "champion_name":         best_model_name,
                "best_params":           best_params,
                "cv_recall":             float(best_recall),
                "test_recall":           float(test_recall),
                "generalization_gap":    float(generalization_gap),
                "accuracy":              float(accuracy),
                "balanced_accuracy":     float(bal_accuracy),
                "precision":             float(precision),
                "f1":                    float(f1),
                "roc_auc":               float(roc_auc),
                "pr_auc":                float(pr_auc),
                "mcc":                   float(mcc),
                "cohen_kappa":           float(kappa),
                "log_loss":              float(logloss),
                "brier_score":           float(brier),
                "true_positives":        int(tp),
                "false_negatives":       int(fn),
                "false_positives":       int(fp),
                "true_negatives":        int(tn),
                "specificity":           float(specificity),
                "miss_rate":             float(miss_rate),
                "false_discovery_rate":  float(fdr),
                "classification_report": report,
                "all_models_cv_recall":  {n: r["cv_recall"] for n, r in results.items()},
            }

            os.makedirs(os.path.dirname(self.META_PATH), exist_ok=True)
            with open(self.META_PATH, "w") as f:
                json.dump(metrics, f, indent=2, default=str)

            logger.info(f"Champion metrics saved to {self.META_PATH}")
            return metrics

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    train_path = os.path.join("artifacts", "transformed", "train.npy")
    test_path  = os.path.join("artifacts", "transformed", "test.npy")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("Error: Arrays not found. Please run Data Transformation first.")
        sys.exit(1)

    try:
        train_arr = np.load(train_path)
        test_arr  = np.load(test_path)

        selector = ModelSelection()
        metrics  = selector.train_and_select_champion(train_arr, test_arr)

        if metrics:
            print(f"\nChampion: {metrics['champion_name']}")
            print(f"CV Recall          : {metrics['cv_recall']:.4f}")
            print(f"Test Recall        : {metrics['test_recall']:.4f}")
            print(f"Generalization Gap : {metrics['generalization_gap']:.4f}")
            print(f"PR-AUC             : {metrics['pr_auc']:.4f}")
            print(f"MCC                : {metrics['mcc']:.4f}")
            print(f"\nClassification Report:\n{metrics['classification_report']}")
    except Exception as e:
        raise
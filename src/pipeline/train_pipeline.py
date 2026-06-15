# ==============================================================================
# train_pipeline.py
# ==============================================================================
# Master orchestration script that chains ingestion, transformation, and 
# model benchmarking components into a unified execution sequence.
#
# Usage:
#   python -m src.pipeline.train_pipeline
# ==============================================================================

import sys
from src.logger_exception import logger, CustomException
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_selection import ModelSelection
from src.components.model_trainer import ModelTrainer

class TrainPipeline:
    def __init__(self):
        pass

    def run_pipeline(self):
        try:
            logger.info("Starting complete Training Pipeline execution sequence...")

            # Step 1: Data Ingestion
            logger.info("--- Phase 1: Ingesting Raw Customer Data ---")
            ingestion = DataIngestion()
            ingestion.initiate_data_ingestion()

            # Step 2: Data Transformation
            logger.info("--- Phase 2: Running Data Transformation (Clearing Leakage) ---")
            transformation = DataTransformation()
            train_arr, test_arr = transformation.initiate_data_transformation()

            # Step 3: Model Selection (The Scout)
            logger.info("--- Phase 3: Commencing Model Selection Scouting Race ---")
            scout = ModelSelection()
            metrics = scout.train_and_select_champion(train_arr, test_arr)
            if metrics is None:
                raise Exception("Model selection failed — no model met the minimum recall threshold.")
            logger.info(f"Scouting complete. Identified optimal baseline architecture: {metrics['champion_name']}")

            # Step 4: Model Trainer (The Booster + Threshold Optimizer)
            logger.info("--- Phase 4: Squeezing Recall via Intensive Champion Training ---")
            trainer = ModelTrainer()
            model_path, threshold = trainer.initiate_model_trainer()
            
            logger.info("============================================================")
            logger.info(f"SUCCESS: Pipeline complete! Model saved to {model_path}")
            logger.info(f"Production decision threshold locked at: {threshold:.3f}")
            logger.info("============================================================")
            print("🚀 Training Pipeline Execution Complete. Artifacts updated successfully.")

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.run_pipeline()
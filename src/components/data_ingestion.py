# ==============================================================================
# data_ingestion.py
# ==============================================================================
# Extracts raw customer data
#
# DataIngestionConfig : data path configuration
# DataIngestion : Reads excel, convert it to csv, split it to train test and save them as csv 
# 
# 
# Execute as module:     python -m src.components.data_ingestion
# ==============================================================================

import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from src.logger_exception import logger, CustomException

@dataclass
class DataIngestionConfig:
    source_path: str = os.path.join('artifacts', 'data', 'Telco_customer_churn.xlsx')
    train_data_path: str = os.path.join('artifacts', 'data', 'train.csv')
    test_data_path: str = os.path.join('artifacts', 'data', 'test.csv')

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logger.info("Starting Data Ingestion component")
        try:
            logger.info(f"Reading Excel dataset from source: {self.ingestion_config.source_path}")

            df = pd.read_excel(self.ingestion_config.source_path)
            new_file = self.ingestion_config.source_path.replace('.xlsx', '.csv')
            df.to_csv(new_file, index=False)

            df = pd.read_csv(new_file)

            logger.info("Raw Excel dataset successfully saved as CSV artifact")

            logger.info("Performing train-test split (80/20)")
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42, stratify=df['Churn Value'])

            train_set.to_csv(self.ingestion_config.train_data_path, index=False)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False)
            
            logger.info("Data Ingestion successfully completed")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            logger.error("An error occurred during data ingestion")
            raise CustomException(e, sys)

if __name__ == "__main__":
    obj = DataIngestion()
    try:
        # This will run the ingestion using whatever file name is here
        train_data, test_data = obj.initiate_data_ingestion()
        print(f"Train path: {train_data} | Test path: {test_data}")
    except Exception as e:
        # Instead of 'pass', print the detailed error to your terminal
        print(f"\n❌ DATA INGESTION FAILED!")
        print(f"Detailed Error: {e}\n") 
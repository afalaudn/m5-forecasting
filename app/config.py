"""Application Configuration"""

from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# M5 Dataset files
M5_FILES = {
    "calendar": "calendar.csv",
    "sell_prices": "sell_prices.csv",
    "sales_train": "sales_train_validation.csv",
    "sales_eval": "sales_train_evaluation.csv",
}

# Feature parameters
FORECAST_HORIZON = 28
LAG_FEATURES = [7, 14, 28]
ROLLING_WINDOWS = [7, 14, 28]

# Training parameters
TRAIN_END_DATE = "2016-04-24"
VALID_DAYS = 28
TEST_DAYS = 28

# API settings
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

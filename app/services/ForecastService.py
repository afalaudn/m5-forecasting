"""Forecast Service - Business logic for demand forecasting"""

from datetime import datetime
from typing import Optional
import pandas as pd
import numpy as np
from pathlib import Path

from app.config import MODELS_DIR, RAW_DATA_DIR


class ForecastService:
    """Service class for demand forecasting using trained model."""
    
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.model_version = "0.1.0"
        self.calendar = None
        self._load_model()
        self._load_calendar()
    
    def _load_model(self):
        """Load the trained model."""
        model_path = MODELS_DIR / "lightgbm_model.pkl"
        
        if model_path.exists():
            import joblib
            model_data = joblib.load(model_path)
            self.model = model_data["model"]
            self.feature_columns = model_data["feature_columns"]
            print(f"Model loaded: {len(self.feature_columns)} features")
        else:
            print("Warning: Model not found. Run training first.")
            
    def _load_calendar(self):
        """Load calendar data for date features."""
        calendar_path = RAW_DATA_DIR / "calendar.csv"
        
        if calendar_path.exists():
            self.calendar = pd.read_csv(calendar_path, parse_dates=["date"])
            
    def _create_features(
        self, 
        store_id: str, 
        item_id: str, 
        date: str
    ) -> pd.DataFrame:
        """Create features for a single prediction request."""
        date_parsed = pd.to_datetime(date)
        
        # Create base features
        features = {
            "wm_yr_wk": 0,  # Would need lookup
            "wday": date_parsed.weekday() + 1,
            "month": date_parsed.month,
            "year": date_parsed.year,
            "day": date_parsed.day,
            "dayofweek": date_parsed.dayofweek,
            "is_weekend": int(date_parsed.dayofweek >= 5),
            "is_month_start": int(date_parsed.is_month_start),
            "is_month_end": int(date_parsed.is_month_end),
            "has_event": 0,
            "sell_price": 0,  # Would need lookup
        }
        
        # Add lag features (placeholder - would need historical data)
        for lag in [7, 14, 28]:
            features[f"lag_{lag}"] = 0
            
        # Add rolling features (placeholder)
        for window in [7, 14, 28]:
            features[f"rolling_mean_{window}"] = 0
            features[f"rolling_std_{window}"] = 0
            features[f"rolling_max_{window}"] = 0
            
        # Create DataFrame with all required columns
        df = pd.DataFrame([features])
        
        # Ensure all feature columns exist
        for col in self.feature_columns or []:
            if col not in df.columns:
                df[col] = 0
                
        return df
    
    def predict(
        self, 
        store_id: str, 
        item_id: str, 
        date: str
    ) -> dict:
        """
        Generate prediction for given store, item, and date.
        
        Args:
            store_id: Store identifier
            item_id: Item identifier  
            date: Prediction date (YYYY-MM-DD)
            
        Returns:
            Prediction result with confidence interval
        """
        if self.model is None:
            # Return mock prediction if model not loaded
            import random
            prediction = round(random.uniform(1, 20), 2)
        else:
            # Create features and predict
            features_df = self._create_features(store_id, item_id, date)
            X = features_df[self.feature_columns]
            prediction = float(self.model.predict(X)[0])
            prediction = max(0, prediction)  # Clip negative
        
        # Estimate confidence interval (simple approach)
        std_estimate = prediction * 0.2  # 20% of prediction
        
        return {
            "store_id": store_id,
            "item_id": item_id,
            "date": date,
            "prediction": round(prediction, 2),
            "confidence_interval": {
                "lower": round(max(0, prediction - 1.96 * std_estimate), 2),
                "upper": round(prediction + 1.96 * std_estimate, 2)
            },
            "model_version": self.model_version,
            "timestamp": datetime.now().isoformat()
        }
    
    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None

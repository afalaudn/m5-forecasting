"""Model Training Service - Train and evaluate LightGBM model"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
from mlflow.models import infer_signature
import joblib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error
from app.config import PROCESSED_DATA_DIR, MODELS_DIR


class ModelTrainer:
    """Train and evaluate demand forecasting model."""
    
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.target_column = "sales"
        
        # Default LightGBM parameters
        self.params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "n_jobs": -1,
        }
        
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load processed train/valid/test data."""
        train = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
        valid = pd.read_parquet(PROCESSED_DATA_DIR / "valid.parquet")
        test = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")
        
        print(f"Train shape: {train.shape}")
        print(f"Valid shape: {valid.shape}")
        print(f"Test shape: {test.shape}")
        
        return train, valid, test
    
    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature columns for training."""
        exclude_cols = [
            "id", "item_id", "dept_id", "cat_id", "store_id", "state_id",
            "d", "date", "sales", "sales_log",
            "event_name_1", "event_type_1", "weekday"
        ]
        
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        
        # Only keep numeric columns
        numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        
        return numeric_cols
    
    def prepare_data(
        self, 
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "sales"
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare X and y for training."""
        X = df[feature_cols].copy()
        y = df[target_col].copy()
        
        # Handle missing values
        X = X.fillna(0)
        
        return X, y
    
    def train(
        self,
        train_df: pd.DataFrame,
        valid_df: pd.DataFrame,
        num_boost_round: int = 1000,
        early_stopping_rounds: int = 50,
        use_mlflow: bool = True
    ) -> lgb.Booster:
        """
        Train LightGBM model.
        
        Args:
            train_df: Training data
            valid_df: Validation data
            num_boost_round: Max boosting rounds
            early_stopping_rounds: Early stopping patience
            use_mlflow: Whether to log to MLflow
        """
        # Get feature columns
        self.feature_columns = self.get_feature_columns(train_df)
        print(f"Using {len(self.feature_columns)} features")
        
        # Prepare data
        X_train, y_train = self.prepare_data(train_df, self.feature_columns)
        X_valid, y_valid = self.prepare_data(valid_df, self.feature_columns)
        
        # Create LightGBM datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data)
        
        # Train with MLflow logging
        if use_mlflow:
            mlflow.set_experiment("m5-forecasting")
            
            with mlflow.start_run():
                # Log parameters
                mlflow.log_params(self.params)
                mlflow.log_param("num_features", len(self.feature_columns))
                mlflow.log_param("train_size", len(train_df))
                mlflow.log_param("valid_size", len(valid_df))
                
                # Train model
                evals_result = {}
                self.model = lgb.train(
                    self.params,
                    train_data,
                    num_boost_round=num_boost_round,
                    valid_sets=[train_data, valid_data],
                    valid_names=["train", "valid"],
                    callbacks=[
                        lgb.early_stopping(early_stopping_rounds),
                        lgb.log_evaluation(100),
                        lgb.record_evaluation(evals_result)
                    ]
                )
                
                # Attach evals_result to model (for notebook compatibility)
                self.model.evals_result_ = evals_result
                
                # Evaluate
                metrics = self.evaluate(valid_df)
                
                # Log metrics
                mlflow.log_metrics(metrics)
                
                # Log model with signature and input example
                input_example = X_train.head()
                signature = infer_signature(X_train, y_train)
                
                mlflow.lightgbm.log_model(
                    self.model, 
                    "model",
                    signature=signature,
                    input_example=input_example
                )
                
                print(f"\nValidation Metrics: {metrics}")
        else:
            # Train without MLflow
            evals_result = {}
            self.model = lgb.train(
                self.params,
                train_data,
                num_boost_round=num_boost_round,
                valid_sets=[train_data, valid_data],
                valid_names=["train", "valid"],
                callbacks=[
                    lgb.early_stopping(early_stopping_rounds),
                    lgb.log_evaluation(100),
                    lgb.record_evaluation(evals_result)
                ]
            )
            
            # Attach evals_result to model
            self.model.evals_result_ = evals_result
            
        return self.model
    
    def evaluate(self, df: pd.DataFrame) -> Dict[str, float]:
        """Evaluate model on given data."""
        X, y_true = self.prepare_data(df, self.feature_columns)
        y_pred = self.model.predict(X)
        
        # Clip negative predictions to 0
        y_pred = np.clip(y_pred, 0, None)
        
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        
        return {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
        }
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Generate predictions."""
        X, _ = self.prepare_data(df, self.feature_columns)
        predictions = self.model.predict(X)
        
        # Clip negative predictions
        predictions = np.clip(predictions, 0, None)
        
        return predictions
    
    def save_model(self, filename: str = "lightgbm_model.pkl"):
        """Save trained model."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / filename
        
        model_data = {
            "model": self.model,
            "feature_columns": self.feature_columns,
            "params": self.params
        }
        
        joblib.dump(model_data, model_path)
        print(f"Model saved to {model_path}")
        
    def load_model(self, filename: str = "lightgbm_model.pkl"):
        """Load trained model."""
        model_path = MODELS_DIR / filename
        
        model_data = joblib.load(model_path)
        self.model = model_data["model"]
        self.feature_columns = model_data["feature_columns"]
        self.params = model_data["params"]
        
        print(f"Model loaded from {model_path}")
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get feature importance."""
        importance = pd.DataFrame({
            "feature": self.feature_columns,
            "importance": self.model.feature_importance(importance_type="gain")
        })
        importance = importance.sort_values("importance", ascending=False)
        
        return importance.head(top_n)

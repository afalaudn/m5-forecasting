"""Feature Engineering Service"""

import pandas as pd
import numpy as np
from typing import List, Optional
from pathlib import Path
from app.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, LAG_FEATURES, ROLLING_WINDOWS


class FeatureEngineer:

    def __init__(self):
        self.calendar = None
        self.prices = None
        self.sales = None
        
    def load_data(self):
        """Load raw data files."""
        print("Loading calendar data...")
        self.calendar = pd.read_csv(RAW_DATA_DIR / "calendar.csv", parse_dates=["date"])
        
        print("Loading price data...")
        self.prices = pd.read_csv(RAW_DATA_DIR / "sell_prices.csv")
        
        print("Loading sales data...")
        self.sales = pd.read_csv(RAW_DATA_DIR / "sales_train_validation.csv")
        
        print(f"Data loaded: {len(self.sales)} items")
        
    def melt_sales_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert wide format sales to long format."""
        id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
        
        df_melted = df.melt(
            id_vars=id_cols,
            var_name="d",
            value_name="sales"
        )
        return df_melted
    
    def add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add calendar-based features."""
        # Merge with calendar
        df = df.merge(
            self.calendar[["d", "date", "wm_yr_wk", "weekday", "wday", 
                          "month", "year", "event_name_1", "event_type_1"]],
            on="d",
            how="left"
        )
        
        # Extract date features
        df["day"] = df["date"].dt.day
        df["dayofweek"] = df["date"].dt.dayofweek
        df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)
        df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
        df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
        
        # Event features
        df["has_event"] = df["event_name_1"].notna().astype(int)
        
        return df
    
    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price-related features."""
        df = df.merge(
            self.prices,
            on=["store_id", "item_id", "wm_yr_wk"],
            how="left"
        )
        
        # Price change features (will be calculated per item-store group)
        return df
    
    def add_lag_features(
        self, 
        df: pd.DataFrame, 
        lags: List[int] = None,
        target_col: str = "sales"
    ) -> pd.DataFrame:
        """Add lag features for time series."""
        if lags is None:
            lags = LAG_FEATURES
            
        df = df.sort_values(["id", "date"])
        
        for lag in lags:
            df[f"lag_{lag}"] = df.groupby("id")[target_col].shift(lag)
            
        return df
    
    def add_rolling_features(
        self, 
        df: pd.DataFrame,
        windows: List[int] = None,
        target_col: str = "sales"
    ) -> pd.DataFrame:
        """Add rolling statistics features."""
        if windows is None:
            windows = ROLLING_WINDOWS
            
        df = df.sort_values(["id", "date"])
        
        for window in windows:
            # Rolling mean
            df[f"rolling_mean_{window}"] = (
                df.groupby("id")[target_col]
                .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
            )
            
            # Rolling std
            df[f"rolling_std_{window}"] = (
                df.groupby("id")[target_col]
                .transform(lambda x: x.shift(1).rolling(window, min_periods=1).std())
            )
            
            # Rolling max
            df[f"rolling_max_{window}"] = (
                df.groupby("id")[target_col]
                .transform(lambda x: x.shift(1).rolling(window, min_periods=1).max())
            )
            
        return df
    
    def create_features(
        self, 
        sample_size: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Main method to create all features.
        
        Args:
            sample_size: Number of items to sample (for faster testing)
        """
        if self.sales is None:
            self.load_data()
        
        # Optionally sample items for faster processing
        if sample_size:
            item_ids = self.sales["id"].unique()[:sample_size]
            sales_subset = self.sales[self.sales["id"].isin(item_ids)]
        else:
            sales_subset = self.sales
            
        print(f"Processing {len(sales_subset)} items...")
        
        # Melt to long format
        print("Converting to long format...")
        df = self.melt_sales_data(sales_subset)
        
        # Add features
        print("Adding calendar features...")
        df = self.add_calendar_features(df)
        
        print("Adding price features...")
        df = self.add_price_features(df)
        
        print("Adding lag features...")
        df = self.add_lag_features(df)
        
        print("Adding rolling features...")
        df = self.add_rolling_features(df)
        
        # Target transformation
        df["sales_log"] = np.log1p(df["sales"])
        
        print(f"Features created. Shape: {df.shape}")
        return df
    
    def train_test_split(
        self, 
        df: pd.DataFrame,
        valid_days: int = 28,
        test_days: int = 28
    ) -> tuple:
        """
        Time-based train/valid/test split.
        
        Args:
            df: Feature dataframe
            valid_days: Number of days for validation
            test_days: Number of days for test
            
        Returns:
            train_df, valid_df, test_df
        """
        df = df.sort_values("date")
        max_date = df["date"].max()
        
        test_start = max_date - pd.Timedelta(days=test_days)
        valid_start = test_start - pd.Timedelta(days=valid_days)
        
        train_df = df[df["date"] < valid_start]
        valid_df = df[(df["date"] >= valid_start) & (df["date"] < test_start)]
        test_df = df[df["date"] >= test_start]
        
        print(f"Train: {len(train_df)}, Valid: {len(valid_df)}, Test: {len(test_df)}")
        
        return train_df, valid_df, test_df
    
    def save_processed_data(
        self, 
        train_df: pd.DataFrame,
        valid_df: pd.DataFrame,
        test_df: pd.DataFrame
    ):
        """Save processed datasets."""
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        
        train_df.to_parquet(PROCESSED_DATA_DIR / "train.parquet", index=False)
        valid_df.to_parquet(PROCESSED_DATA_DIR / "valid.parquet", index=False)
        test_df.to_parquet(PROCESSED_DATA_DIR / "test.parquet", index=False)
        
        print(f"Data saved to {PROCESSED_DATA_DIR}")

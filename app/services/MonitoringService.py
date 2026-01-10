"""Monitoring Service - Data drift detection with Evidently"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List

from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.metrics import (
    DataDriftTable,
    DatasetDriftMetric,
    ColumnDriftMetric,
)

from app.config import PROCESSED_DATA_DIR, PROJECT_ROOT


class MonitoringService:
    """Monitor data drift and model performance."""
    
    def __init__(self):
        self.reports_dir = PROJECT_ROOT / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        # Columns to monitor for drift
        self.numerical_features = [
            "sell_price", "lag_7", "lag_14", "lag_28",
            "rolling_mean_7", "rolling_mean_14", "rolling_mean_28",
            "rolling_std_7", "rolling_std_14", "rolling_std_28",
        ]
        
        self.categorical_features = [
            "dayofweek", "month", "is_weekend", "has_event"
        ]
        
    def load_reference_data(self) -> pd.DataFrame:
        """Load training data as reference."""
        return pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    
    def load_current_data(self) -> pd.DataFrame:
        """Load current/production data."""
        # For now, use test data as current data
        return pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")
    
    def get_column_mapping(self) -> ColumnMapping:
        """Define column mapping for Evidently."""
        return ColumnMapping(
            target="sales",
            prediction=None,
            numerical_features=self.numerical_features,
            categorical_features=self.categorical_features,
        )
    
    def generate_drift_report(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        save_html: bool = True
    ) -> Dict:
        """
        Generate data drift report.
        
        Args:
            reference_data: Reference/training data
            current_data: Current/production data
            save_html: Whether to save HTML report
            
        Returns:
            Drift metrics dictionary
        """
        column_mapping = self.get_column_mapping()
        
        # Create drift report
        report = Report(metrics=[
            DatasetDriftMetric(),
            DataDriftTable(),
        ])
        
        # Select only available columns
        available_num = [c for c in self.numerical_features if c in reference_data.columns]
        available_cat = [c for c in self.categorical_features if c in reference_data.columns]
        
        columns_to_check = available_num + available_cat + ["sales"]
        
        ref_subset = reference_data[columns_to_check].fillna(0)
        cur_subset = current_data[columns_to_check].fillna(0)
        
        # Run report
        report.run(
            reference_data=ref_subset,
            current_data=cur_subset,
            column_mapping=ColumnMapping(
                target="sales",
                numerical_features=available_num,
                categorical_features=available_cat,
            )
        )
        
        # Save HTML report
        if save_html:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = self.reports_dir / f"drift_report_{timestamp}.html"
            report.save_html(str(report_path))
            print(f"Report saved to: {report_path}")
        
        # Extract metrics
        result = report.as_dict()
        
        return self._parse_drift_results(result)
    
    def _parse_drift_results(self, result: Dict) -> Dict:
        """Parse Evidently report results."""
        metrics = result.get("metrics", [])
        
        drift_summary = {
            "timestamp": datetime.now().isoformat(),
            "dataset_drift": False,
            "drift_share": 0.0,
            "drifted_columns": [],
        }
        
        for metric in metrics:
            metric_id = metric.get("metric", "")
            result_data = metric.get("result", {})
            
            if "DatasetDriftMetric" in metric_id:
                drift_summary["dataset_drift"] = result_data.get("dataset_drift", False)
                drift_summary["drift_share"] = result_data.get("share_of_drifted_columns", 0.0)
                drift_summary["number_of_columns"] = result_data.get("number_of_columns", 0)
                drift_summary["number_of_drifted_columns"] = result_data.get("number_of_drifted_columns", 0)
                
        return drift_summary
    
    def check_drift(self, threshold: float = 0.3) -> Dict:
        """
        Check if drift exceeds threshold.
        
        Args:
            threshold: Maximum acceptable drift share
            
        Returns:
            Drift check results with recommendation
        """
        reference = self.load_reference_data()
        current = self.load_current_data()
        
        drift_metrics = self.generate_drift_report(reference, current)
        
        requires_retraining = drift_metrics["drift_share"] > threshold
        
        return {
            **drift_metrics,
            "threshold": threshold,
            "requires_retraining": requires_retraining,
            "recommendation": "Retrain model" if requires_retraining else "Model OK"
        }
    
    def generate_quality_report(
        self,
        data: pd.DataFrame,
        save_html: bool = True
    ) -> Dict:
        """Generate data quality report."""
        report = Report(metrics=[DataQualityPreset()])
        
        columns_to_check = [c for c in self.numerical_features + ["sales"] 
                          if c in data.columns]
        data_subset = data[columns_to_check].fillna(0)
        
        report.run(reference_data=None, current_data=data_subset)
        
        if save_html:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = self.reports_dir / f"quality_report_{timestamp}.html"
            report.save_html(str(report_path))
            print(f"Quality report saved to: {report_path}")
            
        return report.as_dict()

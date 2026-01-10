"""Prediction Schemas - Request/Response models"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import date


class PredictRequest(BaseModel):
    """Request schema for prediction endpoint."""
    
    store_id: str = Field(
        ..., 
        description="Store identifier",
        examples=["CA_1", "TX_2", "WI_3"]
    )
    item_id: str = Field(
        ..., 
        description="Item identifier",
        examples=["HOBBIES_1_001", "FOODS_2_123"]
    )
    date: str = Field(
        ..., 
        description="Prediction date in YYYY-MM-DD format",
        examples=["2024-01-15"]
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "store_id": "CA_1",
                "item_id": "HOBBIES_1_001",
                "date": "2024-01-15"
            }
        }


class ConfidenceInterval(BaseModel):
    """Confidence interval for prediction."""
    lower: float
    upper: float


class PredictResponse(BaseModel):
    """Response schema for prediction endpoint."""
    
    store_id: str
    item_id: str
    date: str
    prediction: float = Field(..., description="Predicted demand value")
    confidence_interval: ConfidenceInterval
    model_version: str
    timestamp: str

"""Predict Controller - Handles prediction endpoints"""

from fastapi import APIRouter, HTTPException
from app.schemas.predict_schema import PredictRequest, PredictResponse
from app.services.forecast_service import ForecastService

router = APIRouter(prefix="/api/v1", tags=["Predictions"])

forecast_service = ForecastService()


@router.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Generate demand forecast prediction.
    
    - **store_id**: Store identifier (e.g., CA_1, TX_2)
    - **item_id**: Item identifier (e.g., HOBBIES_1_001)
    - **date**: Prediction date (YYYY-MM-DD)
    """
    try:
        result = forecast_service.predict(
            store_id=request.store_id,
            item_id=request.item_id,
            date=request.date
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stores")
async def get_stores():
    """Get list of available stores."""
    return {
        "stores": ["CA_1", "CA_2", "CA_3", "CA_4", 
                   "TX_1", "TX_2", "TX_3", 
                   "WI_1", "WI_2", "WI_3"]
    }

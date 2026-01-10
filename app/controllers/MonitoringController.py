"""Monitoring Controller - Endpoints for monitoring"""

from fastapi import APIRouter
from app.services.MonitoringService import MonitoringService

router = APIRouter(prefix="/api/v1/monitoring", tags=["Monitoring"])

monitoring_service = MonitoringService()


@router.get("/drift")
async def check_drift(threshold: float = 0.3):
    """
    Check data drift between reference and current data.
    
    - **threshold**: Maximum acceptable drift share before triggering retraining
    """
    result = monitoring_service.check_drift(threshold=threshold)
    return result


@router.get("/health")
async def monitoring_health():
    """Get monitoring system health status."""
    return {
        "status": "healthy",
        "reports_dir": str(monitoring_service.reports_dir),
        "numerical_features": monitoring_service.numerical_features,
        "categorical_features": monitoring_service.categorical_features,
    }

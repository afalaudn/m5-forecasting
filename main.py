"""M5 Forecasting API - Main Entry Point"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.controllers.PredictController import router as predict_router
from app.controllers.MonitoringController import router as monitoring_router

app = FastAPI(
    title="M5 Demand Forecasting API",
    description="End-to-end demand forecasting system using M5 Walmart dataset",
    version="0.1.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(predict_router)
app.include_router(monitoring_router)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "M5 Demand Forecasting API",
        "version": "0.1.0",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    from app.services.ForecastService import ForecastService
    service = ForecastService()
    
    return {
        "status": "healthy",
        "model_loaded": service.is_model_loaded(),
    }

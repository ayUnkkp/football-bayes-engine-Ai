"""DFIS FastAPI application entry point."""

from fastapi import FastAPI

from app.api.health import router as health_router
from app.core.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Dynamic Football Intelligence System API",
    )
    application.include_router(health_router)
    return application


app = create_app()

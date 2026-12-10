"""DFIS FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.health import router as health_router
from app.api.cron import router as cron_router
from app.api.public import router as public_router
from app.core.config import Settings, get_settings
from app.data.providers.api_football import ApiFootballClient


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create the public DFIS API with one backend-owned provider client."""
    configured = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        provider_client: ApiFootballClient | None = None
        provider_key = configured.api_football_key
        if provider_key is not None and provider_key.get_secret_value().strip():
            provider_client = ApiFootballClient(configured)
            await provider_client.__aenter__()

        # The provider client is owned by this backend process, never by browsers.
        application.state.api_football_client = provider_client
        try:
            yield
        finally:
            if provider_client is not None:
                await provider_client.__aexit__(None, None, None)

    application = FastAPI(
        title=configured.app_name,
        version="0.1.0",
        description="Public Dynamic Football Intelligence System API",
        lifespan=lifespan,
    )

    allowed_origins = [
        origin.strip().rstrip("/")
        for origin in configured.cors_origins.split(",")
        if origin.strip()
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["Content-Type"],
    )

    application.include_router(health_router)
    application.include_router(public_router)
    application.include_router(cron_router)
    return application


app = create_app()

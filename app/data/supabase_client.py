"""Backend-only Supabase client construction."""

from functools import lru_cache

from supabase import Client, create_client

from app.core.config import Settings, get_settings


def create_supabase_client(settings: Settings | None = None) -> Client:
    """Create a Supabase client using server-side credentials.

    The service-role key must only be provided through a backend environment
    secret. Never pass it to browser code, return it from an API, or log it.
    """
    configured = settings or get_settings()
    url = configured.supabase_url
    secret = configured.supabase_service_role_key

    if not url or not secret:
        raise RuntimeError(
            "Supabase is not configured. Set SUPABASE_URL and "
            "SUPABASE_SERVICE_ROLE_KEY in the backend environment."
        )

    return create_client(url, secret.get_secret_value())


@lru_cache(maxsize=1)
def get_supabase_client() -> Client:
    """Return the process-wide backend Supabase client."""
    return create_supabase_client()

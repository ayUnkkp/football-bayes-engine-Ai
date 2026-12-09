"""Typed application settings loaded from environment variables."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "DFIS"
    environment: str = "development"
    log_level: str = "INFO"
    supabase_url: str | None = None
    supabase_service_role_key: SecretStr | None = None

    model_config = SettingsConfigDict(
        env_prefix="DFIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Supabase credentials deliberately use their standard environment names,
    # independent of the DFIS_ prefix used by application settings.
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()

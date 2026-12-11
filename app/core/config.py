"""Typed application settings loaded from environment variables."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "DFIS"
    environment: str = "development"
    log_level: str = "INFO"
    cors_origins: str = Field(
        default="https://ayunkkp.github.io,http://localhost:3000,http://localhost:5173",
        validation_alias="DFIS_CORS_ORIGINS",
    )
    api_football_key: SecretStr | None = Field(
        default=None, validation_alias="API_FOOTBALL_KEY"
    )
    football_data_key: SecretStr | None = Field(
        default=None, validation_alias="FOOTBALL_DATA_KEY"
    )
    cron_trigger_secret: SecretStr | None = Field(
        default=None, validation_alias="DFIS_CRON_TRIGGER_SECRET"
    )
    api_football_sync_enabled: bool = Field(
        default=False, validation_alias="DFIS_ENABLE_API_FOOTBALL_SYNC"
    )
    api_football_base_url: str = Field(
        default="https://v3.football.api-sports.com",
        validation_alias="API_FOOTBALL_BASE_URL",
    )
    api_daily_request_budget: int = Field(
        default=100, gt=0, validation_alias="DFIS_API_DAILY_REQUEST_BUDGET"
    )
    api_minute_request_limit: int | None = Field(
        default=None, gt=0, validation_alias="DFIS_API_MINUTE_REQUEST_LIMIT"
    )
    api_budget_db_path: str = Field(
        default="data/dfis_request_budget.sqlite3",
        validation_alias="DFIS_API_BUDGET_DB_PATH",
    )
    api_football_timeout_seconds: float = Field(default=20.0, gt=0)
    api_football_leagues: str = Field(
        default="39,140,135,78,61,2", validation_alias="DFIS_API_FOOTBALL_LEAGUES"
    )
    api_football_live_poll_minutes: int = Field(
        default=30, ge=15, le=60, validation_alias="DFIS_API_FOOTBALL_LIVE_POLL_MINUTES"
    )
    api_football_enrichment_fixture_limit: int = Field(
        default=8, ge=0, le=50, validation_alias="DFIS_API_FOOTBALL_ENRICHMENT_FIXTURE_LIMIT"
    )
    history_start_date: str = Field(
        default="2023-07-01", validation_alias="DFIS_HISTORY_START_DATE"
    )
    history_months_per_run: int = Field(
        default=2, ge=1, le=6, validation_alias="DFIS_HISTORY_MONTHS_PER_RUN"
    )
    history_details_per_run: int = Field(
        default=40, ge=1, le=100, validation_alias="DFIS_HISTORY_DETAILS_PER_RUN"
    )
    espn_soccer_leagues: str = Field(
        default=(
            "eng.1=Premier League,esp.1=La Liga,ita.1=Serie A,ger.1=Bundesliga,"
            "fra.1=Ligue 1,uefa.champions=UEFA Champions League"
        ),
        validation_alias="DFIS_ESPN_SOCCER_LEAGUES",
    )
    sync_lookahead_days: int = Field(default=150, gt=0, le=366, validation_alias="DFIS_SYNC_LOOKAHEAD_DAYS")
    espn_timeout_seconds: float = Field(default=20.0, gt=0, validation_alias="DFIS_ESPN_TIMEOUT_SECONDS")
    football_data_timeout_seconds: float = Field(
        default=20.0, gt=0, validation_alias="DFIS_FOOTBALL_DATA_TIMEOUT_SECONDS"
    )
    supabase_url: str | None = Field(default=None, validation_alias="SUPABASE_URL")
    supabase_service_role_key: SecretStr | None = Field(
        default=None, validation_alias="SUPABASE_SERVICE_ROLE_KEY"
    )
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.8-flash", validation_alias="DFIS_GEMINI_MODEL")
    gemini_timeout_seconds: float = Field(default=20.0, gt=0, validation_alias="DFIS_GEMINI_TIMEOUT_SECONDS")

    model_config = SettingsConfigDict(
        env_prefix="DFIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()

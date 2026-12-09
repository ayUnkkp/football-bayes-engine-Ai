from pydantic import SecretStr
import pytest

from app.core.config import Settings
from app.data.supabase_client import create_supabase_client


def test_supabase_client_requires_both_credentials():
    settings = Settings(_env_file=None)

    with pytest.raises(RuntimeError, match="SUPABASE_URL"):
        create_supabase_client(settings)


def test_supabase_credentials_are_secret_values():
    settings = Settings(
        _env_file=None,
        supabase_url="https://example.supabase.co",
        supabase_service_role_key=SecretStr("do-not-print"),
    )

    assert settings.supabase_service_role_key.get_secret_value() == "do-not-print"
    assert "do-not-print" not in repr(settings)

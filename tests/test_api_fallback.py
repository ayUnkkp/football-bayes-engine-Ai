from datetime import date

from app.core.config import Settings
from app.jobs.api_fallback import api_fallback_league_id, _season_ranges


def test_api_fallback_is_limited_to_configured_espn_competitions():
    settings = Settings(api_football_leagues="39,140,135,78,61,2")

    assert api_fallback_league_id(settings, "eng.1") == 39
    assert api_fallback_league_id(settings, "uefa.champions") == 2
    assert api_fallback_league_id(settings, "usa.1") is None


def test_api_fallback_respects_configured_api_football_league_allowlist():
    settings = Settings(api_football_leagues="39,140")

    assert api_fallback_league_id(settings, "eng.1") == 39
    assert api_fallback_league_id(settings, "fra.1") is None


def test_api_fallback_splits_date_range_across_seasons():
    assert _season_ranges(date(2026, 6, 30), date(2026, 7, 2)) == [
        (2025, date(2026, 6, 30), date(2026, 6, 30)),
        (2026, date(2026, 7, 1), date(2026, 7, 2)),
    ]

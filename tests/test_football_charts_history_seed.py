"""Tests for the validated one-time historical match seed."""

import csv
import io
from datetime import date, timedelta

import pytest

from app.jobs.import_football_charts_history import (
    COMPETITIONS,
    SEASONS,
    _stable_provider_id,
    _advance_seeded_history_cursors,
    parse_dataset,
)


def complete_dataset_csv(*, duplicate_first=False):
    output = io.StringIO()
    fields = [
        "country", "league_name", "season", "match_date", "kickoff_utc",
        "home_team", "away_team", "home_goals", "away_goals",
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    first_row = None
    index = 0
    for (country, league_name), (_slug, _canonical, expected) in COMPETITIONS.items():
        for season_text in sorted(SEASONS):
            year = int(season_text[:4])
            for match_index in range(expected):
                match_date = date(year, 8, 1) + timedelta(days=match_index)
                row = {
                    "country": country,
                    "league_name": league_name,
                    "season": season_text,
                    "match_date": match_date.isoformat(),
                    "kickoff_utc": f"{match_date.isoformat()}T18:00:00Z",
                    "home_team": f"Home {index}",
                    "away_team": f"Away {index}",
                    "home_goals": index % 5,
                    "away_goals": index % 3,
                }
                if first_row is None:
                    first_row = dict(row)
                writer.writerow(row)
                index += 1
    if duplicate_first:
        writer.writerow(first_row)
    return output.getvalue()


def test_parser_accepts_complete_five_league_history_and_creates_stable_ids():
    grouped = parse_dataset(complete_dataset_csv())

    assert len(grouped) == 15
    assert sum(len(fixtures) for fixtures in grouped.values()) == 5256
    sample = grouped[("eng.1", "2023")][0]
    assert sample.provider_match_id.startswith("fc-")
    assert _stable_provider_id(sample) == sample.provider_match_id
    assert sample.home_score is not None and sample.away_score is not None


def test_parser_rejects_repeated_fixture_identity():
    with pytest.raises(ValueError, match="Duplicate Football Charts fixture identity"):
        parse_dataset(complete_dataset_csv(duplicate_first=True))


def test_parser_fails_closed_when_final_score_is_missing():
    text = (
        "country,league_name,season,match_date,kickoff_utc,home_team,away_team,home_goals,away_goals\n"
        "England,Premier League,2023-2024,2023-08-01,2023-08-01T18:00:00Z,Home,Away,,1\n"
    )

    with pytest.raises(ValueError, match="Invalid Football Charts result row"):
        parse_dataset(text)


def test_seed_advances_only_the_five_domestic_history_cursors():
    class Query:
        def __init__(self, rows):
            self.rows = rows

        def upsert(self, row, on_conflict):
            self.rows.append(row)
            return self

        def execute(self):
            return self

    class Database:
        def __init__(self):
            self.cursor_rows = []

        def table(self, name):
            assert name == "dfis_history_sync_cursors"
            return Query(self.cursor_rows)

    db = Database()
    _advance_seeded_history_cursors(db)

    assert {row["competition_slug"] for row in db.cursor_rows} == {
        "eng.1", "esp.1", "ita.1", "ger.1", "fra.1"
    }
    assert {row["next_month"] for row in db.cursor_rows} == {"2026-07-01"}

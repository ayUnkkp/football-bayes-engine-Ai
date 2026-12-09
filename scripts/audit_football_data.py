"""Audit football-data.org competition access and match completeness.

Set FOOTBALL_DATA_API_KEY in the environment. The key is never printed.
Run: python scripts/audit_football_data.py --seasons 2022,2023,2024,2025,2026
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "https://api.football-data.org/v4"
TARGETS = ("PL", "PD", "BL1", "SA", "FL1", "CL")


class ApiError(RuntimeError):
    pass


def get_json(path: str, params: dict[str, str] | None = None) -> dict:
    token = os.environ.get("FOOTBALL_DATA_API_KEY")
    if not token:
        raise ApiError("Missing FOOTBALL_DATA_API_KEY environment variable.")
    url = f"{BASE_URL}{path}"
    if params:
        url += "?" + urlencode(params)
    request = Request(url, headers={"X-Auth-Token": token, "User-Agent": "DFIS-data-audit/0.1"})
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code == 403:
            raise ApiError("HTTP 403: this competition/season/data point is not included in the key's plan.") from exc
        if exc.code == 429:
            raise ApiError("HTTP 429: rate limit reached. Wait and rerun the audit.") from exc
        if exc.code == 400:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ApiError(f"HTTP 400: invalid request: {detail[:300]}") from exc
        raise ApiError(f"HTTP {exc.code}: API request failed.") from exc
    except URLError as exc:
        raise ApiError(f"Network error: {exc.reason}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit football-data.org coverage.")
    parser.add_argument("--seasons", default="2022,2023,2024,2025,2026",
                        help="Comma-separated season start years.")
    parser.add_argument("--delay", type=float, default=6.2,
                        help="Seconds between requests (free plan is rate-limited).")
    args = parser.parse_args()
    seasons = [value.strip() for value in args.seasons.split(",") if value.strip()]

    try:
        catalogue = get_json("/competitions/")
    except ApiError as exc:
        print(f"API ERROR: {exc}")
        return 1

    available = {item.get("code"): item for item in catalogue.get("competitions", [])}
    print("football-data.org access audit")
    print(f"Competitions visible to this key: {len(available)}")
    print("Code | Competition | Listed | Season | Matches | Finished | Date range | Key fields")
    print("-" * 112)

    for code in TARGETS:
        competition = available.get(code)
        if not competition:
            print(f"{code:4} | {'—':24} | NO | — | — | — | — | Not visible to this key")
            continue
        name = competition.get("name", code)
        for season in seasons:
            time.sleep(max(0.0, args.delay))
            try:
                payload = get_json(f"/competitions/{code}/matches", {"season": season})
            except ApiError as exc:
                print(f"{code:4} | {name[:24]:24} | YES | {season} | ERROR | — | — | {exc}")
                continue
            matches = payload.get("matches", [])
            finished = [m for m in matches if m.get("status") == "FINISHED"]
            dates = [m.get("utcDate", "")[:10] for m in matches if m.get("utcDate")]
            field_counts = Counter()
            for match in matches:
                for field in ("homeTeam", "awayTeam", "competition", "season", "utcDate", "status", "score"):
                    if match.get(field) is not None:
                        field_counts[field] += 1
            date_range = f"{min(dates)}..{max(dates)}" if dates else "none"
            key_fields = sum(field_counts.values())
            print(f"{code:4} | {name[:24]:24} | YES | {season} | {len(matches):7} | "
                  f"{len(finished):8} | {date_range:23} | {key_fields}/{len(matches)*6 if matches else 0}")
    print("\nInterpretation:")
    print("- This audits match/fixture access and core match fields, not xG, shots, lineups or player events.")
    print("- A zero-match season may mean unavailable history, an invalid season year, or no competition data.")
    print("- The free plan's detailed statistics and historical depth must be checked separately.")
    print("- Save the output and compare counts against official season schedules before calling coverage complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

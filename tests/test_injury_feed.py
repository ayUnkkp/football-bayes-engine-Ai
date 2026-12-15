import unittest

from app import _parse_espn_league_injury_payload


class EspnInjuryFeedTests(unittest.TestCase):
    def test_team_grouped_espn_injury_payload_preserves_player_identity(self):
        payload = {
            "injuries": [{
                "id": "100",
                "display_name": "Crystal Palace",
                "injuries": [{
                    "athlete": {
                        "id": "555",
                        "displayName": "Eberechi Eze",
                        "position": {"abbreviation": "AM"},
                    },
                    "status": "Out",
                    "type": {"description": "Hamstring"},
                    "details": "Expected return unknown",
                    "date": "2026-12-14",
                }],
            }]
        }
        records = _parse_espn_league_injury_payload(payload, "eng.1")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["team_name"], "Crystal Palace")
        self.assertEqual(records[0]["athlete_name"], "Eberechi Eze")
        self.assertEqual(records[0]["athlete_id"], "555")
        self.assertEqual(records[0]["position"], "AM")
        self.assertEqual(records[0]["status"], "Out")
        self.assertEqual(records[0]["source"], "espn_league_injuries:eng.1")

    def test_unknown_team_or_unknown_player_is_rejected(self):
        payload = {
            "injuries": [{
                "display_name": "Unknown Team",
                "injuries": [{
                    "status": "Out",
                    "type": {"description": "Knock"},
                }],
            }, {
                "injuries": [{
                    "athlete": {"displayName": "Player Without Team"},
                    "status": "Out",
                }],
            }]
        }
        self.assertEqual(_parse_espn_league_injury_payload(payload, "eng.1"), [])

    def test_status_object_and_display_name_fields_are_supported(self):
        payload = {
            "teams": [{
                "display_name": "Sunderland",
                "injuries": [{
                    "athlete": {
                        "id": "777",
                        "display_name": "Chemsdine Talbi",
                        "position": {"displayName": "Forward"},
                    },
                    "status": {"displayName": "Doubtful"},
                }],
            }]
        }
        records = _parse_espn_league_injury_payload(payload, "eng.1")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["team_name"], "Sunderland")
        self.assertEqual(records[0]["athlete_name"], "Chemsdine Talbi")
        self.assertEqual(records[0]["status"], "Doubtful")
        self.assertEqual(records[0]["position"], "Forward")


if __name__ == "__main__":
    unittest.main()

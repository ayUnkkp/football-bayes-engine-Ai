import unittest

from competition_rounds import CUP_COMPETITION_SLUGS, extract_cup_round_label, resolve_advancing_side


class CompetitionRoundLabelTests(unittest.TestCase):
    def test_round_labels_from_espn_notes(self):
        cases = [
            ("ita.coppa_italia", "Round of 16", "16强"),
            ("eng.league_cup", "Quarter-Finals", "8强"),
            ("eng.fa", "Semi-finals", "半决赛"),
            ("esp.copa_del_rey", "Final", "决赛"),
            ("ger.dfb_pokal", "Round of 32", "32强"),
            ("fra.coupe_de_france", "Round of 64", "64强"),
            ("uefa.champions", "League phase", "联赛阶段"),
            ("uefa.europa", "Knockout phase play-offs", "淘汰赛附加赛"),
            ("uefa.europa.conf", "Group stage", "小组赛"),
            ("ita.coppa_italia", "Ottavi di finale", "16强"),
            ("esp.copa_del_rey", "Octavos de final", "16强"),
        ]
        for slug, note, expected in cases:
            with self.subTest(slug=slug, note=note):
                event = {"competitions": [{"notes": [{"headline": note}]}]}
                self.assertEqual(extract_cup_round_label(event, slug), expected)

    def test_round_label_supports_explicit_nested_fields_and_leg(self):
        event = {
            "competitions": [
                {
                    "round": {"displayName": "Round of 16"},
                    "notes": [{"text": "Second leg"}],
                }
            ]
        }
        self.assertEqual(
            extract_cup_round_label(event, "ita.coppa_italia"),
            "16强 · 次回合",
        )

    def test_round_label_can_be_read_from_summary_header(self):
        summary_header = {
            "competitions": [
                {"notes": [{"headline": "Round of 16"}]}
            ]
        }
        self.assertEqual(
            extract_cup_round_label(summary_header, "ita.coppa_italia"),
            "16强",
        )

    def test_unknown_round_is_not_guessed(self):
        event = {"competitions": [{"notes": [{"headline": "Cup match"}]}]}
        self.assertIsNone(extract_cup_round_label(event, "ita.coppa_italia"))

    def test_unrelated_season_qualification_metadata_is_not_a_round(self):
        event = {
            "season": {"name": "Qualification rounds"},
            "competitions": [{
                "competitors": [],
                "status": {"type": {"name": "STATUS_SCHEDULED"}},
            }],
        }
        self.assertIsNone(extract_cup_round_label(event, "ita.coppa_italia"))

    def test_explicit_competition_round_still_wins_over_unrelated_metadata(self):
        event = {
            "season": {"name": "Qualification rounds"},
            "competitions": [{
                "round": {"displayName": "Round of 16"},
                "notes": [],
            }],
        }
        self.assertEqual(extract_cup_round_label(event, "ita.coppa_italia"), "16强")

    def test_penalty_score_resolves_advancing_side_without_round_label(self):
        self.assertEqual(
            resolve_advancing_side(
                league_slug="fra.coupe_de_france",
                status="FINISHED",
                advancement_round=None,
                home_winner=False,
                away_winner=False,
                home_score=2,
                away_score=23,
                penalties_home_score=5,
                penalties_away_score=3,
            ),
            "HOME",
        )

    def test_away_penalty_winner_is_selected(self):
        self.assertEqual(
            resolve_advancing_side(
                league_slug="ita.coppa_italia",
                status="FINISHED",
                advancement_round="16强",
                home_winner=False,
                away_winner=False,
                home_score=1,
                away_score=1,
                penalties_home_score=2,
                penalties_away_score=4,
            ),
            "AWAY",
        )

    def test_penalty_score_does_not_decide_league_fixture_advancement(self):
        self.assertIsNone(
            resolve_advancing_side(
                league_slug="fra.1",
                status="FINISHED",
                advancement_round=None,
                home_winner=False,
                away_winner=False,
                home_score=2,
                away_score=2,
                penalties_home_score=5,
                penalties_away_score=3,
            )
        )

    def test_league_competitions_do_not_receive_cup_round_labels(self):
        event = {"competitions": [{"notes": [{"headline": "Round of 16"}]}]}
        self.assertIsNone(extract_cup_round_label(event, "ita.1"))

    def test_every_currently_scheduled_cup_competition_is_included(self):
        self.assertEqual(
            CUP_COMPETITION_SLUGS,
            {
                "uefa.champions",
                "uefa.europa",
                "uefa.europa.conf",
                "eng.fa",
                "eng.league_cup",
                "esp.copa_del_rey",
                "ita.coppa_italia",
                "ger.dfb_pokal",
                "fra.coupe_de_france",
            },
        )


if __name__ == "__main__":
    unittest.main()

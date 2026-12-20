import unittest

from recent_form_utils import (
    competition_slug_from_label,
    elo_league_for_schedule_slug,
    recent_competition_weight,
    recent_fixture_key,
    related_recent_schedule_slugs,
    is_recent_domestic_assignment_fresh,
    schedule_event_competition_slug,
    resolve_espn_team_id_from_payload,
    espn_team_lookup_query_variants,
    current_domestic_elo_league_for_team,
    find_matching_team_competitor,
    team_names_equivalent,
)
from datetime import datetime, timezone


class RecentFormUtilityTests(unittest.TestCase):
    def test_spanish_cup_checks_all_domestic_tiers_and_europe(self):
        self.assertEqual(
            related_recent_schedule_slugs("esp.copa_del_rey"),
            [
                "esp.copa_del_rey", "esp.1", "esp.2", "esp.3",
                "uefa.champions", "uefa.europa",
            ],
        )



    def test_european_fixture_checks_relevant_domestic_top_flights(self):
        self.assertEqual(
            related_recent_schedule_slugs("uefa.champions"),
            [
                "uefa.champions", "eng.1", "esp.1", "ita.1", "ger.1",
                "fra.1", "den.1", "uefa.europa",
            ],
        )

    def test_supported_spanish_third_tier_is_requested_for_domestic_cup_form(self):
        self.assertIn("esp.3", related_recent_schedule_slugs("esp.copa_del_rey"))
        self.assertIn("eng.5", related_recent_schedule_slugs("eng.fa"))

    def test_domestic_tier_current_league_mapping(self):
        self.assertEqual(elo_league_for_schedule_slug("esp.3"), "primera federacion")
        self.assertEqual(elo_league_for_schedule_slug("fra.3"), "national")
        self.assertEqual(competition_slug_from_label("Ligue 3"), "fra.3")
        self.assertEqual(competition_slug_from_label("La Liga"), "esp.1")
        self.assertEqual(competition_slug_from_label("Primera Federación"), "esp.3")
        self.assertEqual(competition_slug_from_label("国王杯"), "esp.copa_del_rey")
        target = datetime(2026, 12, 18, tzinfo=timezone.utc)
        self.assertEqual(
            competition_slug_from_label("National 1", target_date=target),
            "fra.national1",
        )
        self.assertEqual(
            competition_slug_from_label("National 2", target_date=target),
            "fra.national2_2026",
        )
        self.assertEqual(
            competition_slug_from_label("National 2", target_date="2025-12-18"),
            "fra.4",
        )
        self.assertEqual(competition_slug_from_label("Régional 1"), "fra.6")
        self.assertEqual(competition_slug_from_label("Régional 2"), "fra.7")
        self.assertEqual(elo_league_for_schedule_slug("fra.national1"), "national 1")
        self.assertEqual(
            elo_league_for_schedule_slug("fra.national2_2026"),
            "national 2 2026-27",
        )
        self.assertEqual(elo_league_for_schedule_slug("fra.6"), "regional 1")
        self.assertEqual(elo_league_for_schedule_slug("fra.7"), "regional 2")

    def test_current_season_roster_resolves_ce_europa_and_malaga(self):
        target = datetime(2026, 12, 15, tzinfo=timezone.utc)
        self.assertEqual(
            current_domestic_elo_league_for_team("CE Europa", target),
            "primera federacion",
        )
        self.assertEqual(
            current_domestic_elo_league_for_team("Málaga CF", target),
            "la liga",
        )

    def test_current_season_roster_resolves_rayo_majadahonda_without_cf_prefix(self):
        target = datetime(2026, 12, 15, tzinfo=timezone.utc)
        for name in ("Rayo Majadahonda", "CF Rayo Majadahonda"):
            with self.subTest(name=name):
                self.assertEqual(
                    current_domestic_elo_league_for_team(name, target),
                    "primera federacion",
                )

    def test_current_season_roster_resolves_real_avila_as_segunda_federacion(self):
        target = datetime(2026, 12, 15, tzinfo=timezone.utc)
        for name in ("Real Ávila", "Real Avila CF", "Real Ávila CF"):
            with self.subTest(name=name):
                self.assertEqual(
                    current_domestic_elo_league_for_team(name, target),
                    "segunda federacion",
                )

    def test_current_season_roster_resolves_versailles_as_french_third_tier(self):
        target = datetime(2026, 12, 15, tzinfo=timezone.utc)
        for name in ("Versailles 78", "FC Versailles", "FC Versailles 78"):
            with self.subTest(name=name):
                self.assertEqual(
                    current_domestic_elo_league_for_team(name, target),
                    "national",
                )

    def test_national2_schedule_label_is_resolved_by_fixture_season(self):
        current_event = {
            "date": "2026-12-18T18:00:00Z",
            "season": {"name": "National 2"},
        }
        historic_event = {
            "date": "2025-12-18T18:00:00Z",
            "season": {"name": "National 2"},
        }
        self.assertEqual(
            schedule_event_competition_slug(current_event),
            ("fra.national2_2026", "National 2"),
        )
        self.assertEqual(
            schedule_event_competition_slug(historic_event),
            ("fra.4", "National 2"),
        )

    def test_current_season_roster_resolves_2026_27_french_cup_clubs(self):
        target = datetime(2026, 12, 18, tzinfo=timezone.utc)
        cases = (
            ("AS Cannes", "national"),
            ("FC Rouen 1899", "national"),
            ("Nîmes Olympique", "national 1"),
            ("Nimes", "national 1"),
            ("Aviron Bayonnais", "national 1"),
            ("Bayonne", "national 1"),
            ("CA Pontarlier", "national 2 2026-27"),
            ("Stade Bordelais", "regional 1"),
            ("Oberlauterbach", "regional 2"),
            ("US Oberlauterbach-Eberbach", "regional 2"),
        )
        for name, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(
                    current_domestic_elo_league_for_team(name, target),
                    expected,
                )

    def test_current_season_roster_resolves_all_copa_fourth_tier_clubs(self):
        target = datetime(2026, 12, 15, tzinfo=timezone.utc)
        cases = (
            ("Arosa", "segunda federacion"),
            ("Arosa SC", "segunda federacion"),
            ("Arosa Sociedad Cultural", "segunda federacion"),
            ("Reus FC Reddis", "segunda federacion"),
            ("Reus Reddis", "segunda federacion"),
            ("Real Ávila", "segunda federacion"),
        )
        for name, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(
                    current_domestic_elo_league_for_team(name, target),
                    expected,
                )

    def test_french_cup_roster_resolves_current_2026_27_tiers_for_all_sides(self):
        target = datetime(2026, 12, 20, tzinfo=timezone.utc)
        cases = (
            ("Valenciennes", "national"),
            ("Valenciennes FC", "national"),
            ("FC Fleury 91", "national"),
            ("US Concarneau", "national"),
            ("Concarneau", "national"),
            ("Riviera", "national 2 2026-27"),
            ("Riviera FC", "national 2 2026-27"),
            ("Anglet Genets", "national 2 2026-27"),
            ("Racing Besancon", "national 2 2026-27"),
            ("Racing Besançon", "national 2 2026-27"),
            ("Bressuire", "regional 1"),
            ("FC Bressuire", "regional 1"),
            ("Pays de Saint-Omer", "regional 1"),
            ("US du Pays de Saint-Omer", "regional 1"),
        )
        for name, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(
                    current_domestic_elo_league_for_team(name, target),
                    expected,
                )

    def test_french_cup_queries_documented_ligue3_schedule_for_recent_form(self):
        self.assertEqual(
            related_recent_schedule_slugs("fra.coupe_de_france"),
            [
                "fra.coupe_de_france", "fra.1", "fra.2", "fra.3",
                "uefa.champions", "uefa.europa",
            ],
        )

    def test_current_season_roster_is_not_used_for_historical_or_future_seasons(self):
        self.assertIsNone(current_domestic_elo_league_for_team(
            "CE Europa", datetime(2025, 12, 15, tzinfo=timezone.utc)
        ))
        self.assertIsNone(current_domestic_elo_league_for_team(
            "CE Europa", datetime(2027, 7, 1, tzinfo=timezone.utc)
        ))
        self.assertIsNone(current_domestic_elo_league_for_team(
            "Unknown Club", datetime(2026, 12, 15, tzinfo=timezone.utc)
        ))

    def test_domestic_cross_tier_form_is_not_treated_like_foreign_competition(self):
        self.assertEqual(recent_competition_weight("esp.copa_del_rey", "esp.1"), 1.0)
        self.assertEqual(recent_competition_weight("esp.copa_del_rey", "esp.3"), 1.0)
        self.assertEqual(recent_competition_weight("esp.copa_del_rey", "uefa.champions"), 0.88)
        self.assertEqual(recent_competition_weight("esp.copa_del_rey", "esp.copa_del_rey"), 1.18)


    def test_all_team_feed_classifies_lower_divisions_across_europe(self):
        target = datetime(2026, 12, 15, tzinfo=timezone.utc)
        cases = (
            ("Segunda Federación Group 3", "esp.4", "segunda federacion"),
            ("Tercera Federación", "esp.5", "tercera federacion"),
            ("National League North", "eng.6.north", "national league north"),
            ("Serie D - Girone A", "ita.4", "serie d"),
            ("Eccellenza Lazio", "ita.5", "eccellenza"),
            ("Regionalliga West", "ger.4", "regionalliga"),
            ("Oberliga Bayern", "ger.5", "oberliga"),
            ("Ligue 3", "fra.3", "national"),
            ("Championnat National", "fra.3", "national"),
            ("Championnat National 2", "fra.4", "national 2"),
            ("National 3", "fra.5", "national 3"),
            ("Eerste Divisie", "ned.2", "eerste divisie"),
            ("Tweede Divisie", "ned.3", "tweede divisie"),
            ("Liga Portugal 2", "por.2", "liga portugal 2"),
            ("Liga 3", "por.3", "liga 3"),
            ("Scottish League Two", "sco.4", "scottish league two"),
            ("Challenger Pro League", "bel.2", "challenger pro league"),
            ("TFF 3. Lig", "tur.4", "tff 3 lig"),
        )
        for label, expected_slug, expected_league in cases:
            with self.subTest(label=label):
                slug, resolved_label = schedule_event_competition_slug(
                    {"season": {"name": label}}, fallback_slug="all"
                )
                self.assertEqual(slug, expected_slug)
                self.assertEqual(elo_league_for_schedule_slug(slug), expected_league)
                self.assertEqual(resolved_label, label)

    def test_old_domestic_fixture_does_not_claim_current_division(self):
        target = datetime(2026, 12, 15, tzinfo=timezone.utc)
        self.assertTrue(is_recent_domestic_assignment_fresh(
            datetime(2026, 12, 12, tzinfo=timezone.utc), target
        ))
        self.assertFalse(is_recent_domestic_assignment_fresh(
            datetime(2026, 5, 1, tzinfo=timezone.utc), target
        ))

    def test_fixture_identity_normalizes_accents_and_case(self):
        kickoff = datetime(2026, 12, 12, 17, 30, tzinfo=timezone.utc)
        first = recent_fixture_key(kickoff, "Málaga", 6, 0)
        second = recent_fixture_key(kickoff, "malaga", 6, 0)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()


class AllCompetitionsScheduleTests(unittest.TestCase):
    def test_schedule_event_accepts_a_string_season_label(self):
        slug, label = schedule_event_competition_slug({
            "season": "2026-27 Primera RFEF - Group 2"
        }, fallback_slug="all")
        self.assertEqual(slug, "esp.3")
        self.assertEqual(label, "2026-27 Primera RFEF - Group 2")

    def test_schedule_event_uses_its_actual_league_not_the_all_namespace(self):
        slug, label = schedule_event_competition_slug({
            "season": {"name": "Primera Federación", "year": 2026}
        }, fallback_slug="all")
        self.assertEqual(slug, "esp.3")
        self.assertEqual(label, "Primera Federación")

    def test_spanish_provider_competition_name_variants_are_classified(self):
        cases = {
            "Primera División RFEF - Group 2": "esp.3",
            "Primera RFEF - Group 2": "esp.3",
            "Primera Federación - Grupo 2": "esp.3",
            "LaLiga": "esp.1",
            "LaLiga EA Sports": "esp.1",
            "LaLiga Hypermotion": "esp.2",
        }
        for label, expected_slug in cases.items():
            with self.subTest(label=label):
                slug, resolved_label = schedule_event_competition_slug({
                    "season": {"name": label}
                }, fallback_slug="all")
                self.assertEqual(slug, expected_slug)
                self.assertEqual(resolved_label, label)

    def test_schedule_event_cup_is_not_mistaken_for_domestic_league(self):
        slug, label = schedule_event_competition_slug({
            "season": {"name": "Copa del Rey"}
        }, fallback_slug="all")
        self.assertEqual(slug, "esp.copa_del_rey")
        self.assertEqual(elo_league_for_schedule_slug(slug), None)

    def test_actual_competition_overrides_the_requested_schedule_namespace(self):
        cases = (
            ({"season": {"name": "Premier League"}}, "eng.4", "eng.1"),
            ({"season": {"name": "EFL Cup"}}, "eng.4", "eng.efl_cup"),
            ({"season": {"name": "Carabao Cup"}}, "eng.3", "eng.efl_cup"),
            ({"season": {"name": "Serie A"}}, "ita.2", "ita.1"),
            ({"season": {"name": "Bundesliga"}}, "ger.2", "ger.1"),
            ({"season": {"name": "Ligue 1"}}, "fra.2", "fra.1"),
        )
        for event, requested_slug, expected_slug in cases:
            with self.subTest(event=event, requested_slug=requested_slug):
                actual_slug, _ = schedule_event_competition_slug(
                    event, fallback_slug=""
                )
                self.assertEqual(actual_slug, expected_slug)

    def test_efl_cup_is_not_a_domestic_league_tier(self):
        for label in ("EFL Cup", "Carabao Cup", "English Football League Cup"):
            with self.subTest(label=label):
                slug = competition_slug_from_label(label)
                self.assertEqual(slug, "eng.efl_cup")
                self.assertIsNone(elo_league_for_schedule_slug(slug))

    def test_unknown_all_schedule_event_remains_unclassified(self):
        slug, label = schedule_event_competition_slug({
            "season": {"name": "Unknown Tournament"}
        }, fallback_slug="all")
        self.assertEqual(slug, "all")
        self.assertEqual(label, "")


class EspnTeamResolutionTests(unittest.TestCase):
    def test_resolves_team_across_nested_groups_and_multiple_leagues(self):
        payload = {
            "sports": [{
                "leagues": [
                    {"teams": {"items": [{"team": {
                        "id": "top-1", "displayName": "Real Madrid",
                        "shortDisplayName": "Real Madrid", "abbreviation": "RMA",
                    }}]}},
                    {"groups": [{"teams": [{"team": {
                        "id": "third-1", "displayName": "CE Europa",
                        "shortDisplayName": "Europa", "abbreviation": "CEU",
                    }}]}]},
                ],
            }],
        }
        self.assertEqual(
            resolve_espn_team_id_from_payload(payload, "CE Europa"),
            "third-1",
        )

    def test_team_resolution_normalizes_accents_and_provider_variants(self):
        payload = {"teams": [{"team": {
            "id": "malaga-1", "displayName": "Málaga CF",
            "shortDisplayName": "Málaga",
        }}]}
        self.assertEqual(
            resolve_espn_team_id_from_payload(payload, "Malaga"),
            "malaga-1",
        )

    def test_real_avila_never_matches_real_madrid_location_fragment(self):
        payload = {"teams": [{"team": {
            "id": "real-madrid",
            "displayName": "Real Madrid",
            "shortDisplayName": "Madrid",
            "location": "Real",
            "nickname": "Los Blancos",
            "abbreviation": "RMA",
        }}]}
        self.assertEqual(
            resolve_espn_team_id_from_payload(payload, "Real Ávila"),
            "",
        )

    def test_provider_club_suffix_is_allowed_without_substring_guessing(self):
        payload = {"teams": [{"team": {
            "id": "real-avila",
            "displayName": "Real Ávila CF",
            "shortDisplayName": "Ávila CF",
        }}]}
        self.assertEqual(
            resolve_espn_team_id_from_payload(payload, "Real Avila"),
            "real-avila",
        )

    def test_ambiguous_suffix_matches_are_rejected(self):
        payload = {"teams": [
            {"team": {"id": "avila-cf", "displayName": "Real Ávila CF"}},
            {"team": {"id": "avila-club", "displayName": "Real Ávila Club"}},
        ]}
        self.assertEqual(
            resolve_espn_team_id_from_payload(payload, "Real Ávila"),
            "",
        )

    def test_team_identity_accepts_only_full_name_or_standard_suffix_variant(self):
        self.assertTrue(team_names_equivalent("Real Ávila", "Real Avila CF"))
        self.assertTrue(team_names_equivalent("Arosa", "Arosa SC"))
        self.assertTrue(team_names_equivalent("Arosa SC", "Arosa"))
        self.assertFalse(team_names_equivalent("Real Ávila", "Real Madrid"))
        self.assertFalse(team_names_equivalent("Real Ávila", "Ávila"))

    def test_schedule_event_rejects_reused_numeric_id_when_competitor_name_differs(self):
        # ESPN IDs can be reused between league namespaces. A numeric ID match
        # must not make PSG or Real Madrid look like Real Ávila in an /all feed.
        competitors = [
            {"team": {"id": "42", "displayName": "Paris Saint-Germain"}},
            {"team": {"id": "42", "displayName": "Real Madrid"}},
        ]
        self.assertIsNone(
            find_matching_team_competitor(competitors, "Real Ávila")
        )

    def test_schedule_event_matches_real_avila_by_competitor_identity(self):
        competitors = [
            {"team": {"id": "42", "displayName": "Real Ávila CF"}},
            {"team": {"id": "77", "displayName": "Getafe CF"}},
        ]
        self.assertIs(
            find_matching_team_competitor(competitors, "Real Ávila"),
            competitors[0],
        )

    def test_schedule_event_rejects_ambiguous_same_name_competitors(self):
        competitors = [
            {"team": {"id": "42", "displayName": "Real Ávila CF"}},
            {"team": {"id": "99", "displayName": "Real Avila"}},
        ]
        self.assertIsNone(
            find_matching_team_competitor(competitors, "Real Ávila")
        )


class GroupedCompetitionLookupTests(unittest.TestCase):
    def test_spanish_primera_federacion_probes_both_groups(self):
        self.assertEqual(
            espn_team_lookup_query_variants("esp.3"),
            ["limit=500", "limit=500&group=1", "limit=500&group=2"],
        )

    def test_single_group_competitions_keep_one_lookup(self):
        self.assertEqual(
            espn_team_lookup_query_variants("esp.1"),
            ["limit=500"],
        )

    def test_nested_competition_label_is_read_from_event_competitions(self):
        slug, label = schedule_event_competition_slug({
            "competitions": [{
                "competition": {
                    "name": "Primera Federación - Grupo 2",
                    "displayName": "Primera Federación",
                }
            }]
        }, fallback_slug="all")
        self.assertEqual(slug, "esp.3")
        self.assertEqual(label, "Primera Federación - Grupo 2")

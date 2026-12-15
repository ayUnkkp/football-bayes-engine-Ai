import pytest

from competition_rounds import CUP_COMPETITION_SLUGS, extract_cup_round_label


@pytest.mark.parametrize(
    ("slug", "note", "expected"),
    [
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
    ],
)
def test_round_labels_from_espn_notes(slug, note, expected):
    event = {"competitions": [{"notes": [{"headline": note}]}]}
    assert extract_cup_round_label(event, slug) == expected


def test_round_label_supports_explicit_nested_fields_and_leg():
    event = {
        "competitions": [
            {
                "round": {"displayName": "Round of 16"},
                "notes": [{"text": "Second leg"}],
            }
        ]
    }
    assert extract_cup_round_label(event, "ita.coppa_italia") == "16强 · 次回合"


def test_unknown_round_is_not_guessed():
    event = {"competitions": [{"notes": [{"headline": "Cup match"}]}]}
    assert extract_cup_round_label(event, "ita.coppa_italia") is None


def test_league_competitions_do_not_receive_cup_round_labels():
    event = {"competitions": [{"notes": [{"headline": "Round of 16"}]}]}
    assert extract_cup_round_label(event, "ita.1") is None


def test_every_currently_scheduled_cup_competition_is_included():
    assert CUP_COMPETITION_SLUGS == {
        "uefa.champions",
        "uefa.europa",
        "uefa.europa.conf",
        "eng.fa",
        "eng.league_cup",
        "esp.copa_del_rey",
        "ita.coppa_italia",
        "ger.dfb_pokal",
        "fra.coupe_de_france",
    }

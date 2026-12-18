"""Extract explicit tournament-round labels from ESPN soccer event payloads.

This module is display metadata only. It never infers a round from kickoff date,
team count, standings, or competition format. Unknown provider values stay None.
"""
from __future__ import annotations

import re
from typing import Any, Iterator


CUP_COMPETITION_SLUGS = frozenset({
    # UEFA club competitions (including their league/knockout phases)
    "uefa.champions",
    "uefa.europa",
    "uefa.europa.conf",
    # Domestic cups currently polled by DFIS
    "eng.fa",
    "eng.league_cup",
    "esp.copa_del_rey",
    "ita.coppa_italia",
    "ger.dfb_pokal",
    "fra.coupe_de_france",
})

def resolve_advancing_side(
    *,
    league_slug: str,
    status: str,
    advancement_round: str | None,
    home_winner: bool,
    away_winner: bool,
    home_score: int,
    away_score: int,
    penalties_home_score: int | None = None,
    penalties_away_score: int | None = None,
) -> str | None:
    """Resolve the team advancing from a completed cup tie.

    A confirmed penalty shootout is decisive even when ESPN omits the round
    label or exposes a contaminated aggregate scoreboard. Penalty kicks are
    not added to the match goal score; they determine only the advancing side.
    For non-penalty ties, preserve the existing explicit single-leg-round rule.
    """
    slug = str(league_slug or "").strip().lower()
    if str(status or "").strip().upper() != "FINISHED" or slug not in CUP_COMPETITION_SLUGS:
        return None

    try:
        pen_home = int(penalties_home_score) if penalties_home_score is not None else None
        pen_away = int(penalties_away_score) if penalties_away_score is not None else None
    except (TypeError, ValueError):
        pen_home = pen_away = None
    if pen_home is not None and pen_away is not None and pen_home != pen_away:
        return "HOME" if pen_home > pen_away else "AWAY"

    round_label = str(advancement_round or "").strip()
    is_single_leg_knockout = bool(
        round_label
        and not any(token in round_label for token in ("小组赛", "联赛阶段", "首回合", "次回合"))
    )
    if not is_single_leg_knockout:
        return None
    if bool(home_winner) != bool(away_winner):
        return "HOME" if home_winner else "AWAY"
    try:
        home_value, away_value = int(home_score), int(away_score)
    except (TypeError, ValueError):
        return None
    if home_value == away_value:
        return None
    return "HOME" if home_value > away_value else "AWAY"


_TEXT_KEYS = {
    "round", "roundname", "round_name", "rounddisplayname", "round_display_name",
    "stage", "stagename", "stage_name", "stagedisplayname", "stage_display_name",
    "phase", "phasename", "phase_name", "headline", "text", "shorttext",
    "short_text", "description", "displayname", "display_name", "name", "abbreviation",
    "title", "label", "value", "shortname",
}
_CONTAINER_KEYS = {
    "competitions", "notes", "season", "week", "round", "stage", "phase",
    "type", "series", "tournament", "bracket",
}

_PATTERNS = (
    (re.compile(r"\b(?:round\s+of\s+64|last\s+64|64(?:st|nd|rd|th)?\s+finals?)\b|\btrentaduesimi\s+di\s+finale\b|\b32es?\s+de\s+finale\b", re.I), "64强"),
    (re.compile(r"\b(?:round\s+of\s+32|last\s+32|32(?:st|nd|rd|th)?\s+finals?)\b|\bsedicesimi\s+di\s+finale\b|\bdieciseisavos\s+de\s+final\b|\bsechzehntelfinale\b", re.I), "32强"),
    (re.compile(r"\b(?:round\s+of\s+16|last\s+16|16(?:st|nd|rd|th)?\s+finals?)\b|\bottavi\s+di\s+finale\b|\boctavos\s+de\s+final\b|\bhuiti[eè]mes?\s+de\s+finale\b|\bachtelfinale\b", re.I), "16强"),
    (re.compile(r"\b(?:quarter[-\s]?finals?|last\s+8|round\s+of\s+8)\b|\bquarti\s+di\s+finale\b|\bcuartos\s+de\s+final\b|\bquarts?\s+de\s+finale\b|\bviertelfinale\b", re.I), "8强"),
    (re.compile(r"\b(?:semi[-\s]?finals?|last\s+4|round\s+of\s+4)\b|\bsemifinali\b|\bsemifinales\b|\bdemi[-\s]?finales?\b|\bhalbfinale\b", re.I), "半决赛"),
    (re.compile(r"\b(?:knockout\s+phase\s+play[-\s]?offs?|play[-\s]?off\s+round)\b", re.I), "淘汰赛附加赛"),
    (re.compile(r"\b(?:group\s+stage|grupp(?:o|i)\s+di\s+qualificazione|fase\s+de\s+grupos|gruppenphase)\b", re.I), "小组赛"),
    (re.compile(r"\b(?:league\s+phase|fase\s+campionato|fase\s+liga)\b", re.I), "联赛阶段"),
    (re.compile(r"\b(?:qualifying\s+rounds?|qualification\s+rounds?|preliminary\s+rounds?)\b|\bturno\s+preliminare\b|\bfase\s+preliminar\b", re.I), "资格赛"),
    (re.compile(r"\b(?:first\s+round|round\s+1|1st\s+round)\b", re.I), "第一轮"),
    (re.compile(r"\b(?:second\s+round|round\s+2|2nd\s+round)\b", re.I), "第二轮"),
    (re.compile(r"\b(?:third\s+round|round\s+3|3rd\s+round)\b", re.I), "第三轮"),
    (re.compile(r"\b(?:fourth\s+round|round\s+4|4th\s+round)\b", re.I), "第四轮"),
)

_LEG_PATTERN = re.compile(r"\b(first|1st|second|2nd)\s+leg\b", re.I)


def _candidate_texts(event: dict[str, Any], competition: dict[str, Any]) -> Iterator[str]:
    """Yield text only from explicit tournament-round metadata containers.

    Do not scan the whole ESPN event: unrelated season/league/qualification
    metadata can otherwise be mistaken for the fixture's actual round.
    """
    roots: list[Any] = []
    if isinstance(competition, dict):
        roots.append(competition)
    if isinstance(event, dict):
        # Some ESPN payloads expose round notes alongside the competition.
        for key in ("round", "stage", "phase", "notes"):
            value = event.get(key)
            if isinstance(value, (dict, list)):
                roots.append(value)

    stack: list[tuple[Any, int]] = [(node, 0) for node in roots]
    visited: set[int] = set()
    allowed_containers = {
        "notes", "round", "stage", "phase", "week",
        "series", "tournament", "bracket", "competitions",
    }
    while stack:
        node, depth = stack.pop()
        if depth > 4 or not isinstance(node, (dict, list)):
            continue
        node_id = id(node)
        if node_id in visited:
            continue
        visited.add(node_id)

        if isinstance(node, list):
            stack.extend((item, depth + 1) for item in node[:20])
            continue

        for key, value in node.items():
            normalized_key = str(key).replace("-", "_").lower()
            compact_key = normalized_key.replace("_", "")
            if compact_key in _TEXT_KEYS or normalized_key in _TEXT_KEYS:
                if isinstance(value, str) and value.strip():
                    yield value.strip()
                elif isinstance(value, dict):
                    for child_key in ("name", "text", "headline", "displayName", "shortName"):
                        child = value.get(child_key)
                        if isinstance(child, str) and child.strip():
                            yield child.strip()
            if normalized_key in allowed_containers and isinstance(value, (dict, list)):
                stack.append((value, depth + 1))

def _normalize_round_text(value: str) -> str | None:
    text = re.sub(r"[\u2010-\u2015_]+", " ", value or "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None

    for pattern, label in _PATTERNS:
        if pattern.search(text):
            leg = _LEG_PATTERN.search(text)
            if leg:
                leg_label = "首回合" if leg.group(1).lower() in {"first", "1st"} else "次回合"
                return f"{label} · {leg_label}"
            return label

    # Accept a standalone final label, but avoid unrelated "final score/result" text.
    lowered = text.lower()
    if lowered in {"final", "the final", "cup final", "finale", "final match"}:
        leg = _LEG_PATTERN.search(text)
        if leg:
            return "决赛 · " + ("首回合" if leg.group(1).lower() in {"first", "1st"} else "次回合")
        return "决赛"
    return None


def extract_cup_round_label(event: Any, league_slug: str | None) -> str | None:
    """Return a normalized round label only for tracked cup-style competitions."""
    if str(league_slug or "").strip().lower() not in CUP_COMPETITION_SLUGS:
        return None
    if not isinstance(event, dict):
        return None

    competitions = event.get("competitions") or []
    competition = competitions[0] if isinstance(competitions, list) and competitions and isinstance(competitions[0], dict) else {}
    candidates = list(_candidate_texts(event, competition))
    for candidate in candidates:
        label = _normalize_round_text(candidate)
        if not label:
            continue
        if " · " in label:
            return label
        leg = next((_LEG_PATTERN.search(text) for text in candidates if _LEG_PATTERN.search(text)), None)
        if leg:
            leg_label = "首回合" if leg.group(1).lower() in {"first", "1st"} else "次回合"
            return f"{label} · {leg_label}"
        return label
    return None

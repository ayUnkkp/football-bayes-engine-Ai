"""Selection helpers for retryable post-match learning."""
from typing import Any, Dict, Iterable, List


def finished_matches_pending_learning(
    matches: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return every finished, not-yet-learned row in deterministic date/id order.

    Scoreboard processing is not proof that learning succeeded. Only the
    database is_learned flag may remove a match from the retry queue.
    """
    pending = []
    for row in matches or []:
        match_id = str(row.get("match_id") or "")
        if not match_id:
            continue
        if str(row.get("status") or "").upper() != "FINISHED":
            continue
        if bool(row.get("is_learned")):
            continue
        pending.append(row)
    return sorted(
        pending,
        key=lambda row: (str(row.get("match_date") or ""), str(row.get("match_id") or "")),
    )

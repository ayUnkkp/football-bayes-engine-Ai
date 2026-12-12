"""Selection helpers for retryable post-match learning."""
from typing import Any, Dict, Iterable, List, Optional, Set


def finished_matches_pending_learning(
    matches: Iterable[Dict[str, Any]],
    processed_match_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Return finished, not-yet-learned matches in deterministic date/id order."""
    processed = {str(value) for value in (processed_match_ids or set())}
    pending = []
    for row in matches or []:
        match_id = str(row.get("match_id") or "")
        if not match_id or match_id in processed:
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

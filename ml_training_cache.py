"""Short-lived cache for deterministic DFIS archive model training.

The cache never changes the training rows, feature schema, fit procedure, sample
thresholds, or validation split. It only avoids repeating an identical fit on
every live polling request. A bounded TTL ensures corrections to an existing
archive row are eventually picked up even when its count and newest row do not
change.
"""
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from ml_engine import train_probability_calibrator, train_residual_model

_CACHE_TTL = timedelta(minutes=3)
_CACHE: Optional[Dict[str, Any]] = None


def train_models_cached(
    rows: List[Dict[str, Any]],
    training_started_at: str,
    now: Optional[datetime] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
    """Return residual/calibration models, reusing an unchanged recent fit.

    Rows must already be filtered to the configured ML training window and
    retain the same descending match-date order used by the database query.
    """
    global _CACHE
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)

    first = rows[0] if rows else {}
    last = rows[-1] if rows else {}
    fingerprint = (
        str(training_started_at or ""),
        len(rows),
        str(first.get("match_id") or ""),
        str(first.get("match_date") or ""),
        str(last.get("match_id") or ""),
        str(last.get("match_date") or ""),
    )

    if _CACHE is not None:
        age = current - _CACHE["trained_at"]
        if _CACHE["fingerprint"] == fingerprint and timedelta(0) <= age < _CACHE_TTL:
            return _CACHE["residual"], _CACHE["calibrator"], True

    residual = train_residual_model(rows)
    calibrator = train_probability_calibrator(rows)
    _CACHE = {
        "fingerprint": fingerprint,
        "trained_at": current,
        "residual": residual,
        "calibrator": calibrator,
    }
    return residual, calibrator, False


def clear_training_cache() -> None:
    """Clear the process-local cache; intended for tests and controlled reloads."""
    global _CACHE
    _CACHE = None

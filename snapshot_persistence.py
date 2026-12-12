"""Helpers for validating durable Supabase writes."""


def ensure_successful_writes(named_responses, match_id):
    """Raise when any required database write was rejected."""
    for write_name, response in named_responses:
        if response.is_error:
            raise RuntimeError(
                f"{write_name} failed for {match_id}: "
                f"HTTP {response.status_code} {response.text[:500]}"
            )

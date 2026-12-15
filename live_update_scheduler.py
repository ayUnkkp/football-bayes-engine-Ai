"""Deterministic selection of automatic live-match update triggers."""

from typing import Optional, Tuple
import re



def is_halftime_status(status_obj):
    """Recognize ESPN halftime across type.name/description/detail variants."""
    if not isinstance(status_obj, dict):
        return False
    if int(status_obj.get("period") or 1) >= 2:
        return False
    status_type = status_obj.get("type") or {}
    fields = []
    if isinstance(status_type, dict):
        fields.extend(
            status_type.get(key)
            for key in ("name", "description", "detail", "shortDetail", "state")
        )
    fields.extend(
        status_obj.get(key)
        for key in ("name", "description", "detail", "shortDetail", "displayClock")
    )
    text = " ".join(str(value or "") for value in fields).upper()
    text = re.sub(r"[_-]+", " ", text)
    return bool(re.search(r"\bHALF\s*TIME\b|\bHALFTIME\b|中场休息", text))



def event_identity_key(event):
    """Stable semantic identity for a match event, independent of provider IDs."""
    if not isinstance(event, dict):
        return ""
    # Provider wording/player labels can vary between polling cycles. The
    # event class, match minute and side form the stable identity; this also
    # lets a stat-derived yellow-card fallback match its later concrete row.
    return "|".join((
        str(event.get("type") or "").strip().lower(),
        re.sub(r"\\s+", "", str(event.get("clock") or "")).lower(),
        str(event.get("side_key") or "").strip().upper(),
    ))

def reported_event_identity_keys(snaps):
    """Return semantic identities already covered by a persisted report."""
    reported = set()
    stage_matchers = (
        ("点球判罚战况更新", lambda event: event.get("type") == "penalty_awarded"),
        ("进球战况更新", lambda event: event.get("type") == "goal"),
        ("红牌减员战况更新", lambda event: event.get("type") == "red_card"),
        ("伤退换人战况更新", lambda event: event.get("type") == "sub" and bool(event.get("is_injury"))),
        ("换人调整战况更新", lambda event: event.get("type") == "sub" and not bool(event.get("is_injury"))),
        ("黄牌警告战况更新", lambda event: event.get("type") == "yellow_card"),
    )
    for snap in snaps or []:
        if not isinstance(snap, dict):
            continue
        meta = ((snap.get("top_scores") or {}).get("_dfis_meta") or {})
        stage = str(snap.get("stage_label") or "")
        is_manual = bool(meta.get("is_manual_force"))
        is_generic = "关键事件战况更新" in stage
        for event in meta.get("new_events") or []:
            if not isinstance(event, dict):
                continue
            if is_manual or is_generic or any(
                label in stage and matcher(event) for label, matcher in stage_matchers
            ):
                key = event_identity_key(event)
                if key:
                    reported.add(key)
    return reported


def select_unseen_event_batch(events):
    """Select one reportable event class, leaving other classes for later ticks."""
    rows = [event for event in (events or []) if isinstance(event, dict)]
    if not rows:
        return []

    types_present = {str(event.get("type") or "") for event in rows}
    if "penalty_awarded" in types_present:
        selected = [
            event for event in rows
            if event.get("type") == "penalty_awarded"
            or (event.get("type") == "goal" and event.get("is_penalty"))
        ]
    elif "goal" in types_present:
        selected = [event for event in rows if event.get("type") == "goal"]
    elif "red_card" in types_present:
        selected = [event for event in rows if event.get("type") == "red_card"]
    elif any(event.get("is_injury") for event in rows):
        selected = [
            event for event in rows
            if event.get("type") == "sub" and event.get("is_injury")
        ]
    elif "sub" in types_present:
        selected = [event for event in rows if event.get("type") == "sub"]
    elif "yellow_card" in types_present:
        selected = [event for event in rows if event.get("type") == "yellow_card"]
    else:
        first_type = str(rows[0].get("type") or "")
        selected = [event for event in rows if str(event.get("type") or "") == first_type]
    return selected


def events_from_snapshots(snaps):
    """Return one deduplicated copy of every concrete event stored in snapshots."""
    ledger = {}
    for snap in snaps or []:
        if not isinstance(snap, dict):
            continue
        meta = ((snap.get("top_scores") or {}).get("_dfis_meta") or {})
        events = meta.get("new_events") or []
        if not isinstance(events, list):
            continue
        for event in events:
            if not isinstance(event, dict):
                continue
            uid = str(event.get("uid") or "")
            if uid:
                ledger[uid] = event
    return list(ledger.values())


def unreported_events_from_snapshots(snaps):
    """Recover secondary key events swallowed by older mixed-event snapshots.

    Older releases marked every event in a polling batch as seen while writing
    only one narrative snapshot (for example, goal + yellow card -> goal report).
    Treat an event as reported only when a matching event-specific stage exists,
    or when a manual/generic key-event report explicitly covered the batch.
    """
    ledger = {}
    reported_keys = set()
    stage_matchers = (
        ("点球判罚战况更新", lambda event: event.get("type") == "penalty_awarded"),
        ("进球战况更新", lambda event: event.get("type") == "goal"),
        ("红牌减员战况更新", lambda event: event.get("type") == "red_card"),
        ("伤退换人战况更新", lambda event: event.get("type") == "sub" and bool(event.get("is_injury"))),
        ("换人调整战况更新", lambda event: event.get("type") == "sub" and not bool(event.get("is_injury"))),
        ("黄牌警告战况更新", lambda event: event.get("type") == "yellow_card"),
    )

    for snap in snaps or []:
        if not isinstance(snap, dict):
            continue
        meta = ((snap.get("top_scores") or {}).get("_dfis_meta") or {})
        events = meta.get("new_events") or []
        if not isinstance(events, list):
            continue
        stage = str(snap.get("stage_label") or "")
        is_manual = bool(meta.get("is_manual_force"))
        is_generic_key_report = "关键事件战况更新" in stage
        for event in events:
            if not isinstance(event, dict):
                continue
            key = event_identity_key(event)
            if not key:
                continue
            ledger[key] = event
            if is_manual or is_generic_key_report:
                reported_keys.add(key)
                continue
            for stage_text, matcher in stage_matchers:
                if stage_text in stage and matcher(event):
                    reported_keys.add(key)
                    break

    return [event for key, event in ledger.items() if key not in reported_keys]


def synthesize_yellow_card_events(stats, prev_meta, minute, clock_label, existing_events=None):
    """Create a side-level yellow-card event when cumulative card stats advance
    before the provider's concrete event feed exposes the card details.
    A later concrete event for the same side/minute shares the same semantic key.
    """
    existing = {
        (str(event.get("type") or ""), str(event.get("side_key") or "").upper(),
         re.sub(r"\\s+", "", str(event.get("clock") or "")).lower())
        for event in (existing_events or []) if isinstance(event, dict)
    }
    generated = []
    for side_key, stat_key in (("HOME", "yellow_h"), ("AWAY", "yellow_a")):
        try:
            current = float(stats.get(stat_key))
            previous = float(prev_meta.get(stat_key))
        except (TypeError, ValueError):
            continue
        delta = max(0, int(current - previous))
        for offset in range(delta):
            clock = str(clock_label or f"{minute}'")
            identity = ("yellow_card", side_key, re.sub(r"\\s+", "", clock).lower())
            if identity in existing:
                continue
            side = "主队" if side_key == "HOME" else "客队"
            generated.append({
                "uid": f"stat-yellow-{side_key.lower()}-{minute}-{offset}",
                "type": "yellow_card",
                "side_key": side_key,
                "clock": clock,
                "side": side,
                "text_cn": f"🟨 {clock} [{side}] 新增黄牌",
                "source": "cumulative_card_stat",
            })
            existing.add(identity)
    return generated


def reconcile_score_from_events(home_score, away_score, events):
    """Raise stale provider scores to the minimum supported by credited goal events."""
    try:
        home_value = max(0, int(home_score or 0))
    except (TypeError, ValueError):
        home_value = 0
    try:
        away_value = max(0, int(away_score or 0))
    except (TypeError, ValueError):
        away_value = 0

    event_home = 0
    event_away = 0
    for event in events or []:
        if not isinstance(event, dict) or event.get("type") != "goal":
            continue
        side = str(event.get("side_key") or "").upper()
        own_goal = bool(event.get("is_own_goal"))
        if side == "HOME":
            if own_goal:
                event_away += 1
            else:
                event_home += 1
        elif side == "AWAY":
            if own_goal:
                event_home += 1
            else:
                event_away += 1
    return max(home_value, event_home), max(away_value, event_away)


def reconcile_clock_from_events(provider_minute, provider_label, events):
    """Use a later observed key-event clock when the scoreboard clock lags behind."""
    try:
        best_minute = max(0, int(provider_minute or 0))
    except (TypeError, ValueError):
        best_minute = 0
    best_label = str(provider_label or "")
    for event in events or []:
        if not isinstance(event, dict):
            continue
        raw_clock = str(event.get("clock") or "").strip()
        match = re.search(
            r"(?<!\d)(\d{1,3})(?:\+(\d{1,2}))?\s*(?:['′]|min)?$",
            raw_clock,
            re.IGNORECASE,
        )
        if not match:
            continue
        minute = int(match.group(1)) + int(match.group(2) or 0)
        if minute > best_minute:
            best_minute = minute
            best_label = raw_clock or f"{minute}'"
    return best_minute, best_label


def select_automatic_live_update(
    *,
    norm_status: str,
    halftime_completed: bool,
    new_event_reason: Optional[str],
    score_changed: bool,
    kickoff_tick: bool,
    second_half_restart_tick: bool,
    periodic_live_tick: bool,
    due_periodic_node: Optional[int],
    clock_label: str,
    late_game_tick: bool,
) -> Optional[Tuple[str, str]]:
    """Choose one update reason without letting the halftime report swallow events.

    When the first poll after a quiet period observes both the halftime state
    and previously unseen first-half events, persist the event-triggered update
    first. The next poll can then emit the one-time halftime report. This keeps
    the event observation visible without fabricating historical probabilities.
    """
    if new_event_reason:
        return new_event_reason, "LIVE_TICK"

    if norm_status == "PAUSED" and not halftime_completed:
        return "中场复盘与下半场预测", "HALFTIME"

    if score_changed:
        return "比分变化战况更新", "LIVE_TICK"
    if kickoff_tick:
        return "开赛初始滚球更新", "LIVE_TICK"
    if second_half_restart_tick:
        return "下半场开球节点", "LIVE_TICK"
    if periodic_live_tick:
        return f"{due_periodic_node}分钟固定节点战况更新 ({clock_label})", "LIVE_TICK"
    if late_game_tick:
        return f"尾声阶段战况 ({clock_label})", "LIVE_TICK"
    return None

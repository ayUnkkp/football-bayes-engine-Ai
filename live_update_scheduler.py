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



def _event_clock_minute(clock):
    """Normalize regular/stoppage-time labels to their base match minute."""
    text = re.sub(r"\s+", "", str(clock or "")).strip().lower()
    match = re.match(r"^(\d+)(?:\+\d+)?(?:['’].*)?$", text)
    return int(match.group(1)) if match else text


def event_identity_key(event):
    """Stable semantic identity for a match event, independent of provider IDs."""
    if not isinstance(event, dict):
        return ""
    event_type = str(event.get("type") or "").strip().lower()
    clock = event.get("clock") or ""
    # Cumulative stats may report "90'" before the detailed feed publishes
    # "90'+1". For yellow cards these are the same side/minute event.
    clock_key = (
        str(_event_clock_minute(clock))
        if event_type == "yellow_card"
        else re.sub(r"\s+", "", str(clock)).lower()
    )
    return "|".join((
        event_type,
        clock_key,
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
    """Keep every unseen event in one report batch so mixed events cannot be lost."""
    rows = [event for event in (events or []) if isinstance(event, dict)]
    # Preserve the penalty-award + penalty-goal pair as two linked facts; the
    # commentary layer can describe the award and outcome without inventing a cause.
    return rows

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
        (str(event.get("type") or "").lower(),
         str(event.get("side_key") or "").upper(),
         str(_event_clock_minute(event.get("clock") or "")))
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
            identity = ("yellow_card", side_key, str(_event_clock_minute(clock)))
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


def _goal_elapsed_minute(event):
    """Normalize goal clocks such as 90+2' and 92' to the same elapsed minute."""
    raw = re.sub(r"\\s+", "", str((event or {}).get("clock") or ""))
    match = re.search(r"(?<!\\d)(\\d{1,3})(?:\\+(\\d{1,2}))?", raw)
    if match:
        return str(int(match.group(1)) + int(match.group(2) or 0))
    return raw.lower()


def _credited_goal_side(event):
    """Return the side that receives the goal, accounting for own goals."""
    side = str((event or {}).get("side_key") or "").strip().upper()
    if side not in ("HOME", "AWAY"):
        return ""
    if bool((event or {}).get("is_own_goal")):
        return "AWAY" if side == "HOME" else "HOME"
    return side


def _goal_player_key(event):
    raw = str((event or {}).get("player") or (event or {}).get("scorer") or "").strip()
    key = re.sub(r"[^a-z0-9\\u4e00-\\u9fff]+", "", raw.casefold())
    if key in {
        "", "unknownplayer", "未知球员", "球员待确认", "进球球员待数据源确认"
    }:
        return ""
    return key


def _synthetic_goal_score_index(event):
    """Read the cumulative score index from current or legacy synthetic goal rows."""
    value = (event or {}).get("score_index")
    try:
        index = int(value)
        if index > 0:
            return index
    except (TypeError, ValueError):
        pass
    uid = str((event or {}).get("uid") or "")
    match = re.search(r":(?:HOME|AWAY):(\\d+)$", uid)
    return int(match.group(1)) if match else None


def reconcile_score_from_events(home_score, away_score, events):
    """Raise a stale live score from unique credited goals, without replaying placeholders.

    Provider UIDs are not always stable. Concrete goals are therefore deduplicated
    by credited side, elapsed minute and scorer when available. A synthetic
    score-reconciliation goal is only retained until a concrete goal reaches its
    cumulative score index; a later provider event then replaces, rather than adds
    to, the placeholder.
    """
    try:
        home_value = max(0, int(home_score or 0))
    except (TypeError, ValueError):
        home_value = 0
    try:
        away_value = max(0, int(away_score or 0))
    except (TypeError, ValueError):
        away_value = 0

    concrete_counts = {"HOME": 0, "AWAY": 0}
    concrete_players_by_identity = {}
    concrete_clock_identities = set()
    synthetic_by_index = {}
    legacy_synthetic = {}
    seen_uids = set()

    for event in events or []:
        if not isinstance(event, dict) or event.get("type") != "goal":
            continue
        uid = str(event.get("uid") or "").strip()
        if uid and uid in seen_uids:
            continue
        if uid:
            seen_uids.add(uid)

        credited_side = _credited_goal_side(event)
        if not credited_side:
            continue

        clock_key = _goal_elapsed_minute(event)
        if event.get("synthetic_score_reconciliation"):
            score_index = _synthetic_goal_score_index(event)
            if score_index is not None:
                synthetic_by_index[(credited_side, score_index)] = event
            else:
                legacy_synthetic[(credited_side, clock_key)] = event
            continue

        # No usable clock means we cannot safely merge semantically different rows.
        if not clock_key:
            identity = (credited_side, "uid", uid or id(event))
        else:
            identity = (credited_side, clock_key)

        player_key = _goal_player_key(event)
        known_players = concrete_players_by_identity.get(identity)
        if known_players is not None:
            # Unknown player metadata can be enriched by a later copy of the
            # same goal. Two different known scorers in the same minute remain
            # two distinct scoring events.
            if not player_key or not known_players or player_key in known_players:
                if player_key:
                    known_players.add(player_key)
                continue
            known_players.add(player_key)
        else:
            concrete_players_by_identity[identity] = {player_key} if player_key else set()

        concrete_counts[credited_side] += 1
        if clock_key:
            concrete_clock_identities.add((credited_side, clock_key))

    event_counts = dict(concrete_counts)
    for (side, score_index), _event in synthetic_by_index.items():
        # score_index is the absolute goal number for this side. Once that many
        # concrete goals are present, this placeholder has been superseded.
        if concrete_counts[side] < score_index:
            event_counts[side] += 1

    for identity, _event in legacy_synthetic.items():
        # Legacy placeholders did not persist score_index. Replace one when a
        # concrete event for the same side/minute is now available.
        if identity not in concrete_clock_identities:
            event_counts[identity[0]] += 1

    return max(home_value, event_counts["HOME"]), max(away_value, event_counts["AWAY"])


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
        return f"75分钟后逐分钟战况更新 ({clock_label})", "LIVE_TICK"
    return None

def synthesize_missing_goal_events(
    *,
    previous_home_score,
    previous_away_score,
    current_home_score,
    current_away_score,
    observed_events,
    match_id,
    minute,
    clock_label,
    home_name,
    away_name,
):
    """Create transparent goal placeholders when the scoreboard advances first.

    Only synthesize the number of goals not already represented by newly
    observed concrete goal events. The scorer/assist are never guessed.
    """
    def _safe_int(value):
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    previous = {
        "HOME": _safe_int(previous_home_score),
        "AWAY": _safe_int(previous_away_score),
    }
    current = {
        "HOME": _safe_int(current_home_score),
        "AWAY": _safe_int(current_away_score),
    }
    observed = {"HOME": 0, "AWAY": 0}
    for event in observed_events or []:
        if not isinstance(event, dict) or event.get("type") != "goal":
            continue
        side = str(event.get("side_key") or "").upper()
        if side in observed:
            observed[side] += 1

    generated = []
    clock = str(clock_label or (f"{int(minute or 0)}'" if minute else "时间待核实"))
    for side_key in ("HOME", "AWAY"):
        score_delta = max(0, current[side_key] - previous[side_key])
        missing = max(0, score_delta - observed[side_key])
        side_name = str(home_name if side_key == "HOME" else away_name)
        side_cn = f"主队({side_name})" if side_key == "HOME" else f"客队({side_name})"
        for offset in range(missing):
            score_index = previous[side_key] + observed[side_key] + offset + 1
            uid = f"score-reconciled-goal:{match_id}:{side_key}:{score_index}"
            generated.append({
                "uid": uid,
                "type": "goal",
                "side_key": side_key,
                "clock": clock,
                "side": side_cn,
                "player": "进球球员待数据源确认",
                "is_penalty": False,
                "is_own_goal": False,
                "synthetic_score_reconciliation": True,
                "score_index": score_index,
                "source": "confirmed_score_without_key_event",
                "text_cn": (
                    f"⚽ {clock} [{side_cn}] 进球（比分已确认，"
                    "进球球员及助攻信息待数据源补齐）"
                ),
            })
    return generated


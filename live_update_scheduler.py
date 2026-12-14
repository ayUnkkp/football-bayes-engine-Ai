"""Deterministic selection of automatic live-match update triggers."""

from typing import Optional, Tuple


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

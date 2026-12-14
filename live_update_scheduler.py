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
    """Choose one update reason, giving the one-time halftime report priority.

    The halftime snapshot also records all currently observed event UIDs and
    completes the 45-minute checkpoint, so first-half events are not replayed
    as a separate 45' update during the same pause.
    """
    if norm_status == "PAUSED" and not halftime_completed:
        return "中场复盘与下半场预测", "HALFTIME"

    if new_event_reason:
        return new_event_reason, "LIVE_TICK"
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

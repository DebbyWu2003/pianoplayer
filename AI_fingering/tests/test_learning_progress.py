import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import pandas as pd

from learning_progress import (
    STATUS_LOCKED,
    STATUS_PASSED,
    STATUS_UNLOCKED,
    UNLOCK_TIER_PASS_THRESHOLD,
    is_unlocked,
    load_progress,
    mark_passed,
    piece_status,
    progress_summary,
    save_progress,
    tier_progress,
)


def _tiers_df():
    """3 層：tier0 5 首、tier1 2 首、tier2 1 首，刻意讓 tier0 曲數方便算 80% 門檻
    （5 首的 80% = 4 首）。"""
    rows = [
        {"piece_id": 1, "tier_index": 0, "tier_label": "初級", "progression_order": 0},
        {"piece_id": 2, "tier_index": 0, "tier_label": "初級", "progression_order": 1},
        {"piece_id": 3, "tier_index": 0, "tier_label": "初級", "progression_order": 2},
        {"piece_id": 4, "tier_index": 0, "tier_label": "初級", "progression_order": 3},
        {"piece_id": 5, "tier_index": 0, "tier_label": "初級", "progression_order": 4},
        {"piece_id": 6, "tier_index": 1, "tier_label": "中級", "progression_order": 5},
        {"piece_id": 7, "tier_index": 1, "tier_label": "中級", "progression_order": 6},
        {"piece_id": 8, "tier_index": 2, "tier_label": "高級", "progression_order": 7},
    ]
    return pd.DataFrame(rows)


def _state(unlocked_up_to_tier=0, passed=None):
    return {"unlocked_up_to_tier": unlocked_up_to_tier, "passed_piece_ids": passed or [], "attempts": []}


def test_whole_tier_unlocked_at_once_without_passing_anything():
    """放寬解鎖的重點：同一層全部曲子一開始就解鎖，不用先過關層內其他曲子。"""
    tiers_df = _tiers_df()
    state = _state(unlocked_up_to_tier=0)
    assert is_unlocked(1, tiers_df, state)
    assert is_unlocked(5, tiers_df, state)  # 層內最後一首，沒人過關也該解鎖
    assert not is_unlocked(6, tiers_df, state)  # 下一層還沒解鎖


def test_mark_passed_does_not_advance_tier_below_threshold():
    tiers_df = _tiers_df()
    state = _state()
    state = mark_passed(1, tiers_df, state)
    state = mark_passed(2, tiers_df, state)
    state = mark_passed(3, tiers_df, state)  # 3/5 = 60% < 80%
    assert state["unlocked_up_to_tier"] == 0
    assert not is_unlocked(6, tiers_df, state)


def test_mark_passed_advances_tier_at_threshold():
    tiers_df = _tiers_df()
    state = _state()
    for pid in (1, 2, 3, 4):  # 4/5 = 80%，達門檻
        state = mark_passed(pid, tiers_df, state)
    assert state["unlocked_up_to_tier"] == 1
    assert is_unlocked(6, tiers_df, state)
    assert is_unlocked(7, tiers_df, state)
    assert not is_unlocked(8, tiers_df, state)  # 高級還沒到


def test_mark_passed_can_cascade_through_multiple_tiers_in_one_call():
    """如果中級兩首都已經符合「過關」條件（只是中級當時還沒解鎖、晉級判斷
    輪不到它），過最後一首初級曲子讓初級達標時，應該一次連跳過中級、直接
    停在高級，而不是卡在中級——`mark_passed()` 用 while 迴圈就是為了這種
    一次要連晉兩層的情況。"""
    tiers_df = _tiers_df()
    state = _state(unlocked_up_to_tier=0, passed=[1, 2, 3, 6, 7])  # tier0 3/5、tier1 2/2，但 tier1 還沒輪到檢查
    state = mark_passed(4, tiers_df, state)  # tier0 達 4/5=80% → 晉級 tier1；接著發現 tier1 也已 2/2=100% → 再晉級 tier2
    assert state["unlocked_up_to_tier"] == 2
    assert is_unlocked(8, tiers_df, state)


def test_mark_passed_never_regresses_frontier():
    tiers_df = _tiers_df()
    state = _state(unlocked_up_to_tier=1, passed=[1, 2, 3, 4])
    # 重複標記已經過關的曲子，不該讓前緣退回去或報錯
    state = mark_passed(1, tiers_df, state)
    assert state["unlocked_up_to_tier"] == 1
    assert state["passed_piece_ids"].count(1) == 1  # 不會重複加入


def test_mark_passed_stops_at_max_tier():
    tiers_df = _tiers_df()
    state = _state(unlocked_up_to_tier=2, passed=[1, 2, 3, 4, 5, 6, 7])
    state = mark_passed(8, tiers_df, state)
    assert state["unlocked_up_to_tier"] == 2  # 沒有第 3 層可以晉級，停在最高層


def test_piece_status_reflects_passed_unlocked_locked():
    tiers_df = _tiers_df()
    state = _state(unlocked_up_to_tier=0, passed=[1])
    status = piece_status(tiers_df, state)
    by_id = dict(zip(tiers_df["piece_id"], status))
    assert by_id[1] == STATUS_PASSED
    assert by_id[2] == STATUS_UNLOCKED
    assert by_id[6] == STATUS_LOCKED


def test_tier_progress_reports_fraction_and_max_tier_flag():
    tiers_df = _tiers_df()
    state = _state(unlocked_up_to_tier=0, passed=[1, 2])
    tp = tier_progress(tiers_df, state)
    assert tp == {
        "tier_index": 0, "tier_label": "初級", "n_passed": 2, "n_total": 5,
        "threshold": UNLOCK_TIER_PASS_THRESHOLD, "is_max_tier": False,
    }
    state_top = _state(unlocked_up_to_tier=2, passed=[8])
    assert tier_progress(tiers_df, state_top)["is_max_tier"] is True


def test_progress_summary_mentions_tier_label_and_threshold_progress():
    tiers_df = _tiers_df()
    state = _state(unlocked_up_to_tier=0, passed=[1, 2])
    text = progress_summary(tiers_df, state)
    assert "初級" in text
    assert "2/5" in text


def test_old_format_progress_file_does_not_get_misread_as_a_tier(tmp_path):
    """舊檔案用的是 unlocked_up_to_index，這次沒有寫自動轉換——讀進來要從
    第 0 層重新開始，而不是把舊欄位的數字誤當成新欄位用。"""
    path = os.path.join(tmp_path, "old_progress.json")
    save_progress({"unlocked_up_to_index": 3, "passed_piece_ids": [1, 2]}, path)
    reloaded = load_progress(path)
    assert reloaded["unlocked_up_to_tier"] == 0
    assert reloaded["attempts"] == []

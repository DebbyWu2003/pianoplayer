import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import pandas as pd

from weakness_selection import (
    candidate_pool,
    recommend_by_weakness,
    tier_has_unpassed_non_candidate_pieces,
    weakest_dimension,
    weakness_scores,
)


def _attempt(note_accuracy=80.0, timing=80.0, articulation=80.0, dynamics=80.0):
    return {
        "piece_id": 1, "note_accuracy": note_accuracy, "timing": timing,
        "articulation": articulation, "dynamics": dynamics,
    }


def _tiers_df():
    """3 層、每層 2 首，PIG 跟 CIPI 都有，技巧特徵刻意拉開差距方便斷言。"""
    rows = [
        # tier_index 0（初級）
        {"piece_id": 1, "composer": "A", "title": "pig-easy", "source": "PIG",
         "tier_index": 0, "tier_label": "初級", "difficulty_score": -1.0,
         "note_density_z": 0.0, "interval_velocity_z": 0.0, "chord_complexity_z": 0.0, "finger_cost_z": 0.0},
        {"piece_id": 101, "composer": "B", "title": "cipi-easy-plain", "source": "CIPI",
         "tier_index": 0, "tier_label": "初級", "difficulty_score": -0.8,
         "note_density_z": -0.5, "interval_velocity_z": -0.5, "chord_complexity_z": -0.5, "finger_cost_z": -0.5},
        {"piece_id": 102, "composer": "B", "title": "cipi-easy-fast", "source": "CIPI",
         "tier_index": 0, "tier_label": "初級", "difficulty_score": 0.2,
         "note_density_z": 2.0, "interval_velocity_z": 2.0, "chord_complexity_z": 0.0, "finger_cost_z": 0.0},
        {"piece_id": 103, "composer": "B", "title": "cipi-easy-fingery", "source": "CIPI",
         "tier_index": 0, "tier_label": "初級", "difficulty_score": 0.1,
         "note_density_z": 0.0, "interval_velocity_z": 0.0, "chord_complexity_z": 0.0, "finger_cost_z": 2.5},
        # tier_index 1（中級，候選池也該含這層）
        {"piece_id": 201, "composer": "C", "title": "cipi-mid", "source": "CIPI",
         "tier_index": 1, "tier_label": "中級", "difficulty_score": 1.0,
         "note_density_z": 1.0, "interval_velocity_z": 1.0, "chord_complexity_z": 1.0, "finger_cost_z": 1.0},
        # tier_index 2（高級，太遠，不該出現在候選池）
        {"piece_id": 301, "composer": "D", "title": "cipi-hard", "source": "CIPI",
         "tier_index": 2, "tier_label": "高級", "difficulty_score": 3.0,
         "note_density_z": 3.0, "interval_velocity_z": 3.0, "chord_complexity_z": 3.0, "finger_cost_z": 3.0},
    ]
    return pd.DataFrame(rows)


def _state(attempts, unlocked_up_to_tier=0, passed=None):
    # 2026-12-29 起解鎖是整層一起解鎖：unlocked_up_to_tier=0 代表 tier_index<=0
    # 的曲子全部解鎖（不用先過關同層其他曲子），tier_index>=1 都還沒解鎖。
    return {
        "unlocked_up_to_tier": unlocked_up_to_tier,
        "passed_piece_ids": passed or [],
        "attempts": attempts,
    }


def test_weakness_scores_averages_all_history_not_just_recent():
    state = _state([_attempt(timing=90), _attempt(timing=10), _attempt(timing=50)])
    scores = weakness_scores(state)
    assert scores["timing"][0] == 50.0  # (90+10+50)/3，不是只看最後一筆
    assert scores["timing"][1] == 3


def test_weakness_scores_ignores_dynamics_dimension():
    scores = weakness_scores(_state([_attempt()]))
    assert set(scores.keys()) == {"note_accuracy", "timing", "articulation"}


def test_weakness_scores_skips_none_values():
    state = _state([{"piece_id": 1, "note_accuracy": 80, "timing": None, "articulation": 80, "dynamics": 80}])
    scores = weakness_scores(state)
    assert scores["timing"] == (None, 0)


def test_weakest_dimension_picks_lowest_average():
    state = _state([_attempt(note_accuracy=90, timing=90, articulation=20)] * 3)
    assert weakest_dimension(state) == "articulation"


def test_weakest_dimension_none_when_not_enough_samples():
    state = _state([_attempt(articulation=10)])  # 只有 1 筆，少於 MIN_SAMPLES_PER_DIMENSION
    assert weakest_dimension(state) is None


def test_candidate_pool_excludes_pig_and_far_tiers_and_passed_and_locked():
    """unlocked_up_to_tier=0 代表 tier_index=0 整層（1/101/102/103）都解鎖，
    tier_index>=1（201/301）還沒解鎖——201 雖然在候選池「同級或高一級」的
    範圍內，但下一層定義上還沒解鎖，所以也不該出現，候選池不會讓使用者
    看到還沒解鎖的曲子。"""
    tiers_df = _tiers_df()
    state = _state([_attempt()], unlocked_up_to_tier=0, passed=[101])
    pool = candidate_pool(tiers_df, state)
    pool_ids = set(pool["piece_id"])
    assert 1 not in pool_ids  # PIG 不當推薦對象
    assert 101 not in pool_ids  # 已過關
    assert 201 not in pool_ids  # 下一層還沒解鎖
    assert 301 not in pool_ids  # tier_index 2，超出「同級或高一級」，也還沒解鎖
    assert pool_ids == {102, 103}


def test_candidate_pool_has_multiple_choices_even_with_nothing_passed_yet():
    """2026-12-29 放寬解鎖後的重點：同一層全部曲子一開始就解鎖，不用先過關
    層內其他曲子，候選池才會真的有多首可以依弱點挑選（呼應 4-3 原本的設計
    意圖，舊的單一索引機制下這裡永遠只有 0～1 首）。"""
    tiers_df = _tiers_df()
    state = _state([_attempt()], unlocked_up_to_tier=0, passed=[])
    pool = candidate_pool(tiers_df, state)
    assert set(pool["piece_id"]) == {101, 102, 103}


def test_recommend_timing_weakness_picks_fast_dense_piece():
    tiers_df = _tiers_df()
    state = _state([_attempt(note_accuracy=90, timing=10, articulation=90)] * 3,
                   unlocked_up_to_tier=0, passed=[101])
    rec = recommend_by_weakness(tiers_df, state)
    assert rec is not None
    assert rec["dimension"] == "timing"
    assert rec["piece_id"] == 102  # note_density_z+interval_velocity_z 最高
    assert rec["tier_label"] == "初級"  # 給 UI 標示要到哪個難度層分頁找這首


def test_recommend_articulation_weakness_picks_high_finger_cost_piece():
    tiers_df = _tiers_df()
    state = _state([_attempt(note_accuracy=90, timing=90, articulation=10)] * 3,
                   unlocked_up_to_tier=0, passed=[101])
    rec = recommend_by_weakness(tiers_df, state)
    assert rec["dimension"] == "articulation"
    assert rec["piece_id"] == 103  # finger_cost_z 最高


def test_recommend_note_accuracy_weakness_picks_easiest_candidate():
    tiers_df = _tiers_df()
    state = _state([_attempt(note_accuracy=10, timing=90, articulation=90)] * 3,
                   unlocked_up_to_tier=0, passed=[101])
    rec = recommend_by_weakness(tiers_df, state)
    assert rec["dimension"] == "note_accuracy"
    assert rec["piece_id"] == 103  # 候選池是 {102, 103}（201 還沒解鎖），103 的 difficulty_score 較低


def test_recommend_returns_none_when_pool_empty():
    tiers_df = _tiers_df()
    state = _state([_attempt(timing=10)] * 3, unlocked_up_to_tier=0,
                   passed=[101, 102, 103, 201])  # 全部過關，候選池空
    assert recommend_by_weakness(tiers_df, state) is None


def test_recommend_returns_none_when_not_enough_attempts():
    tiers_df = _tiers_df()
    state = _state([_attempt()], unlocked_up_to_tier=0)  # 只有 1 筆紀錄
    assert recommend_by_weakness(tiers_df, state) is None


def test_tier_has_unpassed_non_candidate_pieces_true_when_pig_piece_still_unpassed():
    """同層的 CIPI（101/102/103）都過關了，但 PIG（piece 1）還沒——這層還有
    「不算候選池推薦對象、但還沒過關」的曲子，呼叫端要用這個區分候選池空的
    兩種原因。"""
    tiers_df = _tiers_df()
    state = _state([_attempt()], unlocked_up_to_tier=0, passed=[101, 102, 103])
    assert tier_has_unpassed_non_candidate_pieces(tiers_df, state) is True


def test_tier_has_unpassed_non_candidate_pieces_false_when_everything_passed():
    tiers_df = _tiers_df()
    state = _state([_attempt()], unlocked_up_to_tier=0, passed=[1, 101, 102, 103])
    assert tier_has_unpassed_non_candidate_pieces(tiers_df, state) is False


def test_tier_has_unpassed_non_candidate_pieces_false_when_tier_has_no_pig():
    """tier_index=1 這層的固定曲只有 CIPI（piece 201），沒有 PIG，自然是 False。"""
    tiers_df = _tiers_df()
    state = _state([_attempt()], unlocked_up_to_tier=1, passed=[])
    assert tier_has_unpassed_non_candidate_pieces(tiers_df, state) is False

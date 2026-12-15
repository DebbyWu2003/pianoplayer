import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import pandas as pd

from weakness_selection import (
    candidate_pool,
    recommend_by_weakness,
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
         "tier_index": 0, "difficulty_score": -1.0,
         "note_density_z": 0.0, "interval_velocity_z": 0.0, "chord_complexity_z": 0.0, "finger_cost_z": 0.0},
        {"piece_id": 101, "composer": "B", "title": "cipi-easy-plain", "source": "CIPI",
         "tier_index": 0, "difficulty_score": -0.8,
         "note_density_z": -0.5, "interval_velocity_z": -0.5, "chord_complexity_z": -0.5, "finger_cost_z": -0.5},
        {"piece_id": 102, "composer": "B", "title": "cipi-easy-fast", "source": "CIPI",
         "tier_index": 0, "difficulty_score": 0.2,
         "note_density_z": 2.0, "interval_velocity_z": 2.0, "chord_complexity_z": 0.0, "finger_cost_z": 0.0},
        {"piece_id": 103, "composer": "B", "title": "cipi-easy-fingery", "source": "CIPI",
         "tier_index": 0, "difficulty_score": 0.1,
         "note_density_z": 0.0, "interval_velocity_z": 0.0, "chord_complexity_z": 0.0, "finger_cost_z": 2.5},
        # tier_index 1（中級，候選池也該含這層）
        {"piece_id": 201, "composer": "C", "title": "cipi-mid", "source": "CIPI",
         "tier_index": 1, "difficulty_score": 1.0,
         "note_density_z": 1.0, "interval_velocity_z": 1.0, "chord_complexity_z": 1.0, "finger_cost_z": 1.0},
        # tier_index 2（高級，太遠，不該出現在候選池）
        {"piece_id": 301, "composer": "D", "title": "cipi-hard", "source": "CIPI",
         "tier_index": 2, "difficulty_score": 3.0,
         "note_density_z": 3.0, "interval_velocity_z": 3.0, "chord_complexity_z": 3.0, "finger_cost_z": 3.0},
    ]
    return pd.DataFrame(rows)


def _state(attempts, unlocked_up_to_index=3, passed=None):
    # progression_order 沒給時 sorted_tiers() 退回 difficulty_score；用它決定排序／解鎖前緣。
    return {
        "unlocked_up_to_index": unlocked_up_to_index,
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
    """排序（依 difficulty_score）：piece1, 101, 103, 102, 201, 301。
    unlocked_up_to_index=3 代表解鎖到 102 這格（前 4 個位置），frontier 落在
    tier_index=0；201（tier_index=1）雖然在候選池「同級或高一級」的範圍內，
    但這條線性進度還沒解鎖到它，所以也不該出現——候選池不會讓使用者看到
    還沒解鎖的曲子。"""
    tiers_df = _tiers_df()
    state = _state([_attempt()], unlocked_up_to_index=3, passed=[101])
    pool = candidate_pool(tiers_df, state)
    pool_ids = set(pool["piece_id"])
    assert 1 not in pool_ids  # PIG 不當推薦對象
    assert 101 not in pool_ids  # 已過關
    assert 201 not in pool_ids  # 還沒解鎖到這裡
    assert 301 not in pool_ids  # tier_index 2，超出「同級或高一級」，也還沒解鎖
    assert pool_ids == {102, 103}


def test_recommend_timing_weakness_picks_fast_dense_piece():
    tiers_df = _tiers_df()
    state = _state([_attempt(note_accuracy=90, timing=10, articulation=90)] * 3,
                   unlocked_up_to_index=3, passed=[101])
    rec = recommend_by_weakness(tiers_df, state)
    assert rec is not None
    assert rec["dimension"] == "timing"
    assert rec["piece_id"] == 102  # note_density_z+interval_velocity_z 最高


def test_recommend_articulation_weakness_picks_high_finger_cost_piece():
    tiers_df = _tiers_df()
    state = _state([_attempt(note_accuracy=90, timing=90, articulation=10)] * 3,
                   unlocked_up_to_index=3, passed=[101])
    rec = recommend_by_weakness(tiers_df, state)
    assert rec["dimension"] == "articulation"
    assert rec["piece_id"] == 103  # finger_cost_z 最高


def test_recommend_note_accuracy_weakness_picks_easiest_candidate():
    tiers_df = _tiers_df()
    state = _state([_attempt(note_accuracy=10, timing=90, articulation=90)] * 3,
                   unlocked_up_to_index=3, passed=[101])
    rec = recommend_by_weakness(tiers_df, state)
    assert rec["dimension"] == "note_accuracy"
    assert rec["piece_id"] == 103  # 候選池是 {102, 103}（201 還沒解鎖），103 的 difficulty_score 較低


def test_recommend_returns_none_when_pool_empty():
    tiers_df = _tiers_df()
    state = _state([_attempt(timing=10)] * 3, unlocked_up_to_index=3,
                   passed=[101, 102, 103, 201])  # 全部過關，候選池空
    assert recommend_by_weakness(tiers_df, state) is None


def test_recommend_returns_none_when_not_enough_attempts():
    tiers_df = _tiers_df()
    state = _state([_attempt()], unlocked_up_to_index=3)  # 只有 1 筆紀錄
    assert recommend_by_weakness(tiers_df, state) is None

import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import pandas as pd
import pytest

from performance_alignment import align_performance_to_reference


def _user_df(rows: list[dict]) -> pd.DataFrame:
    """建一個跟 `pipeline.analyze()` 的 `detail` 形狀相容的最小 DataFrame。"""
    defaults = {"velocity": 64.0, "frame_offset": None, "key_offset": None, "real_finger": 0}
    full_rows = []
    for r in rows:
        row = {**defaults, **r}
        if row["frame_offset"] is None:
            row["frame_offset"] = row["onset"] + 0.2
        if row["key_offset"] is None:
            row["key_offset"] = row["onset"] + 0.15
        full_rows.append(row)
    return pd.DataFrame(full_rows)


def _ref(pitches_times_fingers: list[tuple[int, float, int]]) -> dict:
    return {
        "right": [{"pitch": p, "time": t, "finger": f, "duration": 0.5} for p, t, f in pitches_times_fingers],
        "left": [],
    }


def test_perfect_match_no_missed_no_extra():
    ref = _ref([(60, 0.0, 1), (62, 1.0, 2), (64, 2.0, 3)])
    detail = _user_df([
        {"hand": "Right", "onset": 0.01, "midi_note": 60, "real_finger": 1},
        {"hand": "Right", "onset": 1.02, "midi_note": 62, "real_finger": 2},
        {"hand": "Right", "onset": 2.01, "midi_note": 64, "real_finger": 3},
    ])
    result = align_performance_to_reference(detail, ref)
    assert len(result["pairs"]) == 3
    assert result["missed"].empty
    assert result["extra"].empty
    assert result["per_hand"]["Right"] == {"n_ref": 3, "n_user": 3, "n_pairs": 3}
    assert "Left" not in result["per_hand"]  # 左手兩邊都是 0 筆，不該出現在 per_hand 裡
    # 配對內容正確：pitch/finger 要對得上
    row = result["pairs"][result["pairs"]["pitch"] == 62].iloc[0]
    assert row["ref_finger"] == 2
    assert row["real_finger"] == 2


def test_missing_one_note_shows_up_in_missed():
    ref = _ref([(60, 0.0, 1), (62, 1.0, 2), (64, 2.0, 3), (67, 3.0, 4)])
    detail = _user_df([  # 使用者沒彈到 62 這個音
        {"hand": "Right", "onset": 0.01, "midi_note": 60, "real_finger": 1},
        {"hand": "Right", "onset": 2.01, "midi_note": 64, "real_finger": 3},
        {"hand": "Right", "onset": 3.02, "midi_note": 67, "real_finger": 4},
    ])
    result = align_performance_to_reference(detail, ref)
    assert len(result["pairs"]) == 3
    assert len(result["missed"]) == 1
    assert result["missed"].iloc[0]["pitch"] == 62
    assert result["extra"].empty
    assert result["per_hand"]["Right"] == {"n_ref": 4, "n_user": 3, "n_pairs": 3}


def test_extra_note_shows_up_in_extra():
    ref = _ref([(60, 0.0, 1), (62, 1.0, 2), (64, 2.0, 3)])
    detail = _user_df([
        {"hand": "Right", "onset": 0.01, "midi_note": 60, "real_finger": 1},
        {"hand": "Right", "onset": 0.55, "midi_note": 61, "real_finger": 1},  # 多彈了一個不在參考裡的音
        {"hand": "Right", "onset": 1.02, "midi_note": 62, "real_finger": 2},
        {"hand": "Right", "onset": 2.01, "midi_note": 64, "real_finger": 3},
    ])
    result = align_performance_to_reference(detail, ref)
    assert len(result["pairs"]) == 3
    assert result["missed"].empty
    assert len(result["extra"]) == 1
    assert result["extra"].iloc[0]["pitch"] == 61
    assert result["per_hand"]["Right"] == {"n_ref": 3, "n_user": 4, "n_pairs": 3}


def test_one_wrong_note_produces_one_missed_and_one_extra():
    ref = _ref([(60, 0.0, 1), (62, 1.0, 2), (64, 2.0, 3)])
    detail = _user_df([  # 第二個音彈錯成 99 而不是 62
        {"hand": "Right", "onset": 0.01, "midi_note": 60, "real_finger": 1},
        {"hand": "Right", "onset": 1.02, "midi_note": 99, "real_finger": 5},
        {"hand": "Right", "onset": 2.01, "midi_note": 64, "real_finger": 3},
    ])
    result = align_performance_to_reference(detail, ref)
    assert len(result["pairs"]) == 2
    assert set(result["pairs"]["pitch"]) == {60, 64}
    assert len(result["missed"]) == 1
    assert result["missed"].iloc[0]["pitch"] == 62
    assert len(result["extra"]) == 1
    assert result["extra"].iloc[0]["pitch"] == 99


def test_chord_order_reversal_still_aligns_correctly():
    """參考序列裡的和弦用「高音先列、低音後列」刻意跟使用者的實際彈奏順序
    （低音先按、高音後按）相反——如果沒有先分組再依音高排序，naive LCS 在這
    兩條順序互相顛倒的序列上，只能保留其中一個音的配對（因為 LCS 要求兩邊
    保持同一個先後順序，無法同時把 64 配 64、67 配 67）。驗證分組排序之後
    兩個音都能正確配對，而且配對到同一個音高，不是隨便配對到。
    """
    ref = _ref([(67, 2.00, 5), (64, 2.03, 3)])  # 參考序列：高音先列（time 較早，踏板錯開的效果）
    detail = _user_df([  # 使用者：低音先彈（onset 較早），高音後彈
        {"hand": "Right", "onset": 5.00, "midi_note": 64, "real_finger": 3},
        {"hand": "Right", "onset": 5.02, "midi_note": 67, "real_finger": 5},
    ])
    result = align_performance_to_reference(detail, ref)
    assert len(result["pairs"]) == 2  # 關鍵斷言：沒有分組排序的話這裡只會是 1
    assert result["missed"].empty
    assert result["extra"].empty
    pairs_by_pitch = result["pairs"].set_index("pitch")
    assert pairs_by_pitch.loc[64, "ref_finger"] == 3
    assert pairs_by_pitch.loc[67, "ref_finger"] == 5


def test_reference_without_duration_or_beat_fields_does_not_crash():
    """舊格式的 reference（沒有 Phase A1 新增的 duration/beat/measure）要能退回
    只用 pitch/time/finger，不能整支爆掉。"""
    ref = {"right": [{"pitch": 60, "time": 0.0, "finger": 1}], "left": []}
    detail = _user_df([{"hand": "Right", "onset": 0.01, "midi_note": 60, "real_finger": 1}])
    result = align_performance_to_reference(detail, ref)
    assert len(result["pairs"]) == 1
    row = result["pairs"].iloc[0]
    assert row["ref_duration"] is None
    assert row["ref_beat"] is None

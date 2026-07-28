import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import numpy as np
import pandas as pd
import pytest

from expressive_pipeline import compute_local_arousal, compute_local_arousal_for_piece


def _mk_df(onset_time, offset_time, onset_vel, temp_midi):
    return pd.DataFrame(
        {
            "onset_time": onset_time,
            "offset_time": offset_time,
            "onset_vel": onset_vel,
            "temp_midi": temp_midi,
        }
    )


def test_compute_local_arousal_returns_values_in_range():
    df = _mk_df(
        onset_time=[0.0, 0.5, 1.0, 1.5, 2.0],
        offset_time=[0.4, 0.9, 1.4, 1.9, 2.4],
        onset_vel=[60, 60, 60, 60, 60],
        temp_midi=[60, 62, 64, 65, 67],
    )
    arousal = compute_local_arousal(df)
    assert arousal.shape == (5,)
    assert np.all(arousal >= -1.0) and np.all(arousal <= 1.0)


def test_fast_loud_wide_leap_scores_higher_than_slow_soft_small_step():
    # 前段：快、大聲、大跳進（onset 間隔 0.1 秒、velocity 120、跳 12 半音）
    fast_df = _mk_df(
        onset_time=[0.0, 0.1, 0.2],
        offset_time=[0.08, 0.18, 0.28],
        onset_vel=[120, 120, 120],
        temp_midi=[60, 72, 60],
    )
    # 後段：慢、輕聲、級進（onset 間隔 1.0 秒、velocity 30、跳 1 半音）
    slow_df = _mk_df(
        onset_time=[0.0, 1.0, 2.0],
        offset_time=[0.9, 1.9, 2.9],
        onset_vel=[30, 30, 30],
        temp_midi=[60, 61, 60],
    )
    fast_arousal = compute_local_arousal(fast_df)
    slow_arousal = compute_local_arousal(slow_df)
    assert fast_arousal[1:].mean() > slow_arousal[1:].mean()


def test_compute_local_arousal_empty_df_returns_empty_array():
    df = _mk_df(onset_time=[], offset_time=[], onset_vel=[], temp_midi=[])
    arousal = compute_local_arousal(df)
    assert arousal.shape == (0,)


def test_compute_local_arousal_for_piece_aligns_with_valid_label_filter(tmp_path):
    # 手刻一個最小 PIG 格式檔案：3 個右手（channel 0）有效音符 + 1 個無效指法（99）會被濾掉。
    pig_text = (
        "0\t0.0\t0.4\tC4\t60\t60\t0\t1\n"
        "1\t0.5\t0.9\tD4\t70\t60\t0\t2\n"
        "2\t1.0\t1.4\tE4\t80\t60\t0\t99\n"
        "3\t1.5\t1.9\tF4\t90\t60\t0\t3\n"
    )
    pig_path = tmp_path / "999-1_fingering.txt"
    pig_path.write_text(pig_text, encoding="utf-8")

    arousal = compute_local_arousal_for_piece(str(pig_path), hand_channel=0)
    assert arousal.shape == (3,)  # 第三個音（指法 99）被濾掉，只剩 3 個有效音


def test_first_note_tempo_signal_is_neutral_not_artificially_maxed():
    # 三個音，onset 間隔皆為 1.0 秒（不快），velocity/音高皆不變——除了「是不是
    # 第一個音」以外，第二、三個音跟第一個音的處境完全一樣。修法前的 bug：第一個
    # 音的 IOI 用 prepend 造出 0，被夾到極端高速，tempo_signal 被錯誤地拉到 +1
    # （不管實際速度多慢）。
    df = _mk_df(
        onset_time=[0.0, 1.0, 2.0],
        offset_time=[0.9, 1.9, 2.9],
        onset_vel=[60, 60, 60],
        temp_midi=[60, 60, 60],
    )
    arousal = compute_local_arousal(df)
    assert abs(arousal[0] - arousal[1]) < 0.1


def test_compute_local_arousal_for_piece_computes_ioi_before_filtering(tmp_path):
    # C4(t=0) -> D4(t=0.1，指法無效 99，會被濾掉) -> E4(t=2.0)
    pig_text = (
        "0\t0.0\t0.4\tC4\t60\t60\t0\t1\n"
        "1\t0.1\t0.4\tD4\t60\t60\t0\t99\n"
        "2\t2.0\t2.4\tE4\t60\t60\t0\t2\n"
    )
    pig_path = tmp_path / "998-1_fingering.txt"
    pig_path.write_text(pig_text, encoding="utf-8")

    arousal = compute_local_arousal_for_piece(str(pig_path), hand_channel=0)

    # 正確做法：IOI/音程要用「濾掉無效指法之前」的完整序列計算，濾掉的動作
    # 只發生在最後一步（取出對應位置的值）。
    full_df = _mk_df(
        onset_time=[0.0, 0.1, 2.0],
        offset_time=[0.4, 0.4, 2.4],
        onset_vel=[60, 60, 60],
        temp_midi=[60, 62, 64],
    )
    expected_full = compute_local_arousal(full_df)
    assert np.allclose(arousal, expected_full[[0, 2]])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

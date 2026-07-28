import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import numpy as np
import pandas as pd
import pytest

from expressive_pipeline import compute_local_arousal, compute_local_arousal_for_piece
from pig_pipeline import HybridDecodeConfig, NoteEvent, viterbi_hybrid_decode

from expressive_pipeline import viterbi_hybrid_decode_expressive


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


def _mk_event(midi, onset, key_x, is_chord=False, chord_id=-1, chord_nr=0, n_in_chord=1):
    return NoteEvent(
        midi=midi,
        onset=onset,
        duration=0.3,
        is_black=False,
        key_x=key_x,
        is_chord=is_chord,
        chord_id=chord_id,
        chord_nr=chord_nr,
        n_in_chord=n_in_chord,
    )


def test_expressive_decode_matches_baseline_when_sensitivity_zero():
    rng = np.random.default_rng(0)
    events = [_mk_event(60 + i, onset=float(i), key_x=float(i) * 2.0) for i in range(6)]
    probs = rng.dirichlet(np.ones(5), size=len(events))
    config = HybridDecodeConfig(hand_size="M", soft_log_penalty=-2.5, transition_weight=0.0)
    local_arousal = rng.uniform(-1, 1, size=len(events))

    baseline = viterbi_hybrid_decode(probs, events, hand_side="right", decode_config=config)
    expressive = viterbi_hybrid_decode_expressive(
        probs,
        events,
        local_arousal,
        hand_side="right",
        decode_config=config,
        arousal_sensitivity=0.0,
    )
    assert np.array_equal(baseline, expressive)


def test_expressive_decode_still_blocks_hard_violation_regardless_of_arousal():
    # 同一和弦兩音用同一指是 HARD 違規，理應永遠被禁止，不管 arousal 多極端。
    events = [
        _mk_event(60, onset=0.0, key_x=0.0, is_chord=True, chord_id=0, chord_nr=0, n_in_chord=2),
        _mk_event(64, onset=0.0, key_x=5.0, is_chord=True, chord_id=0, chord_nr=1, n_in_chord=2),
    ]
    # emission 機率刻意讓「兩音都用食指」看起來最誘人（index 1 = finger 2）。
    probs = np.array([[0.05, 0.8, 0.05, 0.05, 0.05], [0.05, 0.8, 0.05, 0.05, 0.05]])
    config = HybridDecodeConfig(hand_size="M", soft_log_penalty=-2.5, transition_weight=0.0)
    local_arousal = np.array([1.0, 1.0])

    result = viterbi_hybrid_decode_expressive(
        probs,
        events,
        local_arousal,
        hand_side="right",
        decode_config=config,
        arousal_sensitivity=10.0,
    )
    assert result[0] != result[1]


def test_expressive_decode_length_mismatch_raises():
    events = [_mk_event(60, onset=0.0, key_x=0.0), _mk_event(62, onset=1.0, key_x=2.0)]
    probs = np.full((2, 5), 0.2)
    config = HybridDecodeConfig(hand_size="M")
    with pytest.raises(ValueError):
        viterbi_hybrid_decode_expressive(
            probs, events, np.array([0.0]), hand_side="right", decode_config=config,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

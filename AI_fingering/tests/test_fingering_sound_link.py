import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import numpy as np
import pandas as pd
import pytest

from fingering_sound_link import (
    _cliffs_delta,
    aggregate_across_recordings,
    flag_problem_transitions,
    link_fingering_to_sound,
    per_note_sound_anomaly,
)


def _mk_detail(n, anomaly_idx=(), jitter_s=0.15, vel_jump=40.0, thumb_idx=(), base_finger=3):
    onsets = np.arange(n, dtype=float) * 0.3
    real_fingers = [base_finger] * n
    model_fingers = [base_finger] * n
    velocities = [64.0] * n
    for idx in thumb_idx:
        real_fingers[idx] = 1
        model_fingers[idx] = 1
    for idx in anomaly_idx:
        onsets[idx:] += jitter_s  # 這個音之後整段累積位移，模擬「這裡卡了一下，後面跟著延後」
        velocities[idx] += vel_jump
        model_fingers[idx] = base_finger + 1 if real_fingers[idx] == base_finger else base_finger  # 製造 mismatch
    return pd.DataFrame({
        "hand": "Right", "onset": onsets, "midi_note": 60,
        "real_finger": real_fingers, "model_finger": model_fingers, "velocity": velocities,
        "key_offset": onsets + 0.2, "frame_offset": onsets + 0.2,
    })


def _mk_transitions(detail: pd.DataFrame) -> pd.DataFrame:
    g = detail.sort_values("onset").reset_index(drop=True)
    rows = []
    for i in range(1, len(g)):
        cost_real = float(abs(g.loc[i - 1, "real_finger"] - g.loc[i, "real_finger"])) + 1.0
        rows.append({
            "hand": "Right", "onset": float(g.loc[i, "onset"]), "midi_note": int(g.loc[i, "midi_note"]),
            "real_finger": int(g.loc[i, "real_finger"]), "model_finger": int(g.loc[i, "model_finger"]),
            "match": bool(g.loc[i, "real_finger"] == g.loc[i, "model_finger"]),
            "cost_real": cost_real, "cost_model": cost_real, "cost_diff": 0.0,
            "reach_real_cm": 0.0, "reach_model_cm": 0.0, "reach_diff_cm": 0.0,
        })
    return pd.DataFrame(rows)


def test_per_note_sound_anomaly_flags_injected_jitter():
    detail = _mk_detail(n=12, anomaly_idx=(6,), jitter_s=0.2, vel_jump=50.0)
    anomaly = per_note_sound_anomaly(detail)
    anomaly = anomaly.sort_values("onset").reset_index(drop=True)
    flagged_row = anomaly.iloc[6]
    clean_row = anomaly.iloc[3]  # 遠離注入點的乾淨音符
    assert flagged_row["timing_residual_abs_ms"] > clean_row["timing_residual_abs_ms"]
    assert flagged_row["velocity_anomaly"] > (clean_row["velocity_anomaly"] or 0)


def test_first_note_has_no_timing_residual():
    """第一個音沒有前一個音可以算 IOI，timing_residual 應該是缺值（NaN/None），不是報錯或 0。"""
    detail = _mk_detail(n=10)
    anomaly = per_note_sound_anomaly(detail).sort_values("onset").reset_index(drop=True)
    assert pd.isna(anomaly.iloc[0]["timing_residual_abs_ms"])


def test_cliffs_delta_known_values():
    a = np.array([10.0] * 20)
    b = np.array([1.0] * 20)
    assert _cliffs_delta(a, b) == pytest.approx(1.0)
    assert _cliffs_delta(b, a) == pytest.approx(-1.0)
    interleaved_a = np.arange(20, dtype=float)
    interleaved_b = np.arange(20, dtype=float)
    assert _cliffs_delta(interleaved_a, interleaved_b) == pytest.approx(0.0, abs=0.15)


def test_mismatch_group_shows_higher_anomaly_than_match_group():
    anomaly_idx = list(range(5, 50, 3))  # 約 15 個刻意製造的 mismatch+異常音
    detail = _mk_detail(n=50, anomaly_idx=anomaly_idx, jitter_s=0.1, vel_jump=30.0)
    transitions = _mk_transitions(detail)
    link = link_fingering_to_sound(transitions, detail)

    comp = link["group_comparisons"]["match_vs_mismatch"]
    assert comp["timing_residual"]["n_b"] >= 10  # mismatch 組樣本夠多才會真的做檢定
    assert comp["timing_residual"]["cliffs_delta"] is not None
    assert comp["timing_residual"]["cliffs_delta"] < -0.3  # match(a) 明顯比 mismatch(b) 小
    assert comp["timing_residual"]["p_value"] < 0.05
    assert comp["velocity_anomaly"]["cliffs_delta"] < -0.3


def test_thumb_transitions_flagged_and_show_higher_anomaly():
    thumb_idx = list(range(4, 50, 4))  # 固定穿插的拇指轉移
    detail = _mk_detail(n=50, anomaly_idx=thumb_idx, jitter_s=0.1, vel_jump=30.0, thumb_idx=thumb_idx)
    transitions = _mk_transitions(detail)
    link = link_fingering_to_sound(transitions, detail)

    merged = link["merged"]
    assert merged["involves_thumb"].sum() >= 10
    comp = link["group_comparisons"]["thumb_vs_other"]
    assert comp["timing_residual"]["cliffs_delta"] is not None
    assert comp["timing_residual"]["cliffs_delta"] > 0.3  # 拇指組（a）比其他組（b）異常值更高


def test_advice_mentions_mismatch_count_and_uses_mmss_format():
    anomaly_idx = [10, 20, 30]
    detail = _mk_detail(n=40, anomaly_idx=anomaly_idx, jitter_s=0.2, vel_jump=50.0)
    transitions = _mk_transitions(detail)
    link = link_fingering_to_sound(transitions, detail)
    assert f"{len(anomaly_idx)} 處指法跟建議不同" in link["advice_zh"][0]
    assert any(":" in note for note in link["advice_zh"][1:])  # mm:ss 格式


def test_no_mismatches_returns_friendly_message():
    detail = _mk_detail(n=15)  # 完全沒有刻意製造的 mismatch
    transitions = _mk_transitions(detail)
    link = link_fingering_to_sound(transitions, detail)
    assert link["advice_zh"] == ["這次指法跟建議完全一致，沒有需要特別練習的轉移。"]


def test_chord_notes_do_not_inflate_merged_row_count():
    """Phase A4 用真實 PianoVAM 資料測試時抓到的 bug：和弦（同一手同時按下多個不同
    音高、`onset` 完全相同）會讓 `(hand, onset)` 不是唯一鍵，merge 時變成多對多笛卡兒積，
    列數暴增（4 筆真實錄音疊起來後，列數比 `transitions` 總筆數多了 2 倍以上）。
    這裡用一個刻意有和弦的小例子鎖住修正後的行為：`merged` 的列數應該剛好等於
    `transitions` 的列數，不多不少。
    """
    n = 10
    onsets = np.arange(n, dtype=float) * 0.3
    pitches = [60 + i for i in range(n)]
    onsets[4] = onsets[3]  # 第 3、4 個音 onset 相同、音高不同 -> 一個真正的和弦
    pitches[4] = 67
    detail = pd.DataFrame({
        "hand": "Right", "onset": onsets, "midi_note": pitches,
        "real_finger": [((i % 5) + 1) for i in range(n)],
        "model_finger": [((i % 5) + 1) for i in range(n)],
        "velocity": [64.0] * n, "key_offset": onsets + 0.2, "frame_offset": onsets + 0.2,
    })
    transitions = _mk_transitions(detail)
    link = link_fingering_to_sound(transitions, detail)
    assert len(link["merged"]) == len(transitions)


def test_flagged_has_app_compatible_columns_and_matches_advice_count():
    """`flagged`（Phase A4 補做：接進 `app.py` 的清單）要跟既有的 `top_divergent`
    表格欄位相容，才能沿用同一套「點表格列跳轉影片」互動（`on_divergent_row_select`
    需要 hand/onset/midi_note/real_finger/model_finger/cost_diff）。"""
    anomaly_idx = [10, 20, 30]
    detail = _mk_detail(n=40, anomaly_idx=anomaly_idx, jitter_s=0.2, vel_jump=50.0)
    transitions = _mk_transitions(detail)
    link = link_fingering_to_sound(transitions, detail)

    flagged = link["flagged"]
    for col in ("hand", "onset", "midi_note", "real_finger", "model_finger", "cost_diff"):
        assert col in flagged.columns
    assert len(flagged) == len(anomaly_idx)
    # advice_zh 第一條是總覽句，之後每一條對應 flagged 的一列
    assert len(link["advice_zh"]) == 1 + min(len(flagged), 5)
    # flag_problem_transitions() 單獨呼叫也要跟 link_fingering_to_sound() 內部算的一樣
    assert flag_problem_transitions(link["merged"])["onset"].tolist() == flagged["onset"].tolist()


def test_aggregate_across_recordings_pools_multiple_recordings():
    detail_a = _mk_detail(n=20, anomaly_idx=(5, 10))
    detail_b = _mk_detail(n=25, anomaly_idx=(8, 15))
    trans_a, trans_b = _mk_transitions(detail_a), _mk_transitions(detail_b)

    result = aggregate_across_recordings(
        [(trans_a, detail_a), (trans_b, detail_b)], recording_ids=["rec_a", "rec_b"],
    )
    assert result["n_recordings"] == 2
    assert set(result["merged"]["recording"]) == {"rec_a", "rec_b"}
    assert len(result["merged"]) == len(trans_a) + len(trans_b)
    assert "match_vs_mismatch" in result["group_comparisons"]

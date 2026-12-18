import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import numpy as np
import pandas as pd

from performance_alignment import build_self_alignment
from sound_metrics import articulation, timing

# 2026-12-18：使用者要求「指法小教練」(app.py，沒有綁定練習譜) 的節奏／奏法改用
# 「自己跟自己比」的替代算法，不要一律顯示「資料不足」——這裡測的是
# `build_self_alignment()`（`reference=None` 時的退路，`ref_time`/`ref_duration`
# 全部是 `None`）餵進 `timing()`/`articulation()` 之後，新算法會不會真的算出分數、
# 分數會不會隨著彈得越不穩定而單調下降（跟 `test_sound_metrics.py` 對「有參考」
# 版本的既有測試手法一致）。


def _self_timing_detail_df(n=40, ioi=0.4, onset_jitter_sigma=0.0, rng=None) -> pd.DataFrame:
    rng = rng or np.random.default_rng(0)
    rows = []
    onset = 0.0
    for i in range(n):
        actual_onset = max(0.0, onset + rng.normal(0, onset_jitter_sigma))
        rows.append({
            "hand": "Right", "onset": actual_onset, "midi_note": 60 + (i % 5),
            "real_finger": (i % 5) + 1, "velocity": 70.0,
            "key_offset": actual_onset + 0.3, "frame_offset": actual_onset + 0.3,
        })
        onset += ioi
    return pd.DataFrame(rows)


def _self_articulation_detail_df(n=40, ioi=0.3, gate_target=0.3, gate_noise_sigma=0.0, rng=None) -> pd.DataFrame:
    rng = rng or np.random.default_rng(0)
    onsets = [i * ioi for i in range(n)]
    rows = []
    for i in range(n):
        onset = onsets[i]
        if i < n - 1:
            next_ioi = onsets[i + 1] - onset
            gate = gate_target + rng.normal(0, gate_noise_sigma)
        else:
            next_ioi = ioi
            gate = gate_target
        key_offset = onset + gate * next_ioi
        rows.append({
            "hand": "Right", "onset": onset, "midi_note": 60 + (i % 5),
            "real_finger": (i % 5) + 1, "velocity": 70.0,
            "key_offset": key_offset, "frame_offset": key_offset,
        })
    return pd.DataFrame(rows)


def test_timing_self_referential_scores_without_reference():
    detail = _self_timing_detail_df(onset_jitter_sigma=0.0)
    alignment = build_self_alignment(detail)
    result = timing(alignment)
    assert result["score_0_100"] is not None
    assert result["score_0_100"] > 90
    assert "自己跟自己比" in result["notes_zh"][0]


def test_timing_self_referential_degrades_with_jitter():
    scores = []
    for sigma in (0.0, 0.02, 0.05, 0.10):
        detail = _self_timing_detail_df(onset_jitter_sigma=sigma, rng=np.random.default_rng(2))
        alignment = build_self_alignment(detail)
        scores.append(timing(alignment)["score_0_100"])
    assert all(s is not None for s in scores)
    for earlier, later in zip(scores, scores[1:]):
        assert later <= earlier + 1e-6


def test_articulation_self_referential_scores_without_reference():
    detail = _self_articulation_detail_df(gate_target=0.3, gate_noise_sigma=0.0)
    alignment = build_self_alignment(detail)
    result = articulation(alignment, pedal=[])
    assert result["score_0_100"] is not None
    assert result["score_0_100"] > 80
    assert result["raw"]["gate_corr"] is None
    assert result["raw"]["consistency_std"] is not None
    assert any("一致性" in note for note in result["notes_zh"])


def test_articulation_self_referential_degrades_with_inconsistent_gate():
    scores = []
    for sigma in (0.0, 0.1, 0.3, 0.5):
        detail = _self_articulation_detail_df(gate_target=0.3, gate_noise_sigma=sigma, rng=np.random.default_rng(3))
        alignment = build_self_alignment(detail)
        scores.append(articulation(alignment, pedal=[])["score_0_100"])
    assert all(s is not None for s in scores)
    for earlier, later in zip(scores, scores[1:]):
        assert later <= earlier + 1e-6

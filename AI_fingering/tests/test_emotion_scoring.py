import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import numpy as np
import pandas as pd
import pytest

from emotion_cue_profiles import CUE_NAMES
from emotion_scoring import (
    _signed_cue_vector,
    arousal_following_score,
    category_consistency_score,
    generate_advice,
    target_arousal_from_reference,
)

# 跟快樂的方向表完全一致（tempo_ratio 小=快，attack_sharpness>1=尖銳，其餘見
# emotion_cue_profiles 的「快樂」列：+1,+1,0,-1,+1,-1,+1）
_HAPPY_LIKE_ROW = {
    "tempo_ratio": 0.7, "level": 1.5, "level_var": 0.0,
    "legato": -0.3, "legato_var": 5.0, "timing_var": 5.0, "attack_sharpness": 1.5,
}
# 跟快樂完全相反（也就是跟悲傷一致）
_SAD_LIKE_ROW = {
    "tempo_ratio": 1.3, "level": -1.5, "level_var": 0.0,
    "legato": 0.3, "legato_var": 30.0, "timing_var": 30.0, "attack_sharpness": 0.5,
}


def _mk_cues(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["seg_start"] = range(len(df))
    df["seg_end"] = df["seg_start"] + 1
    return df


def test_signed_cue_vector_inverts_tempo_and_centers_attack_sharpness():
    cues = _mk_cues([{**_HAPPY_LIKE_ROW}])
    signed = _signed_cue_vector(cues)
    assert signed.loc[0, "tempo_ratio"] == pytest.approx(1 - 0.7)
    assert signed.loc[0, "attack_sharpness"] == pytest.approx(1.5 - 1)
    assert signed.loc[0, "level"] == pytest.approx(1.5)  # 不翻轉


def test_category_consistency_high_for_matching_profile():
    cues = _mk_cues([_HAPPY_LIKE_ROW] * 4)
    result = category_consistency_score(cues, "快樂")
    assert result["score_0_100"] > 80


def test_category_consistency_low_for_opposite_profile():
    cues = _mk_cues([_HAPPY_LIKE_ROW] * 4)
    result = category_consistency_score(cues, "悲傷")
    assert result["score_0_100"] < 20


def test_category_consistency_handles_unspecified_emotion():
    cues = _mk_cues([_HAPPY_LIKE_ROW] * 4)
    result = category_consistency_score(cues, "不指定")
    assert result["score_0_100"] is None
    assert result["n"] == 0


def test_category_consistency_too_few_segments_returns_none():
    cues = _mk_cues([_HAPPY_LIKE_ROW])
    result = category_consistency_score(cues, "快樂")
    assert result["score_0_100"] is None


def test_arousal_following_score_high_for_correlated_curves():
    perf = [0.1, 0.3, 0.5, 0.7, 0.9]
    target = [0.0, 0.2, 0.4, 0.6, 0.8]
    result = arousal_following_score(perf, target)
    assert result["score_0_100"] > 90
    assert any("參考用" in note for note in result["notes_zh"])


def test_arousal_following_score_low_for_inverted_curves():
    perf = [0.1, 0.3, 0.5, 0.7, 0.9]
    target = [0.9, 0.7, 0.5, 0.3, 0.1]
    result = arousal_following_score(perf, target)
    assert result["score_0_100"] < 10


def test_arousal_following_score_too_few_points_returns_none():
    result = arousal_following_score([0.1, 0.2], [0.1, 0.2])
    assert result["score_0_100"] is None


def test_arousal_following_score_truncates_mismatched_lengths():
    """使用者沒彈到參考最後幾個小節時，兩條曲線長度會不一樣——應該截到能對上
    的部分計分，不是直接報錯或回傳 None。"""
    perf = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95]  # 多一個片段
    target = [0.0, 0.2, 0.4, 0.6, 0.8]
    result = arousal_following_score(perf, target)
    assert result["n"] == 5
    assert result["score_0_100"] > 90


def test_target_arousal_from_reference_groups_by_measure():
    # 2 個小節，每小節 4 個音
    notes = [
        {"pitch": 60 + i, "time": float(beat), "duration": 0.9}
        for beat, i in zip(range(8), [0, 1, 2, 3] * 2)
    ]
    reference = {"right": notes, "left": []}
    result = target_arousal_from_reference(reference)
    assert len(result) == 2
    assert all(-1.0 <= v <= 1.0 for v in result)


def test_target_arousal_from_reference_empty_returns_empty_list():
    assert target_arousal_from_reference({"right": [], "left": []}) == []


def test_generate_advice_flags_the_most_mismatched_cues():
    cues = _mk_cues([_SAD_LIKE_ROW] * 4)  # 想表達快樂，但彈得像悲傷
    advice = generate_advice(cues, "快樂", top_n=3)
    assert len(advice) == 4  # 開頭一句 + 3 條建議
    assert "快樂" in advice[0]
    # 速度（想要快卻彈慢）跟力度（想要大聲卻彈小聲）都應該被點出來
    joined = " ".join(advice)
    assert "快" in joined or "大聲" in joined


def test_generate_advice_empty_for_unspecified_emotion():
    cues = _mk_cues([_HAPPY_LIKE_ROW] * 4)
    assert generate_advice(cues, "不指定") == []

import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import pandas as pd
import pytest

from expression_cues import extract_cues
from performance_alignment import align_performance_to_reference, build_self_alignment

SPQ = 0.5  # 跟 transcribe_notes.DEFAULT_SECONDS_PER_QUARTER 一致
NOTES_PER_MEASURE = 4
N_MEASURES = 5  # >=3 才會做 z-score 正規化（MIN_SEGMENTS_FOR_NORMALIZATION）


def _build_reference_and_detail():
    """5 個小節，每小節 4 個音（beat 0..3）。第 2 小節（index 1）刻意彈得快、大聲、
    圓滑、踩踏板；其餘小節正常速度、中等音量（加一點小抖動避免剛好是常數）、斷奏、
    不踩踏板——用來測每個線索是不是真的抓到這個對比。

    ⚠️ onset 用**累積**方式算（每個音的 IOI 乘上所屬小節的速度倍率，接在前一個音
    的 onset 後面），不是用 `ref_time * SPQ * factor` 各自獨立換算——後者在速度倍率
    不是 1 的小節會造成時間往回跳，跟前一個小節的音在時間上「撞在一起」，LCS 對齊
    會因為音高順序衝突而漏掉音符（這是這個測試檔案第一版寫法踩到的真實陷阱，不是
    `expression_cues.py` 的 bug，但值得記在這裡避免下次重踩）。
    """
    ref_notes = []
    detail_rows = []
    rng_jitter = [0.0, 1.5, -1.0, 0.8, -0.5, 1.2, -1.5, 0.3, -0.8, 1.0, 0.5, -1.2, 0.2, -0.3, 1.1, -0.9, 0.6, -0.6, 0.9, -0.4]
    beat = 0
    onset = 0.0
    prev_ref_time = None
    for m in range(N_MEASURES):
        fast = (m == 1)
        loud = (m == 1)
        legato = (m == 1)
        factor = 0.5 if fast else 1.0
        for i in range(NOTES_PER_MEASURE):
            pitch = 60 + i
            ref_time = float(beat)
            ref_duration = 0.9
            ref_notes.append({
                "pitch": pitch, "time": ref_time, "finger": (i % 5) + 1,
                "duration": ref_duration, "measure": m + 1, "beat": (beat % 4) + 1,
            })
            if prev_ref_time is not None:
                onset += (ref_time - prev_ref_time) * SPQ * factor
            prev_ref_time = ref_time
            velocity = (100.0 if loud else 50.0) + rng_jitter[beat % len(rng_jitter)]
            note_len = ref_duration * SPQ * (1.3 if legato else 0.3)
            detail_rows.append({
                "hand": "Right", "onset": onset, "midi_note": pitch, "real_finger": (i % 5) + 1,
                "velocity": velocity, "key_offset": onset + note_len, "frame_offset": onset + note_len,
            })
            beat += 1
    reference = {"right": ref_notes, "left": []}
    detail = pd.DataFrame(detail_rows)
    return reference, detail


def test_phrase_segmentation_produces_one_segment_per_measure():
    reference, detail = _build_reference_and_detail()
    alignment = align_performance_to_reference(detail, reference)
    cues = extract_cues(alignment, pedal=[], segment="phrase")
    assert len(cues) == N_MEASURES


def test_window_segmentation_used_without_reference():
    reference, detail = _build_reference_and_detail()
    alignment = build_self_alignment(detail)  # 沒有參考
    cues = extract_cues(alignment, pedal=[], segment="phrase", window_s=1.0)
    # 沒有 ref_time 時即使要求 "phrase" 也要退回 window 切法，不會是空的
    assert len(cues) > 0
    total_span = detail["onset"].max() - detail["onset"].min()
    assert len(cues) == pytest.approx(total_span / 1.0, abs=1)


def test_level_cue_flags_the_loud_measure():
    reference, detail = _build_reference_and_detail()
    alignment = align_performance_to_reference(detail, reference)
    cues = extract_cues(alignment, pedal=[], segment="phrase")
    loud_idx = 1  # 第 2 小節（index 1）刻意彈得大聲
    assert cues.loc[loud_idx, "level"] > 0
    other_levels = cues.loc[cues.index != loud_idx, "level"]
    assert (cues.loc[loud_idx, "level"] > other_levels).all()


def test_legato_cue_flags_the_legato_measure():
    reference, detail = _build_reference_and_detail()
    alignment = align_performance_to_reference(detail, reference)
    cues = extract_cues(alignment, pedal=[], segment="phrase")
    legato_idx = 1
    assert cues.loc[legato_idx, "legato"] > 0  # 圓滑：key_offset 蓋過下一個音 onset
    other = cues.loc[cues.index != legato_idx, "legato"]
    assert (other < 0).all()  # 其他小節刻意做成斷奏


def test_tempo_ratio_flags_the_fast_measure():
    reference, detail = _build_reference_and_detail()
    alignment = align_performance_to_reference(detail, reference)
    cues = extract_cues(alignment, pedal=[], segment="phrase")
    fast_idx = 1
    assert cues.loc[fast_idx, "tempo_ratio"] < 1.0  # 彈得比整首中位數快，比值小於 1
    other = cues.loc[cues.index != fast_idx, "tempo_ratio"]
    assert (cues.loc[fast_idx, "tempo_ratio"] < other).all()


def test_pedal_ratio_only_covers_flagged_segment():
    reference, detail = _build_reference_and_detail()
    alignment = align_performance_to_reference(detail, reference)
    cues = extract_cues(alignment, pedal=[], segment="phrase")
    seg1_start, seg1_end = cues.loc[1, "seg_start"], cues.loc[1, "seg_end"]
    pedal = [(seg1_start, seg1_end)]
    cues_with_pedal = extract_cues(alignment, pedal=pedal, segment="phrase")
    assert cues_with_pedal.loc[1, "pedal_ratio"] == pytest.approx(1.0, abs=0.01)
    assert cues_with_pedal.loc[0, "pedal_ratio"] == pytest.approx(0.0, abs=0.01)


def test_perf_arousal_higher_for_fast_loud_measure():
    reference, detail = _build_reference_and_detail()
    alignment = align_performance_to_reference(detail, reference)
    cues = extract_cues(alignment, pedal=[], segment="phrase")
    loud_fast_idx = 1
    other = cues.loc[cues.index != loud_fast_idx, "perf_arousal"]
    assert (cues.loc[loud_fast_idx, "perf_arousal"] > other).all()


def test_empty_alignment_returns_empty_dataframe():
    empty_alignment = {"pairs": pd.DataFrame(), "missed": pd.DataFrame(), "extra": pd.DataFrame(), "per_hand": {}}
    cues = extract_cues(empty_alignment, pedal=[])
    assert cues.empty


def test_too_few_segments_skips_normalization_gracefully():
    """只有 1、2 個片段時，z-score 正規化不可靠，相關欄位應該是 None，不是亂算一個數字。"""
    reference = {"right": [
        {"pitch": 60, "time": 0.0, "finger": 1, "duration": 0.9, "measure": 1, "beat": 1},
        {"pitch": 62, "time": 1.0, "finger": 2, "duration": 0.9, "measure": 1, "beat": 2},
    ], "left": []}
    detail = pd.DataFrame([
        {"hand": "Right", "onset": 0.0, "midi_note": 60, "real_finger": 1, "velocity": 60.0,
         "key_offset": 0.3, "frame_offset": 0.3},
        {"hand": "Right", "onset": 0.5, "midi_note": 62, "real_finger": 2, "velocity": 70.0,
         "key_offset": 0.8, "frame_offset": 0.8},
    ])
    alignment = align_performance_to_reference(detail, reference)
    cues = extract_cues(alignment, pedal=[], segment="phrase")
    assert len(cues) == 1  # 兩個音都在同一個小節
    assert cues.loc[0, "level"] is None


def test_perf_energy_combines_level_and_speed():
    from expression_cues import _energy_from_level_and_speed

    level = pd.Series([50.0, 80.0, 60.0])
    speed = pd.Series([1.0, 2.0, None])
    energy = _energy_from_level_and_speed(level, speed)
    assert energy.idxmax() == 1  # 最大聲又最快的片段能量最高
    assert energy.between(-1, 1).all()
    assert _energy_from_level_and_speed(pd.Series([50.0]), pd.Series([1.0])).isna().all()


def test_perf_energy_higher_for_fast_loud_measure():
    reference, detail = _build_reference_and_detail()
    cues = extract_cues(align_performance_to_reference(detail, reference), pedal=[], segment="phrase")
    loud_fast_idx = 1
    other = cues.loc[cues.index != loud_fast_idx, "perf_energy"]
    assert (cues.loc[loud_fast_idx, "perf_energy"] > other).all()

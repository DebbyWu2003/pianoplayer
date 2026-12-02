import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import numpy as np
import pandas as pd
import pytest

from performance_alignment import align_performance_to_reference, build_self_alignment
from sound_metrics import articulation, dynamics, note_accuracy, sound_summary, timing

SPQ = 0.5  # 跟 transcribe_notes.DEFAULT_SECONDS_PER_QUARTER 一致，把拍數換算成秒數

# 三個「音群」各 12 個音、時值不同（模擬不同段落），音群內部音量幾乎不變，但音群之間
# 音量差很多——這樣同時有「音群內部均勻」（evenness 高分）跟「整首有強弱對比」（range
# 高分）兩個條件，比起全曲恆定音量更能代表一個「彈得好」的例子。
_RUN_SPECS = [
    {"duration": 1.0, "base_velocity": 50, "pitch_start": 60, "artic_frac": 0.9},  # 接近圓滑
    {"duration": 0.5, "base_velocity": 90, "pitch_start": 67, "artic_frac": 0.5},  # 中等
    {"duration": 1.0, "base_velocity": 65, "pitch_start": 72, "artic_frac": 0.2},  # 偏斷奏
]
# `artic_frac` 刻意跨音群變化（不是每群都用同一個比例），這樣參考端的 gate ratio 才會
# 有變化可以跟演奏端比較相關性——如果三群都用同一個比例，ref_gate 永遠是常數，
# Spearman 相關性沒有意義（分母、分子的變異數都是 0）。
RUN_LEN = 12


def _build_reference() -> dict:
    notes = []
    t = 0.0
    for run in _RUN_SPECS:
        for i in range(RUN_LEN):
            notes.append({
                "pitch": run["pitch_start"] + (i % 3),
                "time": t,
                "finger": (i % 5) + 1,
                "duration": run["duration"] * run["artic_frac"],
                "measure": int(t // 4) + 1,
                "beat": (t % 4) + 1,
            })
            t += run["duration"]
    return {"right": notes, "left": []}


def _perfect_detail_df(reference: dict, *, onset_jitter_sigma=0.0, velocity_jitter_sigma=0.0, rng=None) -> pd.DataFrame:
    rng = rng or np.random.default_rng(0)
    rows = []
    run_idx = 0
    count_in_run = 0
    for n in reference["right"]:
        spec = _RUN_SPECS[run_idx]
        base_vel = spec["base_velocity"]
        onset = n["time"] * SPQ + rng.normal(0, onset_jitter_sigma)
        velocity = float(np.clip(base_vel + rng.normal(0, velocity_jitter_sigma), 1, 127))
        # 直接用參考的 duration（已經是 SPQ 換算前的拍數）乘上 SPQ 還原成秒數，
        # gate ratio 的分子分母同時縮放 SPQ 倍，比例跟參考端完全一致（「完美演奏」）。
        key_offset = onset + n["duration"] * SPQ
        rows.append({
            "hand": "Right", "onset": onset, "midi_note": n["pitch"],
            "real_finger": n["finger"], "velocity": velocity,
            "key_offset": key_offset, "frame_offset": key_offset,
        })
        count_in_run += 1
        if count_in_run == RUN_LEN:
            run_idx += 1
            count_in_run = 0
    return pd.DataFrame(rows)


def _run_all_metrics(detail_df: pd.DataFrame, reference: dict) -> dict:
    alignment = align_performance_to_reference(detail_df, reference)
    acc = note_accuracy(alignment)
    tim = timing(alignment)
    dyn = dynamics(alignment, reference)
    art = articulation(alignment, pedal=[])
    return {"acc": acc, "timing": tim, "dynamics": dyn, "articulation": art,
            "summary": sound_summary(acc, tim, dyn, art)}


def test_perfect_performance_scores_high():
    reference = _build_reference()
    detail = _perfect_detail_df(reference)
    result = _run_all_metrics(detail, reference)

    assert result["acc"]["score_0_100"] == pytest.approx(100.0, abs=0.01)
    assert result["timing"]["score_0_100"] > 95
    assert result["dynamics"]["score_0_100"] > 70
    assert result["articulation"]["score_0_100"] is not None
    assert result["articulation"]["score_0_100"] > 80
    assert result["summary"]["overall"] > 80


def test_timing_score_monotonically_decreases_with_onset_jitter():
    reference = _build_reference()
    scores = []
    for sigma in (0.0, 0.01, 0.03, 0.06, 0.10):
        detail = _perfect_detail_df(reference, onset_jitter_sigma=sigma, rng=np.random.default_rng(1))
        result = _run_all_metrics(detail, reference)
        scores.append(result["timing"]["score_0_100"])
    assert all(s is not None for s in scores)
    for a, b in zip(scores, scores[1:]):
        assert b <= a + 1e-6  # 容忍浮點誤差，整體趨勢要非遞增

    # 時間抖動不應該明顯拖垮音符正確性（沒有漏音/錯音，只是時間不準）
    detail_bad = _perfect_detail_df(reference, onset_jitter_sigma=0.10, rng=np.random.default_rng(1))
    acc_bad = _run_all_metrics(detail_bad, reference)["acc"]["score_0_100"]
    assert acc_bad == pytest.approx(100.0, abs=0.01)


def test_dynamics_evenness_score_monotonically_decreases_with_velocity_jitter():
    reference = _build_reference()
    scores = []
    for sigma in (0.0, 3.0, 8.0, 15.0, 25.0):
        detail = _perfect_detail_df(reference, velocity_jitter_sigma=sigma, rng=np.random.default_rng(2))
        result = _run_all_metrics(detail, reference)
        scores.append(result["dynamics"]["raw"]["evenness_std"])
    # evenness_std（力度不均勻的原始指標）應該隨 jitter 增加而單調上升
    for a, b in zip(scores, scores[1:]):
        assert b >= a - 1e-6

    dyn_scores = []
    for sigma in (0.0, 3.0, 8.0, 15.0, 25.0):
        detail = _perfect_detail_df(reference, velocity_jitter_sigma=sigma, rng=np.random.default_rng(2))
        result = _run_all_metrics(detail, reference)
        dyn_scores.append(result["dynamics"]["score_0_100"])
    for a, b in zip(dyn_scores, dyn_scores[1:]):
        assert b <= a + 1e-6


def test_note_accuracy_decreases_with_missing_and_wrong_notes():
    reference = _build_reference()
    detail_perfect = _perfect_detail_df(reference)

    # 拿掉越來越多音（模擬漏彈），F1 應該單調下降
    scores = []
    for n_drop in (0, 3, 6, 10, 15):
        detail = detail_perfect.iloc[n_drop:].reset_index(drop=True)
        result = _run_all_metrics(detail, reference)
        scores.append(result["acc"]["score_0_100"])
    for a, b in zip(scores, scores[1:]):
        assert b <= a + 1e-6
    assert scores[0] == pytest.approx(100.0, abs=0.01)
    assert scores[-1] < scores[0]


def test_note_accuracy_insufficient_data_returns_none_not_zero():
    reference = _build_reference()
    empty_detail = pd.DataFrame(columns=["hand", "onset", "midi_note", "real_finger", "velocity", "key_offset", "frame_offset"])
    alignment = align_performance_to_reference(empty_detail, reference)
    result = note_accuracy(alignment)
    # 參考有音符、使用者完全沒彈到任何音 -> precision/recall 都算得出來（0），不是 None
    assert result["score_0_100"] == 0.0

    # 兩邊都完全沒有音符資料才是真的「無法評分」
    empty_alignment = {"pairs": pd.DataFrame(), "missed": pd.DataFrame(), "extra": pd.DataFrame(), "per_hand": {}}
    result_none = note_accuracy(empty_alignment)
    assert result_none["score_0_100"] is None


def test_sound_summary_excludes_none_subscores_and_renormalizes():
    acc = {"score_0_100": 80.0, "notes_zh": ["a"]}
    tim = {"score_0_100": None, "notes_zh": ["節奏不計分"]}
    dyn = {"score_0_100": 60.0, "notes_zh": ["c"]}
    art = {"score_0_100": 40.0, "notes_zh": ["d"]}
    result = sound_summary(acc, tim, dyn, art)
    # 權重：note_accuracy 0.35 + dynamics 0.20 + articulation 0.15（timing 排除後重新正規化）
    expected = (0.35 * 80.0 + 0.20 * 60.0 + 0.15 * 40.0) / (0.35 + 0.20 + 0.15)
    assert result["overall"] == pytest.approx(expected)
    assert result["sub"]["timing"] is None
    assert len(result["advice_zh"]) <= 5


def test_dynamics_and_articulation_do_not_crash_without_reference():
    """Phase A5 真實資料端到端測試抓到的迴歸：`pipeline.analyze(sound_analysis=True,
    reference=None)` 時用 `build_self_alignment()`（`ref_time`/`ref_duration` 全部是
    `None`）餵給 `articulation()`，`curr["ref_time"] - prev["ref_time"]` 會變成
    `None - None` 直接噴 TypeError，不是優雅地退回 `ref_gate=None`。這裡鎖住修正後的
    行為：沒有參考時 `dynamics()`/`articulation()` 都要能跑完，只是跟參考比較的那部分
    (`gate_corr`) 是 `None`。
    """
    reference = _build_reference()
    detail = _perfect_detail_df(reference)
    alignment = build_self_alignment(detail)

    dyn = dynamics(alignment, {})
    art = articulation(alignment, pedal=[])

    assert dyn["score_0_100"] is not None  # 平均度/力度幅度不需要參考，應該還是能評分
    assert art["raw"]["gate_corr"] is None  # 沒有參考可以比，相關性沒有意義
    assert art["raw"]["mean_gate"] is not None  # 但描述性的 gate 統計應該還是有算出來


def test_sounding_gate_uses_pedal_extended_duration():
    """含踏板版 gate：手指斷奏放鍵、但踏板延長聲音時，sounding gate 要變成重疊（> 0），
    手指版維持空隙（< 0）。沒有 `perf_duration` 的音退回 `key_offset`。"""
    from sound_metrics import compute_gate_ratios

    pairs = pd.DataFrame({
        "hand": ["Right"] * 3,
        "perf_onset": [0.0, 1.0, 2.0],
        "key_offset": [0.5, 1.5, 2.5],          # 手指都只按一半（斷奏）
        "perf_duration": [1.2, None, 0.5],      # 第一個音被踏板延到 1.2 秒；第二個沒有資料
        "ref_time": [None] * 3, "ref_duration": [None] * 3,
    })
    finger = compute_gate_ratios(pairs)["gate"].tolist()
    sounding = compute_gate_ratios(pairs, sounding=True)["gate"].tolist()
    assert finger == pytest.approx([-0.5, -0.5])
    assert sounding == pytest.approx([0.2, -0.5])


def test_articulation_reports_sounding_without_changing_score():
    reference = _build_reference()
    detail = _perfect_detail_df(reference)
    art = articulation(align_performance_to_reference(detail, reference), pedal=[])
    # 沒有踏板時兩個版本一樣，分數仍只看手指版
    assert art["raw"]["mean_gate_sounding"] == pytest.approx(art["raw"]["mean_gate"])
    assert art["raw"]["legato_fraction_sounding"] == pytest.approx(art["raw"]["legato_fraction"])
    assert art["score_0_100"] > 80


def test_gate_ratios_treat_near_simultaneous_notes_as_one_chord():
    """和弦（起音相差幾毫秒）不能被當成相鄰兩音：舊寫法 IOI≈0.005 會讓 gate 爆到上百。
    兩個三音和弦（第二個音晚 5、10 ms）→ 只有一個轉移，前一組結束取中位數。"""
    from sound_metrics import compute_gate_ratios

    pairs = pd.DataFrame({
        "hand": ["Right"] * 6,
        "perf_onset": [0.0, 0.005, 0.010, 1.0, 1.005, 1.010],
        "key_offset": [0.4, 0.5, 0.9, 1.5, 1.5, 1.5],   # 第一組中位數 0.5
        "perf_duration": [None] * 6,
        "ref_time": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        "ref_duration": [0.5, 0.5, 0.5, 1.0, 1.0, 1.0],
    })
    gates = compute_gate_ratios(pairs)
    assert len(gates) == 1
    assert gates["gate"].iloc[0] == pytest.approx((0.5 - 1.0) / 1.0)
    assert gates["ref_gate"].iloc[0] == pytest.approx(-0.5)
    assert gates["onset"].iloc[0] == pytest.approx(1.0)


def test_slow_arpeggio_is_not_chained_into_one_chord():
    """每個音間隔 20 ms 的琶音：以組內第一個音為基準，不會一路串成同一組。"""
    from sound_metrics import compute_gate_ratios

    onsets = [0.0, 0.02, 0.04, 0.06]
    pairs = pd.DataFrame({
        "hand": ["Right"] * 4, "perf_onset": onsets, "key_offset": [t + 0.5 for t in onsets],
        "perf_duration": [None] * 4, "ref_time": [None] * 4, "ref_duration": [None] * 4,
    })
    assert len(compute_gate_ratios(pairs)) == 1  # 兩組：{0, 0.02}、{0.04, 0.06}


def test_half_pedal_curve_extends_sounding_and_reports_depth():
    """2026-12-02：給 `pedal_curve` 時，CC64 只踩一半（≥32）也算聲音延續；
    踏板平均深度依時間加權。手指版 gate 與分數不受影響。"""
    from sound_metrics import _pedal_depth_mean

    pairs = pd.DataFrame({
        "hand": ["Right"] * 3,
        "perf_onset": [0.0, 1.0, 2.0],
        "key_offset": [0.5, 1.5, 2.5],      # 手指都斷奏
        "perf_duration": [0.5, 0.5, 0.5],
        "pitch": [60, 62, 64], "velocity": [60, 60, 60],
        "ref_time": [None] * 3, "ref_duration": [None] * 3,
    })
    curve = [(0.2, 40), (1.2, 0)]  # 0.2～1.2 秒半踏板：第一個音延到 1.2 秒
    art = articulation({"pairs": pairs}, pedal=[], pedal_curve=curve)
    assert art["raw"]["legato_fraction_sounding"] == pytest.approx(0.5)
    assert art["raw"]["legato_fraction"] == pytest.approx(0.0)
    assert art["raw"]["pedal_depth_mean"] == pytest.approx(40 / 127 * 1.0 / 2.5)
    assert _pedal_depth_mean([], 0.0, 1.0) == 0.0  # 整段沒踩記 0，不是空值

    no_curve = articulation({"pairs": pairs}, pedal=[])
    assert no_curve["raw"]["pedal_depth_mean"] is None
    assert no_curve["raw"]["legato_fraction_sounding"] == pytest.approx(0.0)


def test_pedal_curve_baseline_is_removed():
    """A6-4：PianoVAM 踏板沒踩時數值約 43～60。扣掉基準後，沒踩的時段不能被當成半踏板。
    基準為 0（PercePiano／ASAP）或整段都是 127 時不換算。"""
    from sound_metrics import normalize_pedal_curve

    assert normalize_pedal_curve([(0.0, 0), (1.0, 100)]) == [(0.0, 0), (1.0, 100)]
    assert normalize_pedal_curve([(0.0, 127), (1.0, 127)]) == [(0.0, 127), (1.0, 127)]
    assert normalize_pedal_curve([(0.0, 60), (1.0, 127), (2.0, 60)]) == [(0.0, 0), (1.0, 127), (2.0, 0)]

    pairs = pd.DataFrame({
        "hand": ["Right"] * 3, "perf_onset": [0.0, 1.0, 2.0], "key_offset": [0.5, 1.5, 2.5],
        "perf_duration": [0.5, 0.5, 0.5], "pitch": [60, 62, 64], "velocity": [60, 60, 60],
        "ref_time": [None] * 3, "ref_duration": [None] * 3,
    })
    resting = [(0.0, 60), (2.6, 60)]  # 整段只有沒踩時的基準值 60
    art = articulation({"pairs": pairs}, pedal=[], pedal_curve=resting)
    assert art["raw"]["legato_fraction_sounding"] == pytest.approx(0.0)

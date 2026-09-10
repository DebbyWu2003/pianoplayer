"""表情感知指法解碼：從 PIG 原始音符資料估計逐音局部 arousal，並提供一個
會依 arousal 動態縮放 SOFT 規則懲罰的 Viterbi 混合解碼變體。

只讀取/呼叫 pig_pipeline.py、expression_analysis.py、midi_expression_features.py
既有的函式，不修改這三個檔案任何一行。

背景：expression_analysis.py 的 valence/arousal 公式是為「有小節/調性/速度標記的
MusicXML」設計的；PIG 指法資料集只有逐音的 onset/offset/velocity/音高，沒有小節、
調性、速度標記。本模組把 arousal 公式（VGMIDI 驗證過方向性的部分）改成逐音局部
估計，且刻意排除 valence（VGMIDI 驗證證明「大調=正向」假設不成立，即使已知調性
仍無相關，見 docs/expressive_decode_report.md）與 density（PIG 無小節結構，逐小節密度
在此不適用）。
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from expression_analysis import _dynamics_to_signal, _tempo_to_arousal
from midi_expression_features import _STACCATO_GATE_RATIO, _velocity_to_dynamics_level
from pig_pipeline import (
    NEG_INF,
    HybridDecodeConfig,
    NoteEvent,
    RuleSeverity,
    _annotate_chords,
    direction_bucket,
    hand_size_factor,
    parse_pig_txt,
    transition_rule_severity,
)

# 逐音局部 arousal 的四個成分權重，比例沿用 expression_analysis.py 的
# W_TEMPO_AROUSAL/W_DYNAMICS_AROUSAL/W_INTERVAL_AROUSAL/W_STACCATO_AROUSAL
# （0.35/0.20/0.10/0.10），扣掉不適用的 W_DENSITY_AROUSAL 後重新正規化至總和 1。
_RAW_WEIGHTS = {"tempo": 0.35, "dynamics": 0.20, "interval": 0.10, "staccato": 0.10}
_WEIGHT_SUM = sum(_RAW_WEIGHTS.values())
W_TEMPO = _RAW_WEIGHTS["tempo"] / _WEIGHT_SUM
W_DYNAMICS = _RAW_WEIGHTS["dynamics"] / _WEIGHT_SUM
W_INTERVAL = _RAW_WEIGHTS["interval"] / _WEIGHT_SUM
W_STACCATO = _RAW_WEIGHTS["staccato"] / _WEIGHT_SUM

MIN_IOI_SECONDS = 0.05  # 避免同時起奏（IOI=0）時除以零，夾在一個很快但有限的速度


def compute_local_arousal(df_hand: pd.DataFrame) -> np.ndarray:
    """對已跑過 _annotate_chords 的單手 DataFrame，逐音估計局部 arousal（[-1,1]）。

    需要欄位：onset_time, offset_time, onset_vel, temp_midi。
    """
    n = len(df_hand)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    onsets = df_hand["onset_time"].to_numpy(dtype=np.float64)
    offsets = df_hand["offset_time"].to_numpy(dtype=np.float64)
    velocities = df_hand["onset_vel"].to_numpy(dtype=np.float64)
    pitches = df_hand["temp_midi"].to_numpy(dtype=np.float64)

    ioi = np.diff(onsets, prepend=onsets[0])
    ioi = np.maximum(ioi, MIN_IOI_SECONDS)
    local_bpm = 60.0 / ioi
    tempo_signal = np.array([_tempo_to_arousal(bpm) for bpm in local_bpm])
    # 第一個音沒有前一個音可比較實際 IOI，prepend 造成的 0 會被夾成極端高速的假訊號。
    # 改用第二個音的tempo訊號，因為第一個音是樂曲開始，應該用樂曲後續的速度。
    if len(tempo_signal) > 1:
        tempo_signal[0] = tempo_signal[1]

    dynamics_level = np.array([_velocity_to_dynamics_level(v) for v in velocities])
    dynamics_signal = np.array([_dynamics_to_signal(level) for level in dynamics_level])

    intervals = np.abs(np.diff(pitches, prepend=pitches[0]))
    interval_signal = np.clip(intervals / 12.0, 0.0, 1.0)

    next_onset = np.roll(onsets, -1)
    next_onset[-1] = offsets[-1]
    gap = np.maximum(next_onset - onsets, 1e-6)
    duration = np.maximum(offsets - onsets, 0.0)
    gate_ratio = duration / gap
    staccato_signal = np.where(gate_ratio < _STACCATO_GATE_RATIO, 1.0, -1.0)

    arousal = (
        W_TEMPO * tempo_signal
        + W_DYNAMICS * dynamics_signal
        + W_INTERVAL * interval_signal
        + W_STACCATO * staccato_signal
    )
    return np.clip(arousal, -1.0, 1.0)


def compute_local_arousal_for_piece(file_path: str, hand_channel: int) -> np.ndarray:
    """對單一 PIG 檔案的其中一手，回傳跟 pig_pipeline.build_piece_sequence 產出的
    PieceData.events 逐一對齊的局部 arousal 陣列（套用同樣的 valid_mask 篩選邏輯，
    確保跟該曲目的 PieceData.y / events 順序、長度一致）。
    """
    df = parse_pig_txt(file_path)
    if df is None:
        return np.empty(0, dtype=np.float64)

    df_hand = df[df["channel"] == hand_channel].copy()
    if len(df_hand) < 2:
        return np.empty(0, dtype=np.float64)

    df_hand = _annotate_chords(df_hand)
    # 先在「濾掉無效指法之前」的完整序列上算 arousal（IOI/音程要看真實相鄰音，
    # 濾掉音符會讓後面的音誤跟更遠的音比較，見 pig_pipeline.build_note_features
    # 的做法：一律先算完特徵，濾掉的動作放在最後只套用在結果陣列上）。
    arousal = compute_local_arousal(df_hand)

    labels = df_hand["finger_number"].abs().to_numpy() - 1
    valid_mask = (labels >= 0) & (labels <= 4)
    if not valid_mask.all():
        arousal = arousal[valid_mask]

    return arousal


def viterbi_hybrid_decode_expressive(
    emission_probs: np.ndarray,
    events: list[NoteEvent],
    local_arousal: np.ndarray,
    *,
    hand_side: Literal["right", "left"],
    decode_config: HybridDecodeConfig,
    arousal_sensitivity: float = 0.0,
    transition_log_prior: np.ndarray | None = None,
) -> np.ndarray:
    """跟 pig_pipeline.viterbi_hybrid_decode 相同的 Viterbi 解碼，差異只在：
    SOFT 規則的懲罰強度會依每個音的局部 arousal 動態縮放
    （scale = clip(1 - arousal_sensitivity * local_arousal[t], 0, 1)）。
    HARD 規則永遠完全禁止，不受 arousal 影響。arousal_sensitivity=0 時的行為
    與呼叫 pig_pipeline.viterbi_hybrid_decode(..., decode_config=decode_config,
    transition_log_prior=transition_log_prior) 完全相同。
    """
    if len(events) == 0:
        return np.empty((0,), dtype=np.int64)
    if len(events) == 1:
        return np.array([int(np.argmax(emission_probs[0]))], dtype=np.int64)
    if len(local_arousal) != len(events):
        raise ValueError(
            f"local_arousal 長度（{len(local_arousal)}）必須跟 events 長度（{len(events)}）一致"
        )

    hf = hand_size_factor(decode_config.hand_size)
    log_emit = np.log(np.clip(emission_probs, 1e-9, 1.0))
    n_states = 5
    use_prior = transition_log_prior is not None and decode_config.transition_weight != 0.0

    dp = log_emit[0].copy()
    back = np.zeros((len(events), n_states), dtype=np.int64)

    for t in range(1, len(events)):
        new_dp = np.full(n_states, NEG_INF, dtype=np.float64)
        na = events[t - 1]
        nb = events[t]
        bucket = direction_bucket(na, nb) if use_prior else 0
        arousal_scale = float(np.clip(1.0 - arousal_sensitivity * local_arousal[t], 0.0, 1.0))

        for fb in range(n_states):
            best_score = NEG_INF
            best_fa = 0
            for fa in range(n_states):
                severity = transition_rule_severity(fa + 1, fb + 1, na, nb, hf, hand_side)
                penalty = decode_config.resolve_penalty(severity)
                if severity == RuleSeverity.SOFT and penalty > NEG_INF / 2:
                    penalty = penalty * arousal_scale
                if penalty <= NEG_INF / 2:
                    score = NEG_INF
                else:
                    score = dp[fa] + penalty + log_emit[t, fb]
                    if use_prior:
                        score += decode_config.transition_weight * transition_log_prior[bucket, fa, fb]
                if score > best_score:
                    best_score = score
                    best_fa = fa
            new_dp[fb] = best_score
            back[t, fb] = best_fa
        dp = new_dp

    path = np.zeros(len(events), dtype=np.int64)
    path[-1] = int(np.argmax(dp))
    for t in range(len(events) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path

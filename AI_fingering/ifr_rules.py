"""IFR（incapable-performing fingering rate）規則的獨立實作。

依據論文 Guan & Zhao, *Estimation of Playable Piano Fingering by Pitch-difference
Fingering Matching Model*（EURASIP J. Audio Speech Music Process., 2022 /
arXiv:2108.09058）第 3.4 節 Table 1 與第 4.2.2 節 IFR 公式（(22)(23)）的內容重建。

完全獨立於 `pig_pipeline.py` 之外（只讀取其型別/工具函式，不修改、不覆寫任何既有
邏輯），供 `bilstm_ifr_clean.py`（Task 1：用 IFR 規則清洗 PIG 訓練資料）與
`bilstm_ifr_hybrid.py`（Task 2：把 Viterbi 混合解碼裡 PianoPlayer 的物理規則換成
論文的 IFR 規則）共用，確保不影響現有 bilstm_new.py / bilstm_hybrid_only.py 等既有
實驗管線的行為。

## Table 1 重建說明

論文原文 Table 1 標題為「Possible(✓) and impossible(✗) finger transition for
Left-hand ascending scale/right-hand descending scale without hand movement」，
是一個 5x5 表格（列 f(t-1)、欄 f(t)），並附帶文字說明：「Take the right hand as an
example, when the scale is descending, the transition from finger 2, 3, or 4 to
finger 1 is possible, and from finger 2 to finger 3 is impossible without hand
movement.」

PDF 抽字後表格符號本身無法直接複製，但文字說明 + 表格中「✗」符號的欄位分佈
（逐列核對：第1列僅第5欄有✗、第2列第3~5欄有✗、第3列第4~5欄有✗、第4列僅第5欄
有✗、第5列無✗）唯一對應到以下規則，且與文字說明完全吻合：

    f(t-1)→f(t) 不可能 (✗)，若且唯若：
        f(t) > f(t-1)，且非「f(t-1)=1（拇指）且 f(t) ∈ {2,3,4}」（拇指下穿仍允許）

即：TABLE1_IMPOSSIBLE = {(1,5), (2,3), (2,4), (2,5), (3,4), (3,5), (4,5)}

論文原文：「The left-hand descending scale and the right-hand ascending scale are
diagonally mirror-symmetrical with Table 1.」，即另一方向的不可能組合為 Table 1
的轉置：

    MIRROR_IMPOSSIBLE = {(5,1), (3,2), (4,2), (5,2), (4,3), (5,3), (5,4)}

## 八度內換手例外

論文原文（3.4 節，緊接 Table 1 之後）：「In the ground truth of left fingering,
there is a 5th finger to 1st finger hand movement within an octave, so prior
knowledge does not restrict this fingering conversion.」——左手真實標註中存在
合理的「5指→1指、一個八度內」換手動作，這條無換手前提的規則對此組合放行。
本模組以 `_LH_EXCEPTION = (5, 1)` 對左手做同樣的例外處理，是本模組對 Table 1
唯一的例外，其餘完全依表格與方向鏡射邏輯實作。

## 適用範圍

Table 1 明文只處理「單音、無換手」（monophonic note pair without hand movement）
且論文以 |pitch-difference| < 12（一個八度）作為「無換手」的判定界線（見公式 23
的條件式 `-12 < d(t) < 12`）；同音重複（d(t)=0）與一個八度以上的跳進不在此規則
的規範範圍內，一律視為不違規。和弦（多音同時）不在論文 Table 1 討論範圍，本模組
不處理和弦，需要處理和弦的呼叫端（見 `ifr_transition_rule_severity`）維持原有
PianoPlayer 和弦規則不變。
"""

from __future__ import annotations

from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

from pig_pipeline import (
    CHORD_STRETCH_THRESHOLDS,
    NEG_INF,
    HybridDecodeConfig,
    NoteEvent,
    PieceData,
    RuleSeverity,
    direction_bucket,
    general_match_rate,
    hand_size_factor,
)

# ---------------------------------------------------------------------------
# Table 1 及其方向鏡射
# ---------------------------------------------------------------------------

TABLE1_IMPOSSIBLE: frozenset[tuple[int, int]] = frozenset(
    {(1, 5), (2, 3), (2, 4), (2, 5), (3, 4), (3, 5), (4, 5)}
)
MIRROR_IMPOSSIBLE: frozenset[tuple[int, int]] = frozenset(
    {(b, a) for (a, b) in TABLE1_IMPOSSIBLE}
)

_LH_EXCEPTION = (5, 1)


def ifr_transition_impossible(
    fa: int, fb: int, pitch_diff_semitones: float, hand_side: Literal["right", "left"]
) -> bool:
    """依論文 Table 1（含方向鏡射與左手八度內換手例外）判斷 fa→fb 是否不可能。

    fa/fb 為 1-5 的指法編號（前一音／目前音）；pitch_diff_semitones 為
    當前音減前一音的 MIDI 半音差（非鍵盤水平位置差，與論文 pitch-difference
    定義一致）。只適用於單音相鄰音對；同音重複或 >=1 個八度的跳進一律回傳 False。
    """
    if pitch_diff_semitones == 0 or abs(pitch_diff_semitones) >= 12:
        return False

    descending = pitch_diff_semitones < 0
    if hand_side == "right":
        table = TABLE1_IMPOSSIBLE if descending else MIRROR_IMPOSSIBLE
    else:
        table = MIRROR_IMPOSSIBLE if descending else TABLE1_IMPOSSIBLE

    if hand_side == "left" and (fa, fb) == _LH_EXCEPTION:
        return False

    return (fa, fb) in table


def ifr_transition_rule_severity(
    fa: int,
    fb: int,
    na: NoteEvent,
    nb: NoteEvent,
    hf: float,
    hand_side: Literal["right", "left"],
) -> RuleSeverity:
    """`pig_pipeline.transition_rule_severity` 的 IFR 版本，供 Viterbi 混合解碼使用。

    與原版的差異只在單音（非和弦）相鄰音對的判斷：原版用 PianoPlayer 的鍵盤水平
    位置交叉規則（HARD）外加三條經驗 SOFT 規則（同指快速換鍵、拇指黑鍵相關）；
    這裡改成論文 Table 1 的手指轉移規則（HARD，只有一種），且不套用那三條
    PianoPlayer 自己的 SOFT 經驗規則——它們是 PianoPlayer 的補充規則、不屬於論文
    IFR/Table 1 的內容，全部保留會讓「PianoPlayer 規則 vs IFR 規則」的比較失焦。
    和弦規則完全比照原版不變（論文 Table 1 未處理和弦）。
    """
    if not na.is_chord and not nb.is_chord:
        pitch_diff = nb.midi - na.midi
        if ifr_transition_impossible(fa, fb, pitch_diff, hand_side):
            return RuleSeverity.HARD
        return RuleSeverity.NONE

    if na.is_chord and nb.is_chord and na.chord_id == nb.chord_id:
        if fa == fb:
            return RuleSeverity.HARD

        xba = nb.key_x - na.key_x
        axba = abs(xba) * hf / 0.8
        if fa < fb and hand_side == "left":
            return RuleSeverity.SOFT
        if fa > fb and hand_side == "right":
            return RuleSeverity.SOFT

        pair = (min(fa, fb), max(fa, fb))
        threshold = CHORD_STRETCH_THRESHOLDS.get(pair)
        if threshold is not None and axba > threshold:
            return RuleSeverity.SOFT

    return RuleSeverity.NONE


# ---------------------------------------------------------------------------
# Viterbi 混合解碼／評估（沿用 pig_pipeline 的資料結構與 HybridDecodeConfig，
# 只把內部呼叫的規則函式換成 ifr_transition_rule_severity）
# ---------------------------------------------------------------------------


def ifr_viterbi_hybrid_decode(
    emission_probs: np.ndarray,
    events: list[NoteEvent],
    *,
    hand_side: Literal["right", "left"],
    decode_config: HybridDecodeConfig,
    transition_log_prior: np.ndarray | None = None,
) -> np.ndarray:
    """`pig_pipeline.viterbi_hybrid_decode` 的 IFR 版本。"""
    if len(events) == 0:
        return np.empty((0,), dtype=np.int64)
    if len(events) == 1:
        return np.array([int(np.argmax(emission_probs[0]))], dtype=np.int64)

    config = decode_config
    hf = hand_size_factor(config.hand_size)
    log_emit = np.log(np.clip(emission_probs, 1e-9, 1.0))
    n_states = 5
    use_prior = transition_log_prior is not None and config.transition_weight != 0.0

    dp = log_emit[0].copy()
    back = np.zeros((len(events), n_states), dtype=np.int64)

    for t in range(1, len(events)):
        new_dp = np.full(n_states, NEG_INF, dtype=np.float64)
        na = events[t - 1]
        nb = events[t]
        bucket = direction_bucket(na, nb) if use_prior else 0
        for fb in range(n_states):
            best_score = NEG_INF
            best_fa = 0
            for fa in range(n_states):
                severity = ifr_transition_rule_severity(fa + 1, fb + 1, na, nb, hf, hand_side)
                penalty = config.resolve_penalty(severity)
                if penalty <= NEG_INF / 2:
                    score = NEG_INF
                else:
                    score = dp[fa] + penalty + log_emit[t, fb]
                    if use_prior:
                        score += config.transition_weight * transition_log_prior[bucket, fa, fb]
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


def ifr_count_constraint_violations(
    fingering: np.ndarray,
    events: list[NoteEvent],
    *,
    hand_side: Literal["right", "left"],
    hand_size: str = "M",
    severity: Literal["any", "hard", "soft"] = "any",
) -> int:
    """`pig_pipeline.count_constraint_violations` 的 IFR 版本。"""
    if len(fingering) < 2:
        return 0
    hf = hand_size_factor(hand_size)
    violations = 0
    for t in range(1, len(fingering)):
        fa = int(fingering[t - 1]) + 1
        fb = int(fingering[t]) + 1
        sev = ifr_transition_rule_severity(fa, fb, events[t - 1], events[t], hf, hand_side)
        if severity == "any" and sev != RuleSeverity.NONE:
            violations += 1
        elif severity == "hard" and sev == RuleSeverity.HARD:
            violations += 1
        elif severity == "soft" and sev == RuleSeverity.SOFT:
            violations += 1
    return violations


def ifr_recommend_decode_config(
    model,
    pieces: list[PieceData],
    *,
    hand_side: Literal["right", "left"],
    hand_size: str = "M",
    transition_log_prior: np.ndarray | None = None,
    soft_penalties: tuple[float, ...] = (0.0, -1.0, -1.5, -2.0, -2.5, -3.0, -4.0),
    transition_weights: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
    predict_fn: Callable[[Any, PieceData], np.ndarray] | None = None,
) -> tuple[HybridDecodeConfig, pd.DataFrame]:
    """`pig_pipeline.recommend_decode_config` 的 IFR 版本：在驗證集上聯合搜尋
    soft_log_penalty 與 transition_weight，準則同樣是驗證集 GM 最大化。"""
    empty_config = HybridDecodeConfig(hand_size=hand_size, soft_log_penalty=-2.5)
    if not pieces:
        return empty_config, pd.DataFrame()

    if predict_fn is None:
        predict_fn = lambda m, p: m.predict(p.X, verbose=0)  # noqa: E731

    cached = [(predict_fn(model, p), p.events, p.y) for p in pieces]

    rows: list[dict[str, float | int]] = []
    best_row: dict[str, float | int] | None = None

    for sp in soft_penalties:
        for tw in transition_weights:
            config = HybridDecodeConfig(
                hand_size=hand_size,
                soft_log_penalty=sp,
                constraint_mode="tiered",
                apply_soft_rules=(sp != 0.0),
                transition_weight=tw,
            )
            prior = transition_log_prior if tw != 0.0 else None

            all_y: list[np.ndarray] = []
            all_pred: list[np.ndarray] = []
            violations = hard_violations = soft_violations = 0
            for probs, events, y in cached:
                pred = ifr_viterbi_hybrid_decode(
                    probs, events, hand_side=hand_side, decode_config=config, transition_log_prior=prior
                )
                all_y.append(y)
                all_pred.append(pred)
                violations += ifr_count_constraint_violations(pred, events, hand_side=hand_side, hand_size=hand_size)
                hard_violations += ifr_count_constraint_violations(
                    pred, events, hand_side=hand_side, hand_size=hand_size, severity="hard"
                )
                soft_violations += ifr_count_constraint_violations(
                    pred, events, hand_side=hand_side, hand_size=hand_size, severity="soft"
                )

            gm = general_match_rate(np.concatenate(all_y), np.concatenate(all_pred))
            row: dict[str, float | int] = {
                "soft_log_penalty": sp,
                "transition_weight": tw,
                "hybrid_gm": gm,
                "hybrid_violations": violations,
                "hybrid_hard_violations": hard_violations,
                "hybrid_soft_violations": soft_violations,
            }
            rows.append(row)
            if (
                best_row is None
                or gm > best_row["hybrid_gm"] + 1e-9
                or (gm > best_row["hybrid_gm"] - 1e-9 and violations < best_row["hybrid_violations"])
            ):
                best_row = row

    df = pd.DataFrame(rows)
    df["recommended"] = False
    assert best_row is not None
    idx = df[
        (df["soft_log_penalty"] == best_row["soft_log_penalty"])
        & (df["transition_weight"] == best_row["transition_weight"])
    ].index
    df.loc[idx, "recommended"] = True

    best_config = HybridDecodeConfig(
        hand_size=hand_size,
        soft_log_penalty=float(best_row["soft_log_penalty"]),
        constraint_mode="tiered",
        apply_soft_rules=(best_row["soft_log_penalty"] != 0.0),
        transition_weight=float(best_row["transition_weight"]),
    )
    return best_config, df


# ---------------------------------------------------------------------------
# IFR 指標本身（論文公式 22/23）：診斷用，衡量一段指法序列的「不可彈奏比例」
# ---------------------------------------------------------------------------


def compute_ifr(
    fingers: np.ndarray, midis: list[int], hand_side: Literal["right", "left"]
) -> dict[str, float | int]:
    """計算一段單音指法序列的 IFR（公式 22，簡化版：不含論文 r 修正項，因為
    r 修正的唯一已知案例——左手 5→1 換手——已內建於 `ifr_transition_impossible`
    的例外處理中，不需要事後再減去）。

    fingers/midis 需等長、逐音對齊，且都是同一手的單音序列（呼叫端負責先過濾
    掉和弦音，因為 Table 1 不處理和弦）。
    """
    n = len(fingers)
    if n < 2:
        return {"ifr": 0.0, "incapable": 0, "transitions": 0}

    incapable = 0
    for t in range(1, n):
        fa = int(fingers[t - 1]) + 1
        fb = int(fingers[t]) + 1
        pitch_diff = midis[t] - midis[t - 1]
        if ifr_transition_impossible(fa, fb, pitch_diff, hand_side):
            incapable += 1

    transitions = n - 1
    return {
        "ifr": incapable / transitions if transitions else 0.0,
        "incapable": incapable,
        "transitions": transitions,
    }


def compute_ifr_for_pieces(
    pieces: list[PieceData], hand_side: Literal["right", "left"], fingering_override: list[np.ndarray] | None = None
) -> dict[str, float | int]:
    """對一批曲子（單音音符，見 events 的 is_chord）加總計算 IFR。

    fingering_override 用來評估「模型預測」而非「PIG 標註」的 IFR（逐曲對齊的
    指法陣列列表，需與 pieces 等長）；預設 None 時使用 piece.y（PIG 標註本身）。
    和弦音一律排除，只計入相鄰皆為單音的音對，與論文 Table 1 的適用範圍一致。
    """
    total_incapable = 0
    total_transitions = 0
    for i, piece in enumerate(pieces):
        fingers = fingering_override[i] if fingering_override is not None else piece.y
        events = piece.events
        for t in range(1, len(events)):
            if events[t - 1].is_chord or events[t].is_chord:
                continue
            fa = int(fingers[t - 1]) + 1
            fb = int(fingers[t]) + 1
            pitch_diff = events[t].midi - events[t - 1].midi
            total_transitions += 1
            if ifr_transition_impossible(fa, fb, pitch_diff, hand_side):
                total_incapable += 1

    return {
        "ifr": total_incapable / total_transitions if total_transitions else 0.0,
        "incapable": total_incapable,
        "transitions": total_transitions,
    }


def flag_ifr_violations_in_piece(piece: PieceData, hand_side: Literal["right", "left"]) -> np.ndarray:
    """回傳布林遮罩（長度同 piece.y）：True 表示該音符是某個 IFR 不可能轉移的
    「後一個音」（即 f(t-1)→f(t) 中的 fb）。供 Task 1 的資料清洗使用：這些位置的
    PIG 標註，依論文 Table 1 規則判斷是不可能被彈出來的指法，視為可疑標註。
    """
    events = piece.events
    labels = piece.y
    n = len(labels)
    flagged = np.zeros(n, dtype=bool)
    for t in range(1, n):
        if events[t - 1].is_chord or events[t].is_chord:
            continue
        fa = int(labels[t - 1]) + 1
        fb = int(labels[t]) + 1
        pitch_diff = events[t].midi - events[t - 1].midi
        if ifr_transition_impossible(fa, fb, pitch_diff, hand_side):
            flagged[t] = True
    return flagged

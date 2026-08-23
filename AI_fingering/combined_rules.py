"""合併規則（PianoPlayer 物理規則 + 論文 IFR Table 1 規則）的獨立實作，供消融實驗
（ablation：PianoPlayer only / IFR only / 兩者合併）與「能否讓 IFR-hybrid 更進一步」
的優化實驗共用。

完全獨立於 `pig_pipeline.py` / `ifr_rules.py` 之外（只讀取兩者的型別/工具函式，
不修改、不覆寫任何既有邏輯），不影響 `bilstm_new.py` / `bilstm_ifr_hybrid.py` 等
既有實驗管線與已存檔的結果，確保先前報告（`ifr_experiment_report_2026-08-12.md`）
的數字仍可原樣重現。

## 合併規則的定義

單音（非和弦）相鄰音對：嚴重度 = max(PianoPlayer 物理規則嚴重度, IFR Table 1 規則
嚴重度)，其中 max 依 RuleSeverity 的 NONE < SOFT < HARD 排序。兩份規則覆蓋的違規
情境不完全重疊（PianoPlayer 抓「跨指方向」＋3 條經驗 SOFT 規則；IFR 抓 Table 1
定義的手指轉移不可能組合），取聯集後嚴重度最高者，即「兩份規則都會擋下的都擋、
其中一份會扣分的都扣分」。

和弦音：兩份規則的和弦邏輯本來就完全相同（`ifr_rules.py` 檔頭已說明 Table 1 不處理
和弦，呼叫端沿用 PianoPlayer 和弦規則不變），故合併規則的和弦分支直接重用
`pig_pipeline.transition_rule_severity`，不會有兩者衝突的問題。

## 通用 Viterbi 引擎

`pig_pipeline.viterbi_hybrid_decode` 與 `ifr_rules.ifr_viterbi_hybrid_decode` 是
同一段 Viterbi 迴圈的兩份幾乎相同的複製（差異只在呼叫哪個 severity 函式）。這裡
額外提供一份把 severity 函式與 direction-bucket 函式都參數化的通用版本
（`generic_viterbi_hybrid_decode` / `generic_recommend_decode_config` /
`generic_count_constraint_violations`），讓 PianoPlayer-only／IFR-only／合併
三種規則、以及「原始 4-bucket 方向先驗」／「新增量級的 6-bucket 方向先驗」都能
透過同一份解碼與搜尋邏輯做公平比較，不必再複製第三份幾乎相同的迴圈。
"""

from __future__ import annotations

from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

from ifr_rules import ifr_transition_impossible
from pig_pipeline import (
    NEG_INF,
    HybridDecodeConfig,
    NoteEvent,
    PieceData,
    RuleSeverity,
    direction_bucket,
    general_match_rate,
    hand_size_factor,
    transition_rule_severity,
)

SeverityFn = Callable[[int, int, NoteEvent, NoteEvent, float, Literal["right", "left"]], RuleSeverity]
BucketFn = Callable[[NoteEvent, NoteEvent], int]


# ---------------------------------------------------------------------------
# 合併規則本身
# ---------------------------------------------------------------------------


def combined_transition_rule_severity(
    fa: int,
    fb: int,
    na: NoteEvent,
    nb: NoteEvent,
    hf: float,
    hand_side: Literal["right", "left"],
) -> RuleSeverity:
    """PianoPlayer 物理規則與 IFR Table 1 規則的聯集（取兩者嚴重度較高者）。

    非和弦：PianoPlayer 的 HARD 跨指規則 + 3 條 SOFT 經驗規則，疊加 IFR 的 HARD
    Table 1 規則；只要任一份判定 HARD 就是 HARD，否則取 PianoPlayer 的 SOFT/NONE
    判定（IFR 對非和弦只會回傳 HARD 或 NONE，不會額外貢獻 SOFT）。
    和弦：兩份規則邏輯相同，直接沿用 PianoPlayer 的和弦分支。
    """
    pp_severity = transition_rule_severity(fa, fb, na, nb, hf, hand_side)

    if not na.is_chord and not nb.is_chord:
        pitch_diff = nb.midi - na.midi
        if ifr_transition_impossible(fa, fb, pitch_diff, hand_side):
            return RuleSeverity.HARD

    return pp_severity


# ---------------------------------------------------------------------------
# 新增量級感知的方向先驗（6-bucket）：在原本「左移/同位/右移/同和弦」4 桶之外，
# 額外區分「大跳（半音差 >= 6）」與「小步（半音差 1~5）」，讓資料驅動先驗除了方向，
# 也能反映音程大小對指法選擇的影響（是否為級進、是否需要跨指跳躍）。
# ---------------------------------------------------------------------------

N_DIRECTION_BUCKETS_V2 = 6


def direction_bucket_v2(na: NoteEvent, nb: NoteEvent) -> int:
    """0=同和弦, 1=大跳左移, 2=小步左移, 3=同音, 4=小步右移, 5=大跳右移。"""
    if na.is_chord and nb.is_chord and na.chord_id == nb.chord_id:
        return 0
    diff = nb.midi - na.midi
    if diff == 0:
        return 3
    large = abs(diff) >= 6
    if diff < 0:
        return 1 if large else 2
    return 5 if large else 4


def build_transition_prior_generic(
    pieces: list[PieceData],
    *,
    bucket_fn: BucketFn = direction_bucket,
    n_buckets: int = 4,
    laplace: float = 1.0,
) -> np.ndarray:
    """`pig_pipeline.build_transition_prior` 的通用版本：bucket_fn/n_buckets 可換成
    `direction_bucket_v2`/`N_DIRECTION_BUCKETS_V2` 以取得量級感知先驗。"""
    counts = np.full((n_buckets, 5, 5), laplace, dtype=np.float64)
    for piece in pieces:
        events = piece.events
        labels = piece.y
        for t in range(1, len(events)):
            bucket = bucket_fn(events[t - 1], events[t])
            counts[bucket, int(labels[t - 1]), int(labels[t])] += 1.0
    probs = counts / counts.sum(axis=2, keepdims=True)
    return np.log(probs)


# ---------------------------------------------------------------------------
# 通用 Viterbi 混合解碼／搜尋／違規計數：severity_fn、bucket_fn 皆可替換
# ---------------------------------------------------------------------------


def generic_viterbi_hybrid_decode(
    emission_probs: np.ndarray,
    events: list[NoteEvent],
    *,
    hand_side: Literal["right", "left"],
    decode_config: HybridDecodeConfig,
    severity_fn: SeverityFn,
    transition_log_prior: np.ndarray | None = None,
    bucket_fn: BucketFn = direction_bucket,
) -> np.ndarray:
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
        bucket = bucket_fn(na, nb) if use_prior else 0
        for fb in range(n_states):
            best_score = NEG_INF
            best_fa = 0
            for fa in range(n_states):
                severity = severity_fn(fa + 1, fb + 1, na, nb, hf, hand_side)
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


def generic_count_constraint_violations(
    fingering: np.ndarray,
    events: list[NoteEvent],
    *,
    hand_side: Literal["right", "left"],
    severity_fn: SeverityFn,
    hand_size: str = "M",
    severity: Literal["any", "hard", "soft"] = "any",
) -> int:
    if len(fingering) < 2:
        return 0
    hf = hand_size_factor(hand_size)
    violations = 0
    for t in range(1, len(fingering)):
        fa = int(fingering[t - 1]) + 1
        fb = int(fingering[t]) + 1
        sev = severity_fn(fa, fb, events[t - 1], events[t], hf, hand_side)
        if severity == "any" and sev != RuleSeverity.NONE:
            violations += 1
        elif severity == "hard" and sev == RuleSeverity.HARD:
            violations += 1
        elif severity == "soft" and sev == RuleSeverity.SOFT:
            violations += 1
    return violations


def generic_recommend_decode_config(
    model,
    pieces: list[PieceData],
    *,
    hand_side: Literal["right", "left"],
    severity_fn: SeverityFn,
    hand_size: str = "M",
    transition_log_prior: np.ndarray | None = None,
    bucket_fn: BucketFn = direction_bucket,
    soft_penalties: tuple[float, ...] = (0.0, -1.0, -1.5, -2.0, -2.5, -3.0, -4.0),
    transition_weights: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
    predict_fn: Callable[[Any, PieceData], np.ndarray] | None = None,
) -> tuple[HybridDecodeConfig, pd.DataFrame]:
    """在驗證集上聯合搜尋 soft_log_penalty 與 transition_weight（GM 最大化，
    違規數為平手時的次要準則），severity_fn/bucket_fn 決定要比較的規則版本。"""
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
                pred = generic_viterbi_hybrid_decode(
                    probs,
                    events,
                    hand_side=hand_side,
                    decode_config=config,
                    severity_fn=severity_fn,
                    transition_log_prior=prior,
                    bucket_fn=bucket_fn,
                )
                all_y.append(y)
                all_pred.append(pred)
                violations += generic_count_constraint_violations(
                    pred, events, hand_side=hand_side, severity_fn=severity_fn
                )
                hard_violations += generic_count_constraint_violations(
                    pred, events, hand_side=hand_side, severity_fn=severity_fn, severity="hard"
                )
                soft_violations += generic_count_constraint_violations(
                    pred, events, hand_side=hand_side, severity_fn=severity_fn, severity="soft"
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

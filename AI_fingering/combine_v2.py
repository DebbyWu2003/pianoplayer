"""IFR x PianoPlayer 的「更細緻結合」實驗核心（2026-08-28）。

背景：`rule_ablation_report_2026-08-23.md` 顯示 arm3（PianoPlayer + IFR 取
severity 聯集、共用單一 soft_log_penalty）沒有比 arm2（純 IFR）好，驗證集直接
退回 raw。老師想知道「IFR 是否可以更仔細地跟 PianoPlayer 規則結合」。

本模組完全獨立於既有檔案之外（只 import 型別/工具函式），提供一個「可組態的
Viterbi 混合解碼引擎」，把一次轉移的分數拆成數個可獨立開關、獨立加權的來源：

    score(fa->fb) = log_emit[fb]
                    + Σ_k  penalty_k( rule_k(fa,fb,na,nb,hf,side) )      # 離散規則層
                    + phys_weight * ( -pp_geometric_cost(fa,fb,na,nb,hf) ) # 連續物理成本層
                    + trans_weight * transition_log_prior[bucket,fa,fb]    # 資料驅動先驗層
    （任一 HARD 規則 -> score = -inf）

這樣就能把 arm1/2/3 用過的規則拆開重組，並額外測試兩個 arm3 沒做過的結合方式：
  - IFR 只負責單音 HARD 合法性、PianoPlayer 只負責和弦（disjoint，理論上等於 arm2）
  - IFR 負責 HARD、PianoPlayer 的三條經驗 SOFT 用「獨立且可被調成 0」的懲罰
  - IFR 負責 HARD、PianoPlayer 的『連續手掌幾何成本』（唯一參數是手掌大小 hf）
    當作平手決勝的軟分數 —— 這一項同時也是消融實驗第 4 項的實作
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np

from ifr_rules import ifr_transition_impossible
from pig_pipeline import (
    CHORD_STRETCH_THRESHOLDS,
    NEG_INF,
    NoteEvent,
    RuleSeverity,
    direction_bucket,
    hand_size_factor,
    pig_duration_for_rules,
)

Side = Literal["right", "left"]

# --- PianoPlayer 手部幾何常數（與 pianoplayer/hand.py 一致；frest 尚未乘 hf）---
_FREST_BASE = (None, -7.0, -2.8, 0.0, 2.8, 5.6)
_WEIGHTS = (None, 1.1, 1.0, 1.1, 0.9, 0.8)
_BFACTOR = (None, 0.3, 1.0, 1.1, 0.8, 0.7)


# ---------------------------------------------------------------------------
# 個別規則來源（皆回傳 RuleSeverity；呼叫端決定要用哪幾個、各給多少懲罰）
# ---------------------------------------------------------------------------

def rule_ifr_table1(fa: int, fb: int, na: NoteEvent, nb: NoteEvent, hf: float, side: Side) -> RuleSeverity:
    """論文 IFR Table 1（含方向鏡射、左手八度內換手例外）。只管單音。"""
    if na.is_chord or nb.is_chord:
        return RuleSeverity.NONE
    if ifr_transition_impossible(fa, fb, nb.midi - na.midi, side):
        return RuleSeverity.HARD
    return RuleSeverity.NONE


def rule_pp_crossing(fa: int, fb: int, na: NoteEvent, nb: NoteEvent, hf: float, side: Side) -> RuleSeverity:
    """PianoPlayer 單音『非拇指逆旋律方向交叉』HARD 規則（原版；不分左右手）。"""
    if na.is_chord or nb.is_chord:
        return RuleSeverity.NONE
    xba = nb.key_x - na.key_x
    if fa > 1 and fb > 1 and (fb - fa) * xba < 0:
        return RuleSeverity.HARD
    return RuleSeverity.NONE


def rule_pp_empirical_soft(fa: int, fb: int, na: NoteEvent, nb: NoteEvent, hf: float, side: Side) -> RuleSeverity:
    """PianoPlayer 三條單音經驗 SOFT 規則（短音同指換鍵 / 拇指上行按黑鍵 / 黑鍵快速拇指出鍵）。"""
    if na.is_chord or nb.is_chord:
        return RuleSeverity.NONE
    xba = nb.key_x - na.key_x
    dur_a = pig_duration_for_rules(na.duration)
    if fa == fb and xba and dur_a < 4:
        return RuleSeverity.SOFT
    if fa > 1 and fb == 1 and nb.is_black and xba > 0:
        return RuleSeverity.SOFT
    if fa == 1 and na.is_black and xba < 0 and fb > 1 and dur_a < 2:
        return RuleSeverity.SOFT
    return RuleSeverity.NONE


def rule_pp_chord(fa: int, fb: int, na: NoteEvent, nb: NoteEvent, hf: float, side: Side) -> RuleSeverity:
    """PianoPlayer 和弦規則（同指 HARD、手指順序/跨度 SOFT）—— 這一支用到手掌大小 hf。"""
    if not (na.is_chord and nb.is_chord and na.chord_id == nb.chord_id):
        return RuleSeverity.NONE
    if fa == fb:
        return RuleSeverity.HARD
    xba = nb.key_x - na.key_x
    axba = abs(xba) * hf / 0.8
    if fa < fb and side == "left":
        return RuleSeverity.SOFT
    if fa > fb and side == "right":
        return RuleSeverity.SOFT
    pair = (min(fa, fb), max(fa, fb))
    threshold = CHORD_STRETCH_THRESHOLDS.get(pair)
    if threshold is not None and axba > threshold:
        return RuleSeverity.SOFT
    return RuleSeverity.NONE


def rule_hand_span_reach(
    fa: int, fb: int, na: NoteEvent, nb: NoteEvent, hf: float, side: Side,
    *, hard_ratio: float = 1.0, soft_ratio: float = 0.72,
) -> RuleSeverity:
    """單音『手掌可及範圍』規則 —— 消融第 4 項專用，把手掌大小帶進『旋律路徑』。

    現有規則裡 hf 只影響和弦跨度門檻；這一支補上單音的手掌大小依賴：
    連續兩音若指派『同一手指』，其鍵盤水平位移相對於該手掌的伸展極限
    (max_span_cm = 21*hf) 若超過 soft_ratio -> SOFT、超過 hard_ratio -> HARD。
    （不同手指的相鄰單音永遠可達 —— 換位即可 —— 故只約束同指延伸。）
    """
    if na.is_chord or nb.is_chord or fa != fb:
        return RuleSeverity.NONE
    max_span = 21.0 * hf
    reach = abs(nb.key_x - na.key_x)
    if reach > hard_ratio * max_span:
        return RuleSeverity.HARD
    if reach > soft_ratio * max_span:
        return RuleSeverity.SOFT
    return RuleSeverity.NONE


# ---------------------------------------------------------------------------
# PianoPlayer 連續幾何成本（stateless 近似；唯一自由參數是手掌大小 hf）
# ---------------------------------------------------------------------------

def pp_geometric_cost(fa: int, fb: int, na: NoteEvent, nb: NoteEvent, hf: float) -> float:
    """把 pianoplayer/hand.py 的移動成本抽成無狀態版本。

    假設按 na 時手部處於放鬆姿態、fa 指落在 na.key_x：則 fb 指的放鬆目標位置為
    na.key_x + hf*(frest[fb]-frest[fa])。移動到 nb 的成本 = |Δx| / (Δt+平滑項)，
    再除以手指相對力量（黑鍵另乘 bfactor），與 hand._transition_cost 同式。
    只有 hf 會改變這個成本（frest 乘 hf）—— 正是『只取手掌大小參數』的意思。
    """
    if na.is_chord or nb.is_chord:
        return 0.0
    fa_rest = _FREST_BASE[fa]
    fb_rest = _FREST_BASE[fb]
    if fa_rest is None or fb_rest is None:
        return 0.0
    relaxed_fb = na.key_x + hf * (fb_rest - fa_rest)
    dx = abs(nb.key_x - relaxed_fb)
    dt = abs(nb.onset - na.onset) + 0.1
    v = dx / dt
    w = _WEIGHTS[fb] or 1.0
    if nb.is_black:
        v /= w * (_BFACTOR[fb] or 1.0)
    else:
        v /= w
    return v


# ---------------------------------------------------------------------------
# 可組態解碼引擎
# ---------------------------------------------------------------------------

RuleFn = Callable[[int, int, NoteEvent, NoteEvent, float, Side], RuleSeverity]


@dataclass(frozen=True)
class CombineConfig:
    hand_size: str = "M"
    # (規則函式, HARD時的分數, SOFT時的分數)；HARD 分數用 NEG_INF 表示完全禁止
    rule_terms: tuple[tuple[RuleFn, float, float], ...] = ()
    phys_weight: float = 0.0          # PianoPlayer 連續幾何成本的權重
    transition_weight: float = 0.0    # 資料驅動先驗權重
    phys_cost_norm: float = 50.0      # 幾何成本正規化尺度（避免壓過 log 機率）

    def hf(self) -> float:
        return hand_size_factor(self.hand_size)


def combine_viterbi_decode(
    emission_probs: np.ndarray,
    events: list[NoteEvent],
    *,
    hand_side: Side,
    config: CombineConfig,
    transition_log_prior: np.ndarray | None = None,
) -> np.ndarray:
    n = len(events)
    if n == 0:
        return np.empty((0,), dtype=np.int64)
    if n == 1:
        return np.array([int(np.argmax(emission_probs[0]))], dtype=np.int64)

    hf = config.hf()
    log_emit = np.log(np.clip(emission_probs, 1e-9, 1.0))
    use_prior = transition_log_prior is not None and config.transition_weight != 0.0

    dp = log_emit[0].copy()
    back = np.zeros((n, 5), dtype=np.int64)

    for t in range(1, n):
        na, nb = events[t - 1], events[t]
        bucket = direction_bucket(na, nb) if use_prior else 0
        new_dp = np.full(5, NEG_INF)
        for fb in range(5):
            best, best_fa = NEG_INF, 0
            for fa in range(5):
                add = 0.0
                blocked = False
                for rule_fn, hard_score, soft_score in config.rule_terms:
                    sev = rule_fn(fa + 1, fb + 1, na, nb, hf, hand_side)
                    if sev == RuleSeverity.HARD:
                        if hard_score <= NEG_INF / 2:
                            blocked = True
                            break
                        add += hard_score
                    elif sev == RuleSeverity.SOFT:
                        add += soft_score
                if blocked:
                    continue
                if config.phys_weight:
                    add -= config.phys_weight * (
                        pp_geometric_cost(fa + 1, fb + 1, na, nb, hf) / config.phys_cost_norm
                    )
                if use_prior:
                    add += config.transition_weight * transition_log_prior[bucket, fa, fb]
                score = dp[fa] + log_emit[t, fb] + add
                if score > best:
                    best, best_fa = score, fa
            new_dp[fb] = best
            back[t, fb] = best_fa
        dp = new_dp

    path = np.zeros(n, dtype=np.int64)
    path[-1] = int(np.argmax(dp))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path

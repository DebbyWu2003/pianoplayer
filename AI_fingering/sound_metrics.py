"""Phase A3（聲音/情緒評分計劃 §4）：從 Phase A2 的逐音對齊結果（`performance_alignment.
align_performance_to_reference()` 的回傳值）算四個聲音指標——正確性、節奏、力度、奏法。

背景
----
在現有的指法評分（符合率）之外，這裡再加「彈得準不準、節奏穩不穩、力度有沒有對比、
奏法合不合理」四個維度，每個維度各自可以拆開看，不做一個黑箱總分（§2 原則 3）。

方法
----
每個函式都回傳固定格式 `dict(raw=..., score_0_100=..., n=..., notes_zh=[...])`：
- `raw`：算出來的原始數字（給之後 Phase A6 校準門檻、畫分布圖用）。
- `score_0_100`：映射到 0-100 分的分數；樣本不夠或沒有可信依據時是 `None`，不硬給分數。
- `n`：這個指標實際用了多少筆資料（配對數/轉移數），讓呼叫端可以自行判斷可信度。
- `notes_zh`：中文建議文字列表。

⚠️ 已知限制
----
- **所有門檻常數都是起始值，待 Phase A6 用真實分布校準**（本檔案開頭常數都有註明）。
- **力度跟樂譜/參考演奏目標的符合度（A3-3 第 4 點）這次沒有接上**：
  `reference_fingering.json` 目前只有 `pitch/time/finger/duration/measure/beat`，
  沒有帶力度記號或 PIG 原始 velocity——要接上 MusicXML 力度記號或 PIG velocity 當目標，
  需要先在 `transcribe_notes.py`／呼叫端多傳一份力度目標進來。`dynamics()` 保留了
  `target_velocity_by_ref_idx` 這個可選參數對應這個用途，這次沒有實際資料可以餵，
  預設 `None` 時直接跳過這一項，照計劃書寫的「替代方案」處理，不是忘記做。
- **奏法（A3-4）在 PIG 曲子上只能描述，不能判斷對錯**：PIG 沒有圓滑線/踏板標記，
  `articulation()` 算出來的 legato 比例、踏板覆蓋率都只是「這次演奏實際上怎麼彈」的
  描述，`score_0_100` 只有在參考端有 `duration`（代表音符時值）、且配對數夠多時，
  才用「演奏 gate ratio 跟參考 gate ratio 的相關性」給分，否則維持 `None`。
- **建議排序簡化**：計劃書寫「依子分數多低 × 這個問題出現幾次排序」，這次簡化成只用
  子分數的嚴重度（`100 - score_0_100`）排序，沒有另外統計每條建議對應的問題出現次數
  （目前的 `notes_zh` 本身大多已經是「某類問題」的匯總句，不是逐個問題各自一條）。

用法
----
    from performance_alignment import align_performance_to_reference
    from sound_metrics import note_accuracy, timing, dynamics, articulation, sound_summary

    alignment = align_performance_to_reference(detail_df, reference)
    acc = note_accuracy(alignment)
    tim = timing(alignment, target_emotion=target_emotion)
    dyn = dynamics(alignment, reference, target_emotion=target_emotion)
    art = articulation(alignment, pedal)
    summary = sound_summary(acc, tim, dyn, art)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from expression_analysis import _dissonance_score

# ========================================
# 門檻常數：全部是起始值，待 Phase A6 用真實分布校準
# ========================================

MIN_PAIRS_FOR_TIMING = 5  # 配對數少於這個，節奏/力度/奏法都不計分（跟 learning_gate 的
# MIN_SAMPLES_TO_JUDGE 同一個精神：樣本太少時這個分數本身就不可靠）
MIN_PAIRS_FOR_GATE_CORR = 8  # legato gate ratio 相關性至少要這麼多筆轉移才計分
CHORD_ONSET_TOL_SEC = 0.03  # 同一手起音相差小於這個當成同一個和弦（奏法只算和弦之間的轉移），
# 30 ms 是常見的和弦內起音不齊範圍（旋律音領先約 20–30 ms），沒有另外校準。
MIN_RUN_FOR_EVENNESS = 4  # 時值相同的連續音群至少要有幾個音，才拿來算「顆粒均不均勻」

LOCAL_SLOPE_WINDOW = 8  # 節奏：滑動視窗（pair 數）擬合局部速度
TIMING_MS_BAD = 120.0  # 節奏：中位絕對殘差達到這個值（ms）時，時間精準度子分數視為 0 分
TEMPO_STABILITY_CV_BAD = 0.30  # 節奏：局部速度 CV 達到這個值時，速度穩定度子分數視為 0 分
EVENNESS_CV_BAD = 0.25  # 節奏：IOI CV 達到這個值時，平均度子分數視為 0 分
# 這三個節奏門檻 Phase A6-2 **沒有**用真實資料校準，維持 A3 的起始值——原因：
# 它們的定義是「演奏跟一份獨立參考比起來」的殘差/變異，PIG 的 onset_time 本身就是
# 唯一的「演奏」時間序列，沒有另一份獨立的量化參考可以比（`transcribe_notes.py`
# 產生的參考是事後量化出來的「理想」版本，拿它去跟同一份資料比較是循環論證）。
# 曾經嘗試用「同一份 PIG 資料自己的 duration 標籤分組」算 evenness_cv 的真實分布，
# 但發現這樣算出來的數字（p50≈1.4）跟這個指標實際想量的東西不是同一件事：
# production 流程的分組依據是參考端量化後的 `ref_duration`（同一個音值會有很多音
# 剛好相等，分組乾淨），而 PIG 原始演奏的 `offset_time-onset_time` 幾乎沒有兩個音
# 剛好完全相等，算出來的「真實分布」其實是在量完全不同的東西，不能拿來校準。
# 真正需要獨立的「演奏 vs 參考」配對才能校準，留給 Phase A6-5（使用者自己錄的版本，
# 會有真的 `transcribe_notes.py` 產生的參考樂譜）。詳見
# `docs/audio_expression_phaseA6_1_2_report_2026-10-30.md` §2。

RUBATO_TOLERANT_EMOTIONS = {"悲傷", "溫柔"}  # Part B 的目標情緒是這幾類時，速度穩定度
# 子分數的權重降低（⚠️ 不要把刻意的表情處理當成節奏錯誤，見計劃書 A3-2）
RUBATO_STABILITY_WEIGHT = 0.3  # 降低後的權重（平常是 1.0）

DYNAMICS_RANGE_GOOD = 45.0  # 力度：velocity 的 p90-p10 達到這個值算「有明顯強弱對比」。
# Phase A6-2 用 PIG 150 首曲子（篩掉常數/量化記號式曲子後 41 首）校準過：真實分布
# p10=30、p50=45、p90=71，原本的起始值 30 太容易拿到滿分，改用真實 p50。
DYNAMICS_RANGE_BAD = 25.0  # 低於這個值算「幾乎沒有強弱變化」，只回饋不扣太多分。
# 同上次校準：真實分布 p10=30，原本的起始值 8 太寬鬆（幾乎沒有真實曲子會踩到這麼低），
# 改成略低於 p10 的 25，讓「後 10% 偏平」的真實演奏還是會被標記出來。
DYNAMICS_EVENNESS_STD_BAD = 20.0  # 力度：時值相同音群的 velocity 標準差達到這個值時，
# 平均度子分數視為 0 分（這裡跟「力度幅度」是相反的方向：音群內部要均勻，整首要有對比）

# ---- 2026-12-18 新增：節奏／奏法在沒有參考（練習譜）時的替代算法用的門檻 ----
# `app.py`（指法小教練）這個頁面本來就沒有綁定任何曲子的練習譜，原本節奏／奏法的
# 數字分數會全部是「資料不足」（只剩文字描述）；這裡補一套「自己跟自己比」的版本：
# 節奏改成看「有沒有維持穩定的拍子」而不是「有沒有跟樂譜對上」，奏法改成看「圓滑/
# 斷奏的選擇穩不穩定」而不是「有沒有照樂譜的圓滑線彈」。兩者都只在完全沒有參考時
# 才會啟用（見 `timing()`/`articulation()` 裡的 `has_reference` 判斷），`learning_app.py`
# 那邊一定有參考，這幾個門檻跟新算法都不會被用到，原本的分數不受影響。
DURATION_GROUP_REL_TOL = 0.25  # 沒有參考時值可以分組時，相鄰音符的演奏時值／轉移起音間距
# 在這個相對誤差內都算同一群——自己彈奏本來就有自然的微小波動，不像參考端的量化值
# 可以要求分毫不差。沒有真實資料校準，純粹工程經驗值，先求「抓得到明顯一致/不一致
# 的音群」，之後有真人試用資料再調。
ARTICULATION_CONSISTENCY_STD_BAD = 0.4  # 奏法（沒有參考時）：同類型音群的 `gate` 標準差
# 達到這個值時，一致性子分數視為 0 分。`gate` 本身大致落在 -1~1 左右（見
# `compute_gate_ratios()`），這裡沒有 PIG 那樣的真實分布可以校準，純粹工程經驗值。

DISSONANCE_RISK_THRESHOLD = 0.55  # 踏板區間內同時發聲的音，不協和度超過這個值才列為風險
# （`expression_analysis._dissonance_score()` 回傳 0~1，1 代表極不協和）

PROBLEM_CLUSTER_WINDOW_S = 3.0  # 漏音/錯音的時間點，用幾秒的視窗聚成一群再報告

HALF_PEDAL_SOUNDING_THRESHOLD = 32  # 奏法（含踏板）：CC64 ≥ 這個值就算踏板讓聲音延續（半踏板也算）。
# 2026-12-02 PercePiano 驗證：門檻 64 → 32，奏法跟專家「短→長」的同一段樂曲內 ρ（test 半）
# 0.31 → 0.50。見 `docs/expression_metric_improvement_2026-12-02.md`。

HAND_NAME_TO_REF_KEY = {"Right": "right", "Left": "left"}


# ========================================
# 共用小工具
# ========================================

def _format_mmss(seconds: float) -> str:
    """跟 `app.py` 的「分:秒」格式一致（見 `app.py` 裡 `onset // 60` 那一行）。"""
    seconds = max(0.0, float(seconds))
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


def _fit_global_tempo(pairs: pd.DataFrame) -> tuple[float, float] | None:
    """Theil–Sen 穩健回歸擬合 `perf_onset ≈ a * ref_time + b`。`a` 同時代表「假設速度
    換算」跟「使用者實際速度」兩者的比例（見 `docs/audio_expression_phaseA0_report_
    2026-10-30.md` §2），只拿來報告、換算用，不代表使用者彈得快或慢就扣分。
    配對數太少、或完全沒有 `ref_time`（例如 `build_self_alignment()` 的退路，沒有
    參考時 `ref_time` 全部是 `None`）時回傳 `None`，不要讓 `theilslopes` 吃全是
    NaN 的陣列而印出一堆無意義的警告。
    """
    valid = pairs.dropna(subset=["ref_time"])
    if len(valid) < MIN_PAIRS_FOR_TIMING:
        return None
    a, b, *_ = stats.theilslopes(valid["perf_onset"].to_numpy(), valid["ref_time"].to_numpy())
    return float(a), float(b)


def _cluster_problem_times(times: list[float], top_n: int = 3) -> list[tuple[float, int]]:
    """把問題時間點（秒）依 `PROBLEM_CLUSTER_WINDOW_S` 的視窗聚成一群，回傳出現次數
    最多的前 `top_n` 群（群的代表時間取群內最早的時間點），依次數由多到少排序。
    """
    if not times:
        return []
    ordered = sorted(times)
    clusters: list[list[float]] = [[ordered[0]]]
    for t in ordered[1:]:
        if t - clusters[-1][0] <= PROBLEM_CLUSTER_WINDOW_S:
            clusters[-1].append(t)
        else:
            clusters.append([t])
    ranked = sorted(clusters, key=len, reverse=True)
    return [(c[0], len(c)) for c in ranked[:top_n]]


def _group_runs_by_ref_duration(df: pd.DataFrame, min_run: int = MIN_RUN_FOR_EVENNESS) -> list[pd.DataFrame]:
    """把 `df`（單手，已依 `ref_time` 排序）依「連續音符的 `ref_duration` 是否相同」
    切成一串串的「音群」（例如一串 16 分音符音階），只回傳長度 >= `min_run` 的音群——
    這是計劃書 A3-2/A3-3 共用的「平均度」分組邏輯：時值相同的連續音群，才適合拿來看
    演奏是不是彈得均勻（時值本來就不同的音，間距/力度本來就該不一樣，不是不均勻）。
    """
    runs: list[pd.DataFrame] = []
    start = 0
    durations = df["ref_duration"].to_numpy()
    n = len(df)
    for i in range(1, n + 1):
        same = i < n and pd.notna(durations[i]) and pd.notna(durations[i - 1]) and abs(durations[i] - durations[i - 1]) < 1e-6
        if not same:
            if i - start >= min_run and pd.notna(durations[start]):
                runs.append(df.iloc[start:i])
            start = i
    return runs


def _group_consecutive_by_similarity(
    values: np.ndarray, min_run: int, rel_tol: float,
) -> list[tuple[int, int]]:
    """2026-12-18 新增：沒有參考（`build_self_alignment()` 的退路）時，`timing()`／
    `articulation()` 都需要「把相近的連續數值分成一群」，但跟 `_group_runs_by_ref_duration()`
    不一樣——沒有參考就沒有量化好的類別值（`ref_duration` 這種同一個音值會完全相等的
    數字），只能看「自己彈出來的」時值／起音間距，本來就有自然的微小波動，不能要求
    完全相等，改用相對誤差 `rel_tol` 內都算同一群。回傳每一群的 (start, end) 半開
    區間索引（供呼叫端自己切 DataFrame／array），只回傳長度 >= `min_run` 的群。
    """
    groups: list[tuple[int, int]] = []
    start = 0
    n = len(values)
    for i in range(1, n + 1):
        same = (
            i < n and not np.isnan(values[i]) and not np.isnan(values[i - 1])
            and values[i - 1] > 0 and abs(values[i] - values[i - 1]) / values[i - 1] < rel_tol
        )
        if not same:
            if i - start >= min_run and not np.isnan(values[start]):
                groups.append((start, i))
            start = i
    return groups


def _group_runs_by_own_duration(
    df: pd.DataFrame, min_run: int = MIN_RUN_FOR_EVENNESS, rel_tol: float = DURATION_GROUP_REL_TOL,
) -> list[pd.DataFrame]:
    """`_group_runs_by_ref_duration()` 的無參考版——沒有 `ref_duration` 可以分組時
    （`build_self_alignment()` 的退路），改用使用者自己彈奏的時值（`perf_duration`）
    分組，相近（`rel_tol` 相對誤差內）就算同一個音群。`df` 要先依時間排序好
    （呼叫端負責，這裡不另外排序）。"""
    durations = df["perf_duration"].to_numpy(dtype=float)
    return [df.iloc[s:e] for s, e in _group_consecutive_by_similarity(durations, min_run, rel_tol)]
    return runs


# ========================================
# A3-1 音符正確性
# ========================================

def note_accuracy(alignment: dict) -> dict:
    """precision = 配對數 / 使用者彈的音數；recall = 配對數 / 參考音數；分數 = F1 × 100。"""
    pairs = alignment["pairs"]
    per_hand = alignment["per_hand"]
    n_user = sum(h["n_user"] for h in per_hand.values())
    n_ref = sum(h["n_ref"] for h in per_hand.values())
    n_pairs = len(pairs)

    if n_user == 0 and n_ref == 0:
        return {"raw": {}, "score_0_100": None, "n": 0, "notes_zh": ["沒有偵測到任何音符，無法評分。"]}

    precision = (n_pairs / n_user) if n_user else 0.0
    recall = (n_pairs / n_ref) if n_ref else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    missed, extra = alignment["missed"], alignment["extra"]
    problem_times: list[float] = list(extra["perf_onset"]) if len(extra) else []
    fit = _fit_global_tempo(pairs) if n_pairs else None
    n_missed_unlocated = 0
    if len(missed):
        if fit is not None:
            a, b = fit
            problem_times += [a * t + b for t in missed["ref_time"].tolist()]
        else:
            n_missed_unlocated = len(missed)

    notes_zh = [f"音符正確性：精確率 {precision:.0%}、召回率 {recall:.0%}（F1 = {f1:.0%}）。"]
    for t, cnt in _cluster_problem_times(problem_times):
        notes_zh.append(f"{_format_mmss(t)} 附近有 {cnt} 個漏音/錯音。")
    if n_missed_unlocated:
        notes_zh.append(f"另外有 {n_missed_unlocated} 個漏彈的音，因為配對數太少無法估計實際時間點。")

    return {
        "raw": {"precision": precision, "recall": recall, "f1": f1, "n_user": n_user, "n_ref": n_ref, "n_pairs": n_pairs},
        "score_0_100": f1 * 100,
        "n": n_pairs,
        "notes_zh": notes_zh,
    }


# ========================================
# A3-2 節奏
# ========================================

def timing(alignment: dict, *, target_emotion: str | None = None) -> dict:
    """`has_reference=False`（`build_self_alignment()` 的退路，`ref_time` 全部是
    `None`）時走「自己跟自己比」的替代算法（2026-12-18 新增，呼應 `app.py` 這個頁面
    沒有綁定練習譜的情況）：用「第幾個音」取代「樂譜時間」當 Theil-Sen 迴歸的 x 軸，
    同一組公式就從「有沒有跟樂譜對上」變成「有沒有維持一個穩定的拍子」；平均度的
    分組依據也從參考端的 `ref_duration`（量化類別值）換成自己彈奏的時值
    （`_group_runs_by_own_duration()`，相近即同組）。`has_reference=True` 時完全是
    原本的算法，數字不受影響。
    """
    pairs = alignment["pairs"]
    n_pairs = len(pairs)
    if n_pairs < MIN_PAIRS_FOR_TIMING:
        return {
            "raw": {}, "score_0_100": None, "n": n_pairs,
            "notes_zh": [f"配對到的音符數太少（{n_pairs} < {MIN_PAIRS_FOR_TIMING}），節奏指標不計分。"],
        }

    has_reference = bool(pairs["ref_time"].notna().any())
    sort_key = "ref_time" if has_reference else "perf_onset"
    df = pairs.sort_values(sort_key).reset_index(drop=True)
    ref_time = df["ref_time"].to_numpy() if has_reference else np.arange(n_pairs, dtype=float)
    perf_onset = df["perf_onset"].to_numpy()

    a, b, *_ = stats.theilslopes(perf_onset, ref_time)

    local_slopes, local_centers = [], []
    for i in range(0, n_pairs - LOCAL_SLOPE_WINDOW + 1):
        w_ref = ref_time[i:i + LOCAL_SLOPE_WINDOW]
        w_perf = perf_onset[i:i + LOCAL_SLOPE_WINDOW]
        if w_ref[-1] == w_ref[0]:
            continue
        slope, *_ = stats.theilslopes(w_perf, w_ref)
        local_slopes.append(slope)
        local_centers.append(float(np.mean(w_perf)))
    local_slopes_arr = np.array(local_slopes)

    tempo_stability_cv = None
    worst_window_note = None
    if len(local_slopes_arr) and np.mean(local_slopes_arr) != 0:
        tempo_stability_cv = float(np.std(local_slopes_arr) / abs(np.mean(local_slopes_arr)))
        deviation = np.abs(local_slopes_arr - a) / abs(a) if a != 0 else np.zeros_like(local_slopes_arr)
        worst_i = int(np.argmax(deviation))
        if deviation[worst_i] > 0.15:  # 起始值：局部速度偏離整體速度超過 15% 才特別提出來
            direction = "變快" if local_slopes_arr[worst_i] < a else "變慢"
            worst_window_note = (
                f"{_format_mmss(local_centers[worst_i])} 附近速度{direction}"
                f"（局部速度偏離整體 {deviation[worst_i]:.0%}）。"
            )

    predicted = a * ref_time + b
    residual_ms = np.abs(perf_onset - predicted) * 1000.0
    median_abs_ms = float(np.median(residual_ms))

    group_runs_fn = _group_runs_by_ref_duration if has_reference else _group_runs_by_own_duration
    evenness_cvs = [
        float(np.std(np.diff(run["perf_onset"].to_numpy())) / np.mean(np.diff(run["perf_onset"].to_numpy())))
        for hand, group in df.groupby("hand")
        for run in group_runs_fn(group.sort_values(sort_key).reset_index(drop=True))
        if np.mean(np.diff(run["perf_onset"].to_numpy())) > 0
    ]
    evenness_cv = float(np.mean(evenness_cvs)) if evenness_cvs else None

    timing_score = 100 * float(np.clip(1 - median_abs_ms / TIMING_MS_BAD, 0, 1))
    stability_score = (
        100 * float(np.clip(1 - tempo_stability_cv / TEMPO_STABILITY_CV_BAD, 0, 1))
        if tempo_stability_cv is not None else None
    )
    evenness_score = (
        100 * float(np.clip(1 - evenness_cv / EVENNESS_CV_BAD, 0, 1))
        if evenness_cv is not None else None
    )

    weights = {"timing_precision": 1.0, "tempo_stability": 1.0, "evenness": 1.0}
    rubato_note = None
    if target_emotion in RUBATO_TOLERANT_EMOTIONS:
        weights["tempo_stability"] = RUBATO_STABILITY_WEIGHT
        rubato_note = f"目標情緒是「{target_emotion}」，這段速度變化可能是刻意的表情處理，不一定是節奏不穩。"

    sub = {"timing_precision": timing_score, "tempo_stability": stability_score, "evenness": evenness_score}
    valid = {k: v for k, v in sub.items() if v is not None}
    overall = (
        sum(weights[k] * v for k, v in valid.items()) / sum(weights[k] for k in valid)
        if valid else None
    )

    if has_reference:
        notes_zh = [f"整體速度比（使用者彈奏／量化理想節奏）≈ {a:.2f}（僅供參考，不影響分數——練習時放慢是正常的）。"]
    else:
        notes_zh = [f"平均每個音大約間隔 {a:.2f} 秒（自己跟自己比，沒有練習譜可以對照速度快慢）。"]
    if worst_window_note:
        notes_zh.append(worst_window_note)
    if evenness_cv is not None:
        notes_zh.append(f"同時值音群的時間間隔變異係數 {evenness_cv:.0%}（顆粒均不均勻，建議 < {EVENNESS_CV_BAD:.0%}）。")
    if rubato_note:
        notes_zh.append(rubato_note)

    return {
        "raw": {
            "tempo_ratio_a": a, "tempo_ratio_b": b, "median_abs_residual_ms": median_abs_ms,
            "tempo_stability_cv": tempo_stability_cv, "evenness_cv": evenness_cv, "sub_scores": sub,
        },
        "score_0_100": overall,
        "n": n_pairs,
        "notes_zh": notes_zh,
    }


# ========================================
# A3-3 力度控制
# ========================================

def _melody_prominence(pairs: pd.DataFrame, tol_s: float = 0.05) -> dict:
    """同一時刻（跨左右手，onset 差在 `tol_s` 內）有多個音時，比較『右手最高音』的
    velocity 跟其餘音的平均 velocity。只在最高音確實是右手音符時才納入計算（這個指標
    問的是『旋律有沒有被凸顯』，不是任意聲部的最高音）。
    """
    df = pairs.dropna(subset=["velocity"]).sort_values("perf_onset").reset_index(drop=True)
    if df.empty:
        return {"mean_diff": None, "pos_ratio": None, "n": 0}

    groups, current = [], [0]
    for i in range(1, len(df)):
        if df.loc[i, "perf_onset"] - df.loc[current[0], "perf_onset"] <= tol_s:
            current.append(i)
        else:
            groups.append(current)
            current = [i]
    groups.append(current)

    diffs = []
    for g in groups:
        if len(g) < 2:
            continue
        sub = df.loc[g]
        top_idx = sub["pitch"].idxmax()
        if sub.loc[top_idx, "hand"] != "Right":
            continue
        rest = sub.drop(index=top_idx)
        diffs.append(float(sub.loc[top_idx, "velocity"] - rest["velocity"].mean()))

    if not diffs:
        return {"mean_diff": None, "pos_ratio": None, "n": 0}
    arr = np.array(diffs)
    return {"mean_diff": float(arr.mean()), "pos_ratio": float((arr > 0).mean()), "n": len(arr)}


def dynamics(
    alignment: dict, reference: dict, *, target_emotion: str | None = None,
    target_velocity_by_ref_idx: dict | None = None,
) -> dict:
    """力度平均度、聲部平衡（旋律突出）、力度幅度，`target_velocity_by_ref_idx` 有給
    （`{(hand, ref_idx): target_velocity}`）才另外算跟目標的相關性——這次沒有連接任何
    呼叫端提供這份資料，預設 `None` 直接跳過，見檔頭「已知限制」。
    """
    pairs = alignment["pairs"].dropna(subset=["velocity"])
    n_pairs = len(pairs)
    if n_pairs < MIN_PAIRS_FOR_TIMING:
        return {
            "raw": {}, "score_0_100": None, "n": n_pairs,
            "notes_zh": [f"有力度資料的配對數太少（{n_pairs} < {MIN_PAIRS_FOR_TIMING}），力度指標不計分。"],
        }

    velocity = pairs["velocity"].to_numpy()
    p90, p10 = float(np.percentile(velocity, 90)), float(np.percentile(velocity, 10))
    dynamic_range = p90 - p10

    evenness_stds = [
        float(np.std(run["velocity"].to_numpy()))
        for hand, group in pairs.sort_values("ref_time").groupby("hand")
        for run in _group_runs_by_ref_duration(group.reset_index(drop=True))
    ]
    evenness_std = float(np.mean(evenness_stds)) if evenness_stds else None

    prominence = _melody_prominence(pairs)

    evenness_score = (
        100 * float(np.clip(1 - evenness_std / DYNAMICS_EVENNESS_STD_BAD, 0, 1))
        if evenness_std is not None else None
    )
    range_score = 100 * float(np.clip(dynamic_range / DYNAMICS_RANGE_GOOD, 0, 1)) if dynamic_range is not None else None
    prominence_score = (
        100 * float(np.clip(prominence["pos_ratio"], 0, 1)) if prominence["pos_ratio"] is not None else None
    )

    # `range`（力度幅度）內部權重故意比較低——太小只回饋、不扣太多分（見計劃書 A3-3）。
    sub = {"evenness": evenness_score, "range": range_score, "prominence": prominence_score}
    sub_weights = {"evenness": 0.4, "range": 0.2, "prominence": 0.4}
    valid = {k: v for k, v in sub.items() if v is not None}
    overall = (
        sum(sub_weights[k] * v for k, v in valid.items()) / sum(sub_weights[k] for k in valid)
        if valid else None
    )

    notes_zh = []
    if evenness_std is not None:
        notes_zh.append(f"同時值音群的力度標準差 {evenness_std:.1f}（力度平不平均，建議 < {DYNAMICS_EVENNESS_STD_BAD:.0f}）。")
    if dynamic_range is not None:
        if dynamic_range < DYNAMICS_RANGE_BAD:
            notes_zh.append(f"整首力度變化很小（velocity 只差 {dynamic_range:.0f}），可以嘗試更明顯的強弱對比。")
        else:
            notes_zh.append(f"整首力度幅度（p90-p10）= {dynamic_range:.0f}。")
    if prominence["n"]:
        notes_zh.append(f"旋律音有 {prominence['pos_ratio']:.0%} 的比例比伴奏大聲（{prominence['n']} 組和弦）。")
    else:
        notes_zh.append("沒有偵測到足夠的和弦/多聲部同時發聲的情況，無法評估旋律是否被凸顯。")
    if target_emotion:
        notes_zh.append("力度控制沒有標準答案的目標值，這裡只評相對的平均度/對比，不代表要往某個固定方向改。")

    return {
        "raw": {
            "dynamic_range": dynamic_range, "evenness_std": evenness_std,
            "melody_prominence": prominence, "sub_scores": sub,
        },
        "score_0_100": overall,
        "n": n_pairs,
        "notes_zh": notes_zh,
    }


# ========================================
# A3-4 奏法與踏板
# ========================================

def _sounding_offset(note: pd.Series) -> float | None:
    """聲音實際結束的時間：`perf_onset + perf_duration`（`perf_duration` 來自 `frame_offset`，
    踏板踩著時放鍵會延到踏板放開）。沒有 `perf_duration` 就退回 `key_offset`。"""
    if pd.notna(note.get("perf_duration")):
        return float(note["perf_onset"] + note["perf_duration"])
    return note.get("key_offset")


def _group_chords(g: pd.DataFrame, *, sounding: bool) -> list[dict]:
    """把同一手起音相差不到 `CHORD_ONSET_TOL_SEC` 的音合成一組（和弦）。
    以組內第一個音為基準（不是一個接一個串下去），避免慢速琶音被串成一整組。
    每組：`onset`＝最早起音、`end`＝組內音符結束時間的中位數、
    `ref_time`/`ref_duration`＝參考端的中位數（沒有就是 None）。"""
    groups: list[list[pd.Series]] = []
    for _, note in g.iterrows():
        if groups and note["perf_onset"] - groups[-1][0]["perf_onset"] < CHORD_ONSET_TOL_SEC:
            groups[-1].append(note)
        else:
            groups.append([note])

    def _median(values) -> float | None:
        vals = [float(v) for v in values if v is not None and pd.notna(v)]
        return float(np.median(vals)) if vals else None

    return [{
        "onset": float(notes[0]["perf_onset"]),
        "end": _median(_sounding_offset(n) if sounding else n.get("key_offset") for n in notes),
        "ref_time": _median(n.get("ref_time") for n in notes),
        "ref_duration": _median(n.get("ref_duration") for n in notes),
    } for notes in groups]


def compute_gate_ratios(pairs: pd.DataFrame, *, sounding: bool = False) -> pd.DataFrame:
    """同一手相鄰兩個起音之間的 legato gate ratio：`(前一組結束 − 後一組起音) / IOI`。
    回傳每一列是一個轉移，欄位 `hand`/`onset`（後一組的起音，方便依時間篩選）/
    `gate`/`ref_gate`（參考端算出來的對應比例，沒有參考時是 `None`）。
    `articulation()`（A3-4）跟 `expression_cues.extract_cues()`（B1）共用這支函式，
    不要各自算一次。

    和弦（2026-11-30 修正）：原本逐音計算，和弦裡幾乎同時按下的音（相差幾毫秒）也被當成
    「相鄰兩音」，IOI 接近 0 讓 gate 爆到上千，而且和弦內的轉移一律算成圓滑。現在先用
    `_group_chords()` 把同時按下的音合成一組，只算組與組之間的轉移；前一組的結束時間取
    組內中位數。見 `docs/audio_expression_articulation_followup_2026-11-30.md`。

    `sounding=True`：前一組的結束時間改用「聲音實際結束」（含踏板延音，見 `_sounding_offset`），
    對應國科會計畫書「奏法以相鄰兩音的重疊或空隙及踏板長度計算」。2026-11-30 加入：
    PercePiano 驗證（A6-3）發現只看手指放鍵的 gate 在同一段樂曲內幾乎沒有訊號（ρ≈0.07），
    懷疑是曲目幾乎全程踩踏板、聽到的長短由踏板決定。預設 `False` 維持原行為。
    """
    gate_rows = []
    for hand, group in pairs.groupby("hand"):
        g = group.sort_values("perf_onset").reset_index(drop=True)
        chords = _group_chords(g, sounding=sounding)
        for prev, curr in zip(chords, chords[1:]):
            ioi = curr["onset"] - prev["onset"]
            if ioi <= 0 or prev["end"] is None:
                continue
            gate = (prev["end"] - curr["onset"]) / ioi
            ref_gate = None
            # 沒有參考（`build_self_alignment()` 的退路，`ref_time` 全部是 None）時，
            # 這裡沒有東西可以比，`ref_gate` 保持 None。
            if prev["ref_time"] is not None and curr["ref_time"] is not None and prev["ref_duration"] is not None:
                ref_ioi = curr["ref_time"] - prev["ref_time"]
                if ref_ioi > 0:
                    ref_gate = (prev["ref_duration"] - ref_ioi) / ref_ioi
            gate_rows.append({"hand": hand, "onset": curr["onset"], "gate": gate, "ref_gate": ref_gate})
    return pd.DataFrame(gate_rows)


def _articulation_consistency_std(
    gate_df: pd.DataFrame, min_run: int = MIN_RUN_FOR_EVENNESS, rel_tol: float = DURATION_GROUP_REL_TOL,
) -> float | None:
    """2026-12-18 新增：`articulation()` 在沒有參考時的替代分數用——不是跟參考的圓滑/
    斷奏意圖比對（`gate_corr`），而是「同一種音型裡，圓滑/斷奏的選擇是不是穩定」。用
    相鄰轉移的起音間距（`onset` 的 diff，同一種音型通常間距相近）分組，跟
    `_group_runs_by_own_duration()` 同一種「自己跟自己比」的分組邏輯，只是比較對象換成
    轉移的起音間距，不是單一音符的演奏時值（`gate_df` 本身是轉移層級的資料，沒有
    單一音符的 duration 可以用）。回傳所有群的平均 `gate` 標準差；完全沒有夠長的群時
    回傳 `None`。
    """
    stds = []
    for _, group in gate_df.groupby("hand"):
        g = group.sort_values("onset").reset_index(drop=True)
        iois = g["onset"].diff().to_numpy()
        for start, end in _group_consecutive_by_similarity(iois, min_run, rel_tol):
            stds.append(float(g["gate"].iloc[start:end].std()))
    return float(np.mean(stds)) if stds else None


def normalize_pedal_curve(curve: list[tuple[float, int]]) -> list[tuple[float, int]]:
    """扣掉「沒踩時的基準值」再換回 0～127：`(值 − 基準) ÷ (127 − 基準) × 127`。

    2026-12-02 A6-4 發現：PianoVAM 的踏板感應器沒踩時數值不是 0（多在 43～60，57% 的錄音
    最小值 ≥ 32），半踏板門檻 32 會把整段當成踩著。基準值取整段最小值；PercePiano／ASAP
    的最小值都是 0，換算後不變。整段最小值就是 127（一直踩到底）時無法估計，不換算。
    見 `docs/audio_expression_phaseA6_4_report_2026-12-02.md` 第 4 節。
    """
    if not curve:
        return curve
    base = min(v for _, v in curve)
    if base <= 0 or base >= 127:
        return curve
    return [(t, int(round(max(0, v - base) * 127 / (127 - base)))) for t, v in curve]


def _pedal_intervals_from_curve(
    curve: list[tuple[float, int]], threshold: int, end_time: float,
) -> list[tuple[float, float]]:
    """CC64 曲線 → 值 ≥ `threshold` 的區間。結束時還踩著就收在 `end_time`。"""
    intervals, down_at = [], None
    for t, v in curve:
        if v >= threshold and down_at is None:
            down_at = t
        elif v < threshold and down_at is not None:
            intervals.append((down_at, t))
            down_at = None
    if down_at is not None:
        intervals.append((down_at, max(end_time, down_at)))
    return intervals


def _with_sounding_duration(pairs: pd.DataFrame, intervals: list[tuple[float, float]]) -> pd.DataFrame:
    """依踏板區間重算 `perf_duration`：放鍵時踏板踩著，聲音延到踏板放開。"""
    out = pairs.copy()
    ends = []
    for key_off in out["key_offset"]:
        end = key_off
        if pd.notna(key_off):
            for s, e in intervals:
                if s <= key_off <= e:
                    end = max(e, key_off)
                    break
        ends.append(end)
    out["perf_duration"] = pd.to_numeric(pd.Series(ends, index=out.index), errors="coerce") - out["perf_onset"]
    return out


def _pedal_depth_mean(curve: list[tuple[float, int]], start: float, end: float) -> float | None:
    """`[start, end]` 期間 CC64 值的時間加權平均（0～1）。沒有踏板事件 → 0（整段沒踩）。"""
    if end <= start:
        return None
    if not curve:
        return 0.0
    times = np.array([t for t, _ in curve])
    values = np.array([v for _, v in curve], dtype=float)
    edges = np.concatenate([[start], times[(times > start) & (times < end)], [end]])
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        i = np.searchsorted(times, a, side="right") - 1
        total += (values[i] if i >= 0 else 0.0) * (b - a)
    return float(total / (end - start) / 127.0)


def articulation(
    alignment: dict, pedal: list[tuple[float, float]] | None = None, *,
    pedal_curve: list[tuple[float, int]] | None = None,
) -> dict:
    """奏法與踏板描述。`pedal`：二值化踏板區間（`read_midi_pedal()`）；`pedal_curve`：
    CC64 原始連續值（`read_midi_pedal_curve()`），有給時（2026-12-02 起 `pipeline.py` 會給）
    先用 `normalize_pedal_curve()` 扣掉沒踩時的基準值，再：

    - 含踏板的奏法（`*_sounding`）改用半踏板門檻 `HALF_PEDAL_SOUNDING_THRESHOLD` 重算聲音結束
      時間，不再依賴 `perf_duration`。
    - 另算 `pedal_depth_mean`（踏板平均深度 0～1，整段沒踩 = 0），取代 `pedal_coverage`
      當作踏板回饋。

    兩者的 PercePiano 驗證見 `docs/pedal_metric_improvement_2026-12-02.md`、
    `docs/expression_metric_improvement_2026-12-02.md`。沒給 `pedal_curve` 時維持原行為。
    `score_0_100`（跟參考 gate 的相關性）兩種情況都只看手指版，不受影響。

    `has_reference=False`（`build_self_alignment()` 的退路）時，`gate_corr`（跟參考圓滑/
    斷奏意圖的相關性）永遠算不出來——2026-12-18 新增：改算 `consistency_std`，量「同類型
    音群裡，圓滑/斷奏的選擇穩不穩定」而不是「有沒有照樂譜的意圖彈」，兩者問的是不同的
    問題，不是同一個分數的替代計算方式；`has_reference=True` 時完全是原本的算法。
    """
    pairs = alignment["pairs"]
    pedal = pedal or []
    has_reference = bool(pairs["ref_time"].notna().any())

    gate_df = compute_gate_ratios(pairs)

    legato_fraction = mean_gate = gate_corr = consistency_std = None
    n_gate = len(gate_df)
    if n_gate:
        legato_fraction = float((gate_df["gate"] > 0).mean())
        mean_gate = float(gate_df["gate"].mean())
        if has_reference:
            valid_ref = gate_df.dropna(subset=["ref_gate"])
            if len(valid_ref) >= MIN_PAIRS_FOR_GATE_CORR and valid_ref["ref_gate"].nunique() > 1:
                rho, _ = stats.spearmanr(valid_ref["gate"], valid_ref["ref_gate"])
                gate_corr = float(rho) if not np.isnan(rho) else None
        else:
            consistency_std = _articulation_consistency_std(gate_df)

    # 含踏板版（實驗性，只放 raw，不影響 score_0_100）：見 `compute_gate_ratios(sounding=True)`。
    mean_gate_sounding = legato_fraction_sounding = pedal_depth_mean = None
    sounding_pairs = pairs
    if pedal_curve is not None and len(pairs):
        pedal_curve = normalize_pedal_curve(pedal_curve)
        perf_end = float(np.nanmax(pd.to_numeric(pairs["key_offset"], errors="coerce").fillna(pairs["perf_onset"])))
        half_pedal = _pedal_intervals_from_curve(pedal_curve, HALF_PEDAL_SOUNDING_THRESHOLD, perf_end)
        sounding_pairs = _with_sounding_duration(pairs, half_pedal)
        pedal_depth_mean = _pedal_depth_mean(pedal_curve, float(pairs["perf_onset"].min()), perf_end)
    sounding_df = compute_gate_ratios(sounding_pairs, sounding=True)
    if len(sounding_df):
        mean_gate_sounding = float(sounding_df["gate"].mean())
        legato_fraction_sounding = float((sounding_df["gate"] > 0).mean())

    pedal_coverage = None
    dissonance_flags: list[tuple[float, float, float]] = []
    if pedal and len(pairs):
        span = float(pairs["perf_onset"].max() - pairs["perf_onset"].min())
        if span > 0:
            pedal_coverage = sum(e - s for s, e in pedal) / span
        perf_end = pairs["perf_onset"] + pairs["perf_duration"].fillna(0.0)
        for s, e in pedal:
            overlapping = pairs[(pairs["perf_onset"] < e) & (perf_end > s)]
            if len(overlapping) >= 2:
                diss = _dissonance_score(overlapping["pitch"].tolist())
                if diss >= DISSONANCE_RISK_THRESHOLD:
                    dissonance_flags.append((s, e, diss))

    if gate_corr is not None:
        score = 100 * float(np.clip((gate_corr + 1) / 2, 0, 1))
    elif consistency_std is not None:
        score = 100 * float(np.clip(1 - consistency_std / ARTICULATION_CONSISTENCY_STD_BAD, 0, 1))
    else:
        score = None

    notes_zh = []
    if mean_gate is not None:
        style = "偏圓滑（legato）" if mean_gate > 0 else "偏斷奏（detached）"
        notes_zh.append(f"整體奏法{style}（{legato_fraction:.0%} 的轉移是重疊/圓滑的）。")
    else:
        notes_zh.append("沒有足夠的相鄰音符轉移可以評估奏法。")
    if pedal_curve is not None and legato_fraction_sounding is not None:
        notes_zh.append(f"算進踏板延音後，{legato_fraction_sounding:.0%} 的轉移聽起來是連著的。")
    if gate_corr is None:
        if has_reference:
            notes_zh.append("⚠️ 這份參考沒有足夠的音符時值變化可以比較，奏法只能描述實際彈法，不能判斷對錯。")
        elif consistency_std is not None:
            notes_zh.append(
                f"奏法一致性：同類型音群的圓滑/斷奏比例標準差 {consistency_std:.2f}"
                f"（沒有樂譜意圖可以比對「彈得對不對」，只看「彈得穩不穩」，建議 < {ARTICULATION_CONSISTENCY_STD_BAD:.1f}）。"
            )
        else:
            notes_zh.append("沒有足夠的相鄰轉移可以評估奏法一致性。")
    for s, e, diss in dissonance_flags[:3]:
        notes_zh.append(f"{_format_mmss(s)}–{_format_mmss(e)} 踏板期間音符不協和度偏高（{diss:.2f}），可能和聲混濁，考慮提早換踏板。")
    if pedal_depth_mean is not None:
        notes_zh.append(f"踏板平均深度 {pedal_depth_mean:.0%}（0% = 完全沒踩，100% = 一直踩到底；半踏板也算進去）。")
    elif pedal_coverage is not None:
        notes_zh.append(f"踏板覆蓋率 {pedal_coverage:.0%}（實驗性指標，僅供參考）。")

    return {
        "raw": {
            "mean_gate": mean_gate, "legato_fraction": legato_fraction, "gate_corr": gate_corr,
            "consistency_std": consistency_std,
            "mean_gate_sounding": mean_gate_sounding, "legato_fraction_sounding": legato_fraction_sounding,
            "pedal_coverage": pedal_coverage, "pedal_depth_mean": pedal_depth_mean,
            "n_dissonance_flags": len(dissonance_flags),
        },
        "score_0_100": score,
        "n": n_gate,
        "notes_zh": notes_zh,
    }


# ========================================
# A3-5 聲音總分
# ========================================

SOUND_SUB_WEIGHTS = {"note_accuracy": 0.35, "timing": 0.30, "dynamics": 0.20, "articulation": 0.15}  # 決策 D1 預設值


def sound_summary(
    note_accuracy_result: dict, timing_result: dict, dynamics_result: dict, articulation_result: dict,
) -> dict:
    sub_results = {
        "note_accuracy": note_accuracy_result, "timing": timing_result,
        "dynamics": dynamics_result, "articulation": articulation_result,
    }
    valid_scores = {k: v["score_0_100"] for k, v in sub_results.items() if v.get("score_0_100") is not None}
    overall = (
        sum(SOUND_SUB_WEIGHTS[k] * v for k, v in valid_scores.items()) / sum(SOUND_SUB_WEIGHTS[k] for k in valid_scores)
        if valid_scores else None
    )

    # 依「子分數嚴重度」排序（簡化版，見檔頭已知限制：沒有逐條建議的出現次數可用）。
    # `note_accuracy`/`timing` 沒有參考時會各自生出同一句「沒有提供練習參考」，用
    # dict 去重（保留第一次出現、嚴重度最高的那次），不要讓使用者看到重複的句子。
    seen: dict[str, float] = {}
    for key, result in sub_results.items():
        score = result.get("score_0_100")
        severity = (100 - score) if score is not None else 50.0
        for note in result.get("notes_zh", []):
            seen[note] = max(severity, seen.get(note, -1))
    candidates = sorted(seen.items(), key=lambda kv: -kv[1])
    advice_zh = [note for note, _ in candidates[:5]]

    return {
        "overall": overall,
        "sub": {k: v.get("score_0_100") for k, v in sub_results.items()},
        "advice_zh": advice_zh,
    }

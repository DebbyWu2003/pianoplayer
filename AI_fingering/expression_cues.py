"""Phase B1（聲音/情緒評分計劃 §5）：演奏表情線索萃取。

背景
----
Juslin 的 lens model：演奏者透過速度、力度、奏法、時間變化、起音等**表情線索**
把情緒傳給聽者，線索跟情緒的對應是機率性、彼此相關的。這裡把一段演奏切成幾個
片段，對每個片段算出這組表情線索，供 Phase B2/B3 跟情緒對照表比較。

方法
----
`extract_cues(alignment, pedal, *, segment="phrase"|"window", window_s=8.0)`：
每一列是一個片段，欄位見下表。

| 線索 | 定義 | 正規化方式 |
|---|---|---|
| tempo_ratio | 片段局部速度 ÷ 全曲 Theil–Sen 速度 | 跟整首「各片段局部速度比」的中位數再比一次 |
| level | 片段平均 velocity | 跟整首（各片段）中位數、IQR 做穩健 z-score |
| level_var | 片段 velocity 標準差 | 同上 |
| legato | 片段平均 legato gate ratio（複用 `sound_metrics.compute_gate_ratios()`） | 原值 |
| legato_var | 片段 legato gate ratio 標準差 | 原值 |
| timing_var | 片段時間殘差標準差（扣掉全曲 Theil–Sen 速度後，毫秒） | 原值（ms） |
| attack_sharpness | 片段 velocity p90 − 中位數 | 跟整首同一個量比值 |
| pedal_ratio | 片段被踏板覆蓋的時間比例 | 原值 |
| perf_arousal | 用 `expressive_pipeline.compute_local_arousal()`（跟樂譜端同一套權重，
  見 `docs/audio_expression_phaseB0_report_2026-10-30.md`）算出的逐音 arousal，
  片段內平均 | [-1, 1] |
| perf_energy | 片段「平均力度」與「速度」（1 ÷ tempo_ratio_raw）在整首各片段中的排名百分位平均，
  換成 [-1, 1]。2026-12-02 起 `pipeline.py` 的 arousal 曲線跟隨度改用這一欄 | [-1, 1] |

**片段劃分**：
- `segment="phrase"`（預設，`alignment["pairs"]` 有 `ref_time` 時才有效）：
  依參考端的小節號切段，每個小節是一段——**跟計劃書字面稍微不同**，計劃書寫
  「用 `expression_analysis._group_phrases()`」，但那支函式要吃「已經算好情緒
  標籤的小節序列」才能分組（見 B0 報告 §2），演奏資料沒有這種標籤。這裡改成
  直接依小節號切（計劃書同一句也寫「有小節…資訊時」，小節號本身就是一種可用
  的小節資訊），比套用 `_group_phrases()` 更直接、不需要先幫演奏算一套樂理標籤。
- `segment="window"`（沒有參考，或呼叫端指定時）：固定 `window_s` 秒、**不重疊**
  的視窗，覆蓋整首演奏（第一個音 onset 到最後一個音 onset 的範圍）。

⚠️ 已知限制
----
- 力度相關線索（`level`/`level_var`/`attack_sharpness`）都對**自己這次演奏**的
  基準做正規化（不同鍵盤 velocity 曲線不同，見計劃書 §2 原則 2），只能看相對變化，
  看不出「整首都偏大聲/偏小聲」。
- 片段數太少（< `MIN_SEGMENTS_FOR_NORMALIZATION`）時，z-score 的中位數/IQR 本身
  不可靠，正規化後的線索會是 `None`，不硬算。
- `perf_energy`（2026-12-02）：PercePiano 驗證「同一段譜、不同演奏者」時，平均力度＋速度
  跟專家「低→高能量」的 ρ 是 0.41，現行 `perf_arousal` 只有 0.22
  （`docs/expression_metric_improvement_2026-12-02.md`）。這裡套用在「同一首演奏的各小節之間」
  是同一個概念的延伸，這個用法本身沒有另外驗證過。`perf_arousal` 欄位保留不刪，方便比較。
- `perf_arousal` 的樂譜端對照（B3 會用到）本身效度不高（VGMIDI 驗證 r≈0.2，
  見 `docs/expressive_decode_report.md`），這裡只是先把演奏端的同款指標算出來，
  不代表這個數字本身準。

用法
----
    from performance_alignment import align_performance_to_reference
    from expression_cues import extract_cues

    alignment = align_performance_to_reference(detail_df, reference)
    cues = extract_cues(alignment, pedal)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from expressive_pipeline import compute_local_arousal
from sound_metrics import _fit_global_tempo, compute_gate_ratios

WINDOW_S_DEFAULT = 8.0
BEATS_PER_MEASURE = 4  # 跟 transcribe_notes.py 的固定 4/4 假設一致
MIN_PAIRS_FOR_LOCAL_TEMPO = 3  # 片段內配對數少於這個，不計算這個片段的局部速度
MIN_SEGMENTS_FOR_NORMALIZATION = 3  # 片段數少於這個，正規化（z-score/跟中位數比）不可靠


def _segments_by_measure(pairs: pd.DataFrame) -> list[tuple[float, float]]:
    """依參考端 `ref_time` 推算小節號（固定 4/4），每個小節切一段。`seg_start`/
    `seg_end` 用該小節內實際音符的 `perf_onset` 範圍，不是理論小節時間——這裡只
    關心「這一段演奏覆蓋哪個時間範圍」，拿來篩選同一段的其他資料（velocity/
    gate/arousal）。
    """
    df = pairs.dropna(subset=["ref_time"])
    if df.empty:
        return []
    measure = (df["ref_time"] // BEATS_PER_MEASURE).astype(int)
    segments = [
        (float(group["perf_onset"].min()), float(group["perf_onset"].max()))
        for _, group in df.groupby(measure)
    ]
    return sorted(segments, key=lambda s: s[0])


def _segments_by_window(pairs: pd.DataFrame, window_s: float) -> list[tuple[float, float]]:
    onsets = pairs["perf_onset"].dropna()
    if onsets.empty:
        return []
    start, end = float(onsets.min()), float(onsets.max())
    n_windows = max(1, int(np.ceil((end - start) / window_s)))
    return [(start + i * window_s, start + (i + 1) * window_s) for i in range(n_windows)]


def _arousal_per_note(pairs: pd.DataFrame) -> pd.DataFrame:
    """重用 `expressive_pipeline.compute_local_arousal()`：換欄位名餵進去
    （`onset_time`/`offset_time`/`onset_vel`/`temp_midi`，見 B0 報告 §1），
    不是複製一份公式，這樣才能保證跟樂譜端 arousal 用同一套權重。
    """
    df = pairs.dropna(subset=["perf_onset", "pitch", "velocity"]).copy()
    if df.empty:
        return pd.DataFrame({"onset": [], "arousal": []})
    df = df.sort_values("perf_onset")
    arousal_input = pd.DataFrame({
        "onset_time": df["perf_onset"],
        "offset_time": df["perf_onset"] + df["perf_duration"].fillna(0.0),
        "onset_vel": df["velocity"],
        "temp_midi": df["pitch"],
    }).reset_index(drop=True)
    arousal = compute_local_arousal(arousal_input)
    return pd.DataFrame({"onset": arousal_input["onset_time"].to_numpy(), "arousal": arousal})


def _robust_zscore(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    if len(valid) < MIN_SEGMENTS_FOR_NORMALIZATION:
        return pd.Series([None] * len(series), index=series.index, dtype=object)
    median = valid.median()
    iqr = stats.iqr(valid)
    if not iqr:
        return pd.Series([None] * len(series), index=series.index, dtype=object)
    return (series - median) / iqr


def _energy_from_level_and_speed(level: pd.Series, speed: pd.Series) -> pd.Series:
    """片段的力度、速度各自在整首內排名百分位，取平均後換成 [-1, 1]。
    速度缺值的片段只用力度；片段數 < 2 時排名沒有意義，全部回傳 None。"""
    if level.notna().sum() < 2:
        return pd.Series([None] * len(level), index=level.index, dtype=object)
    ranks = pd.concat([level.rank(pct=True), speed.rank(pct=True)], axis=1)
    return 2 * ranks.mean(axis=1, skipna=True) - 1


def extract_cues(
    alignment: dict, pedal: list[tuple[float, float]] | None = None, *,
    segment: str = "phrase", window_s: float = WINDOW_S_DEFAULT,
) -> pd.DataFrame:
    pairs = alignment["pairs"]
    pedal = pedal or []
    if len(pairs) == 0:
        return pd.DataFrame()

    pooled = pairs.sort_values("perf_onset").reset_index(drop=True)

    boundaries = (
        _segments_by_measure(pooled) if segment == "phrase" and pooled["ref_time"].notna().any()
        else _segments_by_window(pooled, window_s)
    )
    if not boundaries:
        return pd.DataFrame()

    fit = _fit_global_tempo(pooled)
    gate_df = compute_gate_ratios(pooled)
    arousal_df = _arousal_per_note(pooled)

    raw_rows = []
    for seg_start, seg_end in boundaries:
        seg_pairs = pooled[(pooled["perf_onset"] >= seg_start) & (pooled["perf_onset"] <= seg_end)]
        if seg_pairs.empty:
            continue

        tempo_ratio_raw = None
        if (
            fit is not None and len(seg_pairs) >= MIN_PAIRS_FOR_LOCAL_TEMPO
            and seg_pairs["ref_time"].notna().sum() >= MIN_PAIRS_FOR_LOCAL_TEMPO
            and seg_pairs["ref_time"].nunique() > 1
        ):
            global_a, _ = fit
            a_local, *_ = stats.theilslopes(seg_pairs["perf_onset"], seg_pairs["ref_time"])
            tempo_ratio_raw = (a_local / global_a) if global_a else None

        velocities = seg_pairs["velocity"].dropna()
        level_raw = float(velocities.mean()) if len(velocities) else None
        level_var_raw = float(velocities.std()) if len(velocities) > 1 else None
        attack_sharpness_raw = float(velocities.quantile(0.9) - velocities.median()) if len(velocities) else None

        seg_gate = gate_df[(gate_df["onset"] >= seg_start) & (gate_df["onset"] <= seg_end)]
        legato = float(seg_gate["gate"].mean()) if len(seg_gate) else None
        legato_var = float(seg_gate["gate"].std()) if len(seg_gate) > 1 else None

        timing_var = None
        if fit is not None:
            a, b = fit
            seg_ref = seg_pairs.dropna(subset=["ref_time"])
            if len(seg_ref) > 1:
                residual_ms = (seg_ref["perf_onset"] - (a * seg_ref["ref_time"] + b)) * 1000.0
                timing_var = float(residual_ms.std())

        pedal_ratio = None
        span = seg_end - seg_start
        if pedal and span > 0:
            covered = sum(max(0.0, min(e, seg_end) - max(s, seg_start)) for s, e in pedal)
            pedal_ratio = covered / span

        seg_arousal = arousal_df[(arousal_df["onset"] >= seg_start) & (arousal_df["onset"] <= seg_end)]
        perf_arousal = float(seg_arousal["arousal"].mean()) if len(seg_arousal) else None

        raw_rows.append({
            "seg_start": seg_start, "seg_end": seg_end,
            "tempo_ratio_raw": tempo_ratio_raw, "level_raw": level_raw, "level_var_raw": level_var_raw,
            "legato": legato, "legato_var": legato_var, "timing_var": timing_var,
            "attack_sharpness_raw": attack_sharpness_raw, "pedal_ratio": pedal_ratio,
            "perf_arousal": perf_arousal,
        })

    cues = pd.DataFrame(raw_rows)
    if cues.empty:
        return cues

    tempo_median = cues["tempo_ratio_raw"].dropna().median() if cues["tempo_ratio_raw"].notna().any() else None
    cues["tempo_ratio"] = (cues["tempo_ratio_raw"] / tempo_median) if tempo_median else None
    cues["level"] = _robust_zscore(cues["level_raw"])
    cues["level_var"] = _robust_zscore(cues["level_var_raw"])
    whole_attack_sharpness = float(pooled["velocity"].dropna().quantile(0.9) - pooled["velocity"].dropna().median()) \
        if pooled["velocity"].notna().any() else None
    cues["attack_sharpness"] = (
        cues["attack_sharpness_raw"] / whole_attack_sharpness if whole_attack_sharpness else None
    )
    speed = 1.0 / pd.to_numeric(cues["tempo_ratio_raw"], errors="coerce")
    cues["perf_energy"] = _energy_from_level_and_speed(
        pd.to_numeric(cues["level_raw"], errors="coerce"), speed)

    return cues[[
        "seg_start", "seg_end", "tempo_ratio", "level", "level_var", "legato", "legato_var",
        "timing_var", "attack_sharpness", "pedal_ratio", "perf_arousal", "perf_energy",
    ]]

"""奏法／力度／情緒能量／時間準確度指標改進試做（2026-12-02）。

接續 `validate_pedal_features.py`（踏板深度：同一段樂曲內 ρ 0.24 → 0.43）。做法相同：

1. 四項的候選指標與預期方向**在看結果前一次寫定**（`CANDIDATES`），不事後增減。
   四項一起規劃、一起跑，避免一項一項試、一直回頭看 test。
2. 段落沿用 `validate_pedal_features.split_segments()` 的同一個 dev／test 切分：
   只用 dev 挑指標，test 只用來報告。
3. 相關一律是「同一段樂曲內」排名，95% 區間以段落為單位做 cluster bootstrap。

候選指標（`*_base` 是目前系統用的版本，當對照組）：

奏法（Articulation_Short_Long，預期 +）
- art_base：mean_gate_sounding（聲音結束含踏板，踏板 ≥64 才算踩）。
- art_gate_t32：同上，但踏板 ≥32 就算踩著（半踏板也能讓聲音延續）。
- art_legato_t32：art_gate_t32 版本的「圓滑比例」（gate > 0 的轉移比例）。
- art_finger_plus_pedal：手指 gate（mean_gate）排名與踏板深度平均排名的平均。

力度（Dynamic_Little_dynamic_range_Large_dynamic_range，預期 +）
- dyn_base：所有音 velocity 的 p90−p10。
- dyn_melody_range：每個和弦只取最高音（旋律近似）的 p90−p10。
- dyn_smooth_range：每 1 秒的平均 velocity，取 p90−p10（樂句層次的強弱起伏）。
- dyn_melody_smooth_range：最高音、每 1 秒平均後的 p90−p10。
- dyn_std：所有音 velocity 的標準差。

情緒能量（Emotion_&_Mood_Low_Energy_High_Energy，預期 +）
- energy_base：perf_arousal（現行公式，所有音當一條旋律算，和弦內音距近 0 會被當成極快）。
- energy_arousal_chords：同一公式，但先把同時按下的音合成一組（取最高音、平均力度）。
- energy_mean_velocity：平均 velocity。
- energy_speed：整體速度（1 / 每拍秒數，跟同一段其他人比）。
- energy_vel_plus_speed：平均 velocity 排名與速度排名的平均。

時間準確度（Timing_Stable_Unstable，預期 +，數字越大越不穩）
- tim_base：每個音跟「整段平均速度」預測時間的中位絕對誤差（ms）。
- tim_local_residual：改成跟「前後 8 個音的局部速度」比，不把自然的快慢（rubato）算成誤差。
- tim_residual_beats：tim_base 除以每拍秒數（以拍為單位，不受整體快慢影響）。
- tim_chord_spread：譜上同時的音，實際按下的時間差（中位數，ms）。
- tim_evenness：同時值連續音群的 IOI 變異係數（現有 evenness_cv）。

用法：
    .venv/bin/python validate_expression_features.py            # 有快取就直接分析
    .venv/bin/python validate_expression_features.py --recompute
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

from expressive_pipeline import compute_local_arousal
from midi_note_reader import read_midi_as_notes
from performance_alignment import align_performance_to_reference
from sound_metrics import CHORD_ONSET_TOL_SEC, LOCAL_SLOPE_WINDOW, compute_gate_ratios, timing
from validate_pedal_features import pedal_features, read_pedal_curve, split_segments
from validate_percepiano import (
    PERF_DIR, _within_segment_ranks, index_score_files, load_labels, parse_name,
    read_performance_detail, read_score_reference, spearman_with_cluster_ci,
)

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES_CSV = os.path.join(HERE, "percepiano_expression_features.csv")
RESULTS_CSV = os.path.join(HERE, "percepiano_expression_results.csv")

ART = "Articulation_Short_Long"
DYN = "Dynamic_Little_dynamic_range_Large_dynamic_range"
ENERGY = "Emotion_&_Mood_Low_Energy_High_Energy"
TIM = "Timing_Stable_Unstable"

# (項目, 指標, 評分維度, 預期方向)——看結果前寫定。
CANDIDATES = [
    ("奏法", "art_base", ART, +1),
    ("奏法", "art_gate_t32", ART, +1),
    ("奏法", "art_legato_t32", ART, +1),
    ("奏法", "art_finger_plus_pedal", ART, +1),
    ("力度", "dyn_base", DYN, +1),
    ("力度", "dyn_melody_range", DYN, +1),
    ("力度", "dyn_smooth_range", DYN, +1),
    ("力度", "dyn_melody_smooth_range", DYN, +1),
    ("力度", "dyn_std", DYN, +1),
    ("情緒能量", "energy_base", ENERGY, +1),
    ("情緒能量", "energy_arousal_chords", ENERGY, +1),
    ("情緒能量", "energy_mean_velocity", ENERGY, +1),
    ("情緒能量", "energy_speed", ENERGY, +1),
    ("情緒能量", "energy_vel_plus_speed", ENERGY, +1),
    ("時間準確度", "tim_base", TIM, +1),
    ("時間準確度", "tim_local_residual", TIM, +1),
    ("時間準確度", "tim_residual_beats", TIM, +1),
    ("時間準確度", "tim_chord_spread", TIM, +1),
    ("時間準確度", "tim_evenness", TIM, +1),
]
# 合成指標：在「同一段樂曲內排名」之後，取兩個成分排名的平均。
COMPOSITES = {
    "art_finger_plus_pedal": ("art_finger_gate", "pedal_depth_mean"),
    "energy_vel_plus_speed": ("energy_mean_velocity", "energy_speed"),
}

HALF_PEDAL_THRESHOLD = 32
SMOOTH_BIN_SEC = 1.0


def _pedal_intervals(curve: list[tuple[float, int]], threshold: int) -> list[tuple[float, float]]:
    out, down_at, last = [], None, 0.0
    for t, v in curve:
        last = t
        if v >= threshold and down_at is None:
            down_at = t
        elif v < threshold and down_at is not None:
            out.append((down_at, t))
            down_at = None
    if down_at is not None:
        out.append((down_at, last))
    return out


def _with_pedal_threshold(pairs: pd.DataFrame, intervals: list[tuple[float, float]]) -> pd.DataFrame:
    """依新的踏板區間重算 `perf_duration`（聲音結束 = 放鍵時踏板踩著就延到踏板放開）。"""
    out = pairs.copy()
    ends = []
    for k in out["key_offset"]:
        end = k
        for s, e in intervals:
            if s <= k <= e:
                end = max(e, k)
                break
        ends.append(end)
    out["perf_duration"] = np.array(ends) - out["perf_onset"].to_numpy()
    return out


def _onset_groups(df: pd.DataFrame, onset_col: str) -> list[pd.DataFrame]:
    """起音相差不到 `CHORD_ONSET_TOL_SEC`（以組內第一個音為基準）的音合成一組。"""
    df = df.sort_values(onset_col).reset_index(drop=True)
    groups, start = [], 0
    for i in range(1, len(df) + 1):
        if i == len(df) or df.loc[i, onset_col] - df.loc[start, onset_col] >= CHORD_ONSET_TOL_SEC:
            groups.append(df.iloc[start:i])
            start = i
    return groups


def _range(x: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.percentile(x, 90) - np.percentile(x, 10)) if len(x) >= 3 else None


def _binned_mean(t: np.ndarray, v: np.ndarray) -> np.ndarray:
    bins = np.floor((t - t.min()) / SMOOTH_BIN_SEC).astype(int)
    return pd.Series(v).groupby(bins).mean().to_numpy()


def _local_residual_ms(pairs: pd.DataFrame) -> float | None:
    df = pairs.dropna(subset=["ref_time"]).sort_values("ref_time").reset_index(drop=True)
    n = len(df)
    if n < LOCAL_SLOPE_WINDOW:
        return None
    ref, perf = df["ref_time"].to_numpy(), df["perf_onset"].to_numpy()
    half = LOCAL_SLOPE_WINDOW // 2
    res = []
    for i in range(n):
        lo = min(max(0, i - half), n - LOCAL_SLOPE_WINDOW)
        w_ref, w_perf = ref[lo:lo + LOCAL_SLOPE_WINDOW], perf[lo:lo + LOCAL_SLOPE_WINDOW]
        if w_ref[-1] == w_ref[0]:
            continue
        a, b, *_ = stats.theilslopes(w_perf, w_ref)
        res.append(abs(perf[i] - (a * ref[i] + b)) * 1000)
    return float(np.median(res)) if res else None


def _chord_spread_ms(pairs: pd.DataFrame) -> float | None:
    spreads = [
        (g["perf_onset"].max() - g["perf_onset"].min()) * 1000
        for _, g in pairs.dropna(subset=["ref_time"]).groupby("ref_time") if len(g) >= 2
    ]
    return float(np.median(spreads)) if spreads else None


def _arousal_chords(notes: pd.DataFrame) -> float | None:
    rows = []
    for g in _onset_groups(notes, "onset"):
        top = g.loc[g["note"].idxmax()]
        rows.append({"onset_time": float(g["onset"].min()), "offset_time": float(g["frame_offset"].max()),
                     "onset_vel": float(g["velocity"].mean()), "temp_midi": float(top["note"])})
    if len(rows) < 10:
        return None
    return float(np.mean(compute_local_arousal(pd.DataFrame(rows))))


def expression_features(perf_path: str, score_path: str) -> dict:
    reference = read_score_reference(score_path)
    detail, _ = read_performance_detail(perf_path)
    pairs = align_performance_to_reference(detail, reference)["pairs"]
    notes = read_midi_as_notes(perf_path, with_pedal=True)
    curve = read_pedal_curve(perf_path)
    out: dict = {}

    # 奏法
    base = compute_gate_ratios(pairs, sounding=True)
    out["art_base"] = float(base["gate"].mean()) if len(base) else None
    finger = compute_gate_ratios(pairs, sounding=False)
    out["art_finger_gate"] = float(finger["gate"].mean()) if len(finger) else None
    half = compute_gate_ratios(_with_pedal_threshold(pairs, _pedal_intervals(curve, HALF_PEDAL_THRESHOLD)),
                               sounding=True)
    out["art_gate_t32"] = float(half["gate"].mean()) if len(half) else None
    out["art_legato_t32"] = float((half["gate"] > 0).mean()) if len(half) else None
    out["pedal_depth_mean"] = pedal_features(perf_path).get("pedal_depth_mean")

    # 力度
    vel = pairs.dropna(subset=["velocity"])
    out["dyn_base"] = _range(vel["velocity"])
    out["dyn_std"] = float(vel["velocity"].std()) if len(vel) >= 3 else None
    tops = pd.DataFrame([g.loc[g["pitch"].idxmax()] for g in _onset_groups(vel, "perf_onset")])
    out["dyn_melody_range"] = _range(tops["velocity"])
    out["dyn_smooth_range"] = _range(_binned_mean(vel["perf_onset"].to_numpy(), vel["velocity"].to_numpy()))
    out["dyn_melody_smooth_range"] = _range(
        _binned_mean(tops["perf_onset"].to_numpy(dtype=float), tops["velocity"].to_numpy(dtype=float)))

    # 情緒能量
    base_notes = read_midi_as_notes(perf_path)
    out["energy_base"] = float(np.mean(compute_local_arousal(pd.DataFrame({
        "onset_time": base_notes["onset"], "offset_time": base_notes["frame_offset"],
        "onset_vel": base_notes["velocity"], "temp_midi": base_notes["note"],
    }).sort_values("onset_time").reset_index(drop=True)))) if len(base_notes) >= 10 else None
    out["energy_arousal_chords"] = _arousal_chords(notes)
    out["energy_mean_velocity"] = float(notes["velocity"].mean())

    # 時間準確度
    tim = timing({"pairs": pairs})["raw"]
    a = tim.get("tempo_ratio_a")
    out["energy_speed"] = 1.0 / a if a else None
    out["tim_base"] = tim.get("median_abs_residual_ms")
    out["tim_residual_beats"] = tim["median_abs_residual_ms"] / 1000 / a if a and tim.get(
        "median_abs_residual_ms") is not None else None
    out["tim_local_residual"] = _local_residual_ms(pairs)
    out["tim_chord_spread"] = _chord_spread_ms(pairs)
    out["tim_evenness"] = tim.get("evenness_cv")
    return out


def compute_features(recompute: bool = False) -> pd.DataFrame:
    if os.path.exists(FEATURES_CSV) and not recompute:
        return pd.read_csv(FEATURES_CSV)
    scores = index_score_files()
    rows = []
    for path in sorted(glob.glob(os.path.join(PERF_DIR, "*.mid"))):
        stem = os.path.splitext(os.path.basename(path))[0].strip()
        info = parse_name(stem)
        if info is None or info["player"].startswith("Score"):
            continue
        score = scores.get((info["piece"], info["segment"]))
        if score is None:
            continue
        rows.append({"name": stem, **info, **expression_features(path, score)})
    df = pd.DataFrame(rows)
    df.to_csv(FEATURES_CSV, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    feats = compute_features(recompute=args.recompute)
    labels = load_labels()
    human = labels[~labels["is_score_rendition"]].drop(columns=["piece", "player", "segment"])
    merged = feats.merge(human, on="name", how="inner")
    split = split_segments(merged)
    merged["split"] = [split[(p, s)] for p, s in zip(merged["piece"], merged["segment"])]

    raw_cols = sorted({c[1] for c in CANDIDATES if c[1] not in COMPOSITES}
                      | {x for pair in COMPOSITES.values() for x in pair})
    label_cols = sorted({c[2] for c in CANDIDATES})
    rows = []
    for subset in ("dev", "test", "all"):
        data = merged if subset == "all" else merged[merged["split"] == subset]
        within = _within_segment_ranks(data, raw_cols + label_cols)
        for name, (x, y) in COMPOSITES.items():
            within[name] = within[[x, y]].mean(axis=1, skipna=False)
        for part, metric, label, sign in CANDIDATES:
            r = spearman_with_cluster_ci(within, metric, label)
            rows.append({"subset": subset, "part": part, "metric": metric, "label": label,
                         "expected_sign": sign, **r})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_CSV, index=False)

    print(f"演奏 {len(merged)} 筆")
    show = res.pivot_table(index=["part", "metric"], columns="subset", values="rho", sort=False)
    print(show[["dev", "test", "all"]].round(3).to_string())

    print("\n== 依 dev 挑選（方向需符合預期），在 test 上報告 ==")
    for part in dict.fromkeys(c[0] for c in CANDIDATES):
        dev = res[(res.subset == "dev") & (res.part == part)].copy()
        dev["signed"] = dev["rho"] * dev["expected_sign"]
        best = dev.sort_values("signed", ascending=False).iloc[0]["metric"]
        base = next(c[1] for c in CANDIDATES if c[0] == part)
        for m in dict.fromkeys((base, best)):
            t = res[(res.subset == "test") & (res.metric == m)].iloc[0]
            print(f"{part:6s} {m:26s} test ρ={t.rho:.3f} [{t.ci_low:.3f}, {t.ci_high:.3f}] n={t.n}")


if __name__ == "__main__":
    main()

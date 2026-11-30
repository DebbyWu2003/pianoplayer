"""Phase A6-3 + 計畫 3-2：用 PercePiano 專家評分驗證聲音指標與 arousal 判斷。

背景
----
`docs/audio_expression_scoring_plan_2026-10-29.md` A6-3：PercePiano（Park et al. 2024,
Sci Rep）有 1,202 段真人演奏 MIDI、19 個專家評分的感知維度，是聲音評分的主要外部效度證據。
2026-11-27 碩論決定沿用國科會計畫書的方法，計畫 3-2 另外要求用 PercePiano 的
「Low–High Energy」維度檢查 arousal 判斷方向（見 `TODO.md`）。

資料
----
官方 repo（MIT 授權）：https://github.com/JonghoKimSNU/PercePiano
放在跟 `pianoplayer` 並排的 `PercePiano/`（例：`Desktop/PercePiano`），或設環境變數
`PERCEPIANO_DIR`。用到：
- `virtuoso/data/all_2rounds/*.mid`：演奏 MIDI（單軌，無左右手資訊）
- `virtuoso/data/score_midi/*Score*.mid`：每個段落的樂譜 MIDI（照譜面時值）
- `labels/label_2round_mean_reg_19_with0_rm_highstd0.json`：每段 19 維專家評分平均（已除以 7）

檔名：`<曲名>_<N>bars_<演奏者>_<段落>.mid`，樂譜為 `<曲名>_<N>bars_Score_<段落>.mid`。
官方 README 寫成「段落_演奏者」，但官方 `labels/map_midi_to_label.py` 的 `get_segment()`
取最後一個欄位當段落、實際檔案也只有最後一欄能對上樂譜檔，這裡以程式和檔案為準。
標籤裡名稱含 `Score` 的是照譜面直接播放的版本（非真人），主分析排除。

方法（配對與方向在看結果前寫定，照計劃書「不要看完結果才挑」）
----
1. 樂譜 MIDI → 參考（`time`/`duration` 用拍數），演奏 MIDI → `detail`；兩邊都放進同一隻手
   （`Right`），因為演奏 MIDI 沒有左右手資訊。對齊用既有 `align_performance_to_reference()`，
   指標用既有 `sound_metrics`，arousal 用 B4-1 的 `compute_piece_arousal()`——不另寫一套。
2. 預先指定的配對見 `PAIRINGS`（指標、PercePiano 維度、預期方向）。PercePiano 每個維度
   1 = 左邊形容詞、7 = 右邊形容詞（例：Timing 1=穩定、7=不穩定）。
3. 兩種相關：
   - 整體（pooled）：所有演奏一起算 Spearman ρ——計劃書原本的寫法。
   - 段落內（within-segment）：每個段落內各自把指標和評分轉成排名百分位再合併計算，
     控制「不同曲子本來就不同」的干擾（PercePiano 152 段幾乎都是 Schubert D960，
     同一段由多人演奏，剛好可以這樣比）。
   95% 信賴區間用以段落為單位的 cluster bootstrap（同一段落的演奏不獨立）。

⚠️ 已知限制
----
- 單手合併對齊：旋律突出度（melody prominence）會變成「最高音 vs 其他音」的近似。
- PercePiano 的評分是聽音訊（MIDI 重新合成）打的，我們只看 MIDI 數值，音色類維度不比。
- 計劃書預期 ρ 不會很高（Dhiman 2026 的 symbolic baseline R² 只有 0.347），ρ≈0.3 就算有意義。

用法
----
    cd AI_fingering
    python validate_percepiano.py            # 算指標（有快取就跳過）+ 印結果 + 寫 CSV
    python validate_percepiano.py --recompute
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import mido
import numpy as np
import pandas as pd
from scipy import stats

from midi_note_reader import read_midi_as_notes, read_midi_pedal
from performance_alignment import align_performance_to_reference
from sound_metrics import articulation, dynamics, note_accuracy, sound_summary, timing
from validate_emotion_scoring import compute_piece_arousal

HERE = os.path.dirname(os.path.abspath(__file__))
PERCEPIANO_DIR = os.environ.get(
    "PERCEPIANO_DIR", os.path.normpath(os.path.join(HERE, "..", "..", "PercePiano"))
)
PERF_DIR = os.path.join(PERCEPIANO_DIR, "virtuoso", "data", "all_2rounds")
SCORE_DIR = os.path.join(PERCEPIANO_DIR, "virtuoso", "data", "score_midi")
LABEL_PATH = os.path.join(PERCEPIANO_DIR, "labels", "label_2round_mean_reg_19_with0_rm_highstd0.json")

METRICS_CSV = os.path.join(HERE, "percepiano_metrics.csv")
RESULTS_CSV = os.path.join(HERE, "percepiano_validation_results.csv")

# PercePiano README 表格順序（= total_2rounds.csv 的 Question 欄位順序）
LABEL_NAMES = [
    "Timing_Stable_Unstable",
    "Articulation_Short_Long",
    "Articulation_Soft_cushioned_Hard_solid",
    "Pedal_Sparse/dry_Saturated/wet",
    "Pedal_Clean_Blurred",
    "Timbre_Even_Colorful",
    "Timbre_Shallow_Rich",
    "Timbre_Bright_Dark",
    "Timbre_Soft_Loud",
    "Dynamic_Sophisticated/mellow_Raw/crude",
    "Dynamic_Little_dynamic_range_Large_dynamic_range",
    "Music_Making_Fast_paced_Slow_paced",
    "Music_Making_Flat_Spacious",
    "Music_Making_Disproportioned_Balanced",
    "Music_Making_Pure_Dramatic/expressive",
    "Emotion_&_Mood_Optimistic/pleasant_Dark",
    "Emotion_&_Mood_Low_Energy_High_Energy",
    "Emotion_&_Mood_Honest_Imaginative",
    "Interpretation_Unsatisfactory/doubtful_Convincing",
]

# (我們的指標, PercePiano 維度, 預期方向 +1/-1, 所屬部分)——看結果前寫定，不要事後增減。
PAIRINGS = [
    ("timing_median_abs_residual_ms", "Timing_Stable_Unstable", +1, "A 節奏"),
    ("timing_tempo_stability_cv", "Timing_Stable_Unstable", +1, "A 節奏"),
    ("timing_score", "Timing_Stable_Unstable", -1, "A 節奏"),
    ("dynamic_range", "Dynamic_Little_dynamic_range_Large_dynamic_range", +1, "A 力度"),
    ("legato_fraction", "Articulation_Short_Long", +1, "A 奏法"),
    ("mean_gate", "Articulation_Short_Long", +1, "A 奏法"),
    ("pedal_coverage", "Pedal_Sparse/dry_Saturated/wet", +1, "A 踏板"),
    ("pedal_coverage", "Pedal_Clean_Blurred", +1, "A 踏板"),
    ("n_dissonance_flags", "Pedal_Clean_Blurred", +1, "A 踏板"),
    ("perf_arousal", "Emotion_&_Mood_Low_Energy_High_Energy", +1, "B 情緒（計畫 3-2）"),
]

# 事後加入（看過 PAIRINGS 結果之後，2026-11-30）：奏法改用「聲音實際結束」（含踏板延音）
# 算 gate，對應計畫書「奏法以相鄰兩音的重疊或空隙及踏板長度計算」。理由見
# `sound_metrics.compute_gate_ratios(sounding=True)`。跟 PAIRINGS 分開報告，論文要寫明是事後分析。
EXPLORATORY_PAIRINGS = [
    ("legato_fraction_sounding", "Articulation_Short_Long", +1, "A 奏法（含踏板，事後）"),
    ("mean_gate_sounding", "Articulation_Short_Long", +1, "A 奏法（含踏板，事後）"),
]

N_BOOTSTRAP = 2000
MIN_PERFS_PER_SEGMENT = 3  # 段落內相關：一個段落少於這麼多筆演奏就不納入
RNG_SEED = 0

_NAME_RE = re.compile(r"^(?P<piece>.+_\d+bars)_(?P<player>[^_]+)_(?P<segment>\d+)$")


# ========================================
# 讀資料
# ========================================

def parse_name(stem: str) -> dict | None:
    """`Schubert_D960_mv2_8bars_3_07` → piece/player/segment；樂譜版本 player 為 Score/Score2。"""
    m = _NAME_RE.match(stem.strip())
    if not m:
        return None
    return {"piece": m["piece"], "player": m["player"], "segment": int(m["segment"])}


def index_score_files(score_dir: str = SCORE_DIR) -> dict[tuple[str, int], str]:
    """(piece, segment) → 樂譜 MIDI 路徑。同一段同時有 `Score` 和 `Score2` 時用 `Score`。"""
    index: dict[tuple[str, int], str] = {}
    for path in sorted(glob.glob(os.path.join(score_dir, "*.mid"))):
        info = parse_name(os.path.splitext(os.path.basename(path))[0])
        if info is None or not info["player"].startswith("Score"):
            continue
        key = (info["piece"], info["segment"])
        if key not in index or info["player"] == "Score":
            index[key] = path
    return index


def read_score_reference(path: str) -> dict:
    """樂譜 MIDI → `reference`（`time`/`duration` 以拍數表示，跟 `reference_fingering.json`
    同單位）。所有音放進 `right`，因為演奏端沒有左右手資訊（見檔頭限制）。"""
    mid = mido.MidiFile(path)
    tpb = mid.ticks_per_beat
    notes = []
    for track in mid.tracks:
        tick = 0
        open_notes: dict[int, int] = {}
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if msg.note in open_notes:
                    start = open_notes.pop(msg.note)
                    notes.append((start, tick, msg.note))
                open_notes[msg.note] = tick
            elif msg.type in ("note_off", "note_on") and msg.note in open_notes:
                start = open_notes.pop(msg.note)
                notes.append((start, tick, msg.note))
    notes.sort()
    ref = [
        {"pitch": int(p), "time": s / tpb, "beat": s / tpb, "duration": (e - s) / tpb, "finger": 0}
        for s, e, p in notes
    ]
    return {"right": ref, "left": []}


def read_performance_detail(path: str) -> tuple[pd.DataFrame, list[tuple[float, float]]]:
    notes = read_midi_as_notes(path, with_pedal=True)
    detail = pd.DataFrame({
        "hand": "Right",
        "onset": notes["onset"],
        "midi_note": notes["note"],
        "real_finger": np.nan,
        "velocity": notes["velocity"],
        "key_offset": notes["key_offset"],
        "frame_offset": notes["frame_offset"],
    })
    return detail, read_midi_pedal(path)


def load_labels(path: str = LABEL_PATH) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    rows = []
    for key, values in raw.items():
        info = parse_name(key)
        if info is None:
            continue
        row = {"name": key.strip(), **info, "is_score_rendition": info["player"].startswith("Score")}
        row.update({name: float(v) * 7 for name, v in zip(LABEL_NAMES, values[:19])})  # 還原成 1–7
        rows.append(row)
    return pd.DataFrame(rows)


# ========================================
# 算指標
# ========================================

def score_performance(perf_path: str, score_path: str) -> dict:
    reference = read_score_reference(score_path)
    detail, pedal = read_performance_detail(perf_path)
    alignment = align_performance_to_reference(detail, reference)
    acc = note_accuracy(alignment)
    tim = timing(alignment)
    dyn = dynamics(alignment, reference)
    art = articulation(alignment, pedal=pedal)
    summary = sound_summary(acc, tim, dyn, art)
    return {
        "n_perf_notes": len(detail),
        "n_ref_notes": len(reference["right"]),
        "n_pairs": len(alignment["pairs"]),
        "note_f1": acc["raw"].get("f1"),
        "note_accuracy_score": acc["score_0_100"],
        "timing_median_abs_residual_ms": tim["raw"].get("median_abs_residual_ms"),
        "timing_tempo_stability_cv": tim["raw"].get("tempo_stability_cv"),
        "timing_evenness_cv": tim["raw"].get("evenness_cv"),
        "timing_score": tim["score_0_100"],
        "dynamic_range": dyn["raw"].get("dynamic_range"),
        "dynamics_evenness_std": dyn["raw"].get("evenness_std"),
        "dynamics_score": dyn["score_0_100"],
        "legato_fraction": art["raw"].get("legato_fraction"),
        "mean_gate": art["raw"].get("mean_gate"),
        "legato_fraction_sounding": art["raw"].get("legato_fraction_sounding"),
        "mean_gate_sounding": art["raw"].get("mean_gate_sounding"),
        "pedal_coverage": art["raw"].get("pedal_coverage"),
        "n_dissonance_flags": art["raw"].get("n_dissonance_flags"),
        "articulation_score": art["score_0_100"],
        "sound_overall": summary["overall"],
        "perf_arousal": compute_piece_arousal(perf_path),
    }


def compute_all_metrics(recompute: bool = False) -> pd.DataFrame:
    if os.path.exists(METRICS_CSV) and not recompute:
        return pd.read_csv(METRICS_CSV)
    score_index = index_score_files()
    rows = []
    perf_paths = sorted(glob.glob(os.path.join(PERF_DIR, "*.mid")))
    for i, path in enumerate(perf_paths, 1):
        stem = os.path.splitext(os.path.basename(path))[0].strip()
        info = parse_name(stem)
        if info is None or info["player"].startswith("Score"):
            continue
        score_path = score_index.get((info["piece"], info["segment"]))
        row = {"name": stem, **info, "score_file": os.path.basename(score_path) if score_path else None}
        if score_path:
            try:
                row.update(score_performance(path, score_path))
            except Exception as exc:  # 照實記錄失敗的檔案，不要整批中斷
                row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        if i % 100 == 0:
            print(f"  {i}/{len(perf_paths)}")
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_CSV, index=False)
    return df


# ========================================
# 統計
# ========================================

def _within_segment_ranks(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """每個 (piece, segment) 內把各欄轉成 0–1 的排名百分位。"""
    out = df.copy()
    groups = out.groupby(["piece", "segment"])
    sizes = groups[cols[0]].transform("size")
    out = out[sizes >= MIN_PERFS_PER_SEGMENT].copy()
    for c in cols:
        out[c] = out.groupby(["piece", "segment"])[c].rank(pct=True)
    return out


def spearman_with_cluster_ci(
    df: pd.DataFrame, x: str, y: str, *, n_boot: int = N_BOOTSTRAP, seed: int = RNG_SEED,
) -> dict:
    """Spearman ρ + 以段落為單位重抽的 95% bootstrap 區間。"""
    data = df[[x, y, "piece", "segment"]].dropna()
    n = len(data)
    if n < 10 or data[x].nunique() < 3:
        return {"n": n, "rho": None, "p": None, "ci_low": None, "ci_high": None, "n_segments": 0}
    rho, p = stats.spearmanr(data[x], data[y])
    clusters = [g for _, g in data.groupby(["piece", "segment"])]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(clusters), size=len(clusters))
        sample = pd.concat([clusters[i] for i in pick])
        if sample[x].nunique() < 3:
            continue
        r, _ = stats.spearmanr(sample[x], sample[y])
        if not np.isnan(r):
            boots.append(r)
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return {"n": n, "rho": float(rho), "p": float(p), "ci_low": float(lo), "ci_high": float(hi),
            "n_segments": len(clusters)}


def run_validation(metrics: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    human = labels[~labels["is_score_rendition"]].drop(columns=["piece", "player", "segment"])
    merged = metrics.merge(human, on="name", how="inner")
    all_pairings = [(*p, True) for p in PAIRINGS] + [
        (*p, False) for p in EXPLORATORY_PAIRINGS if p[0] in merged.columns
    ]
    metric_cols = sorted({p[0] for p in all_pairings})
    label_cols = sorted({p[1] for p in all_pairings})
    within = _within_segment_ranks(merged, metric_cols + label_cols)

    rows = []
    for metric, label, expected, part, prespecified in all_pairings:
        for level, data in (("pooled", merged), ("within_segment", within)):
            r = spearman_with_cluster_ci(data, metric, label)
            agrees = None
            if r["rho"] is not None:
                agrees = bool(np.sign(r["rho"]) == expected)
            sig = r["ci_low"] is not None and not np.isnan(r["ci_low"]) and (
                (expected > 0 and r["ci_low"] > 0) or (expected < 0 and r["ci_high"] < 0)
            )
            rows.append({"part": part, "prespecified": prespecified,
                         "metric": metric, "label": label, "expected_sign": expected,
                         "level": level, **r, "direction_ok": agrees, "ci_excludes_0_in_expected_dir": sig})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    if not os.path.isdir(PERF_DIR):
        raise SystemExit(f"找不到 PercePiano 資料：{PERF_DIR}（設 PERCEPIANO_DIR 或把 repo 放在 pianoplayer 旁邊）")

    metrics = compute_all_metrics(recompute=args.recompute)
    labels = load_labels()
    ok = metrics[metrics.get("error").isna()] if "error" in metrics else metrics
    print(f"演奏 {len(metrics)} 筆；對到樂譜 {metrics['score_file'].notna().sum()} 筆；"
          f"計算失敗 {len(metrics) - len(ok)} 筆")
    print(f"音符 F1 中位數 {ok['note_f1'].median():.3f}（對齊品質檢查）")

    results = run_validation(ok, labels)
    results.to_csv(RESULTS_CSV, index=False)
    pd.set_option("display.width", 200)
    show = results[["part", "metric", "label", "level", "n", "rho", "ci_low", "ci_high", "direction_ok",
                    "ci_excludes_0_in_expected_dir"]].copy()
    show["label"] = show["label"].str.slice(0, 32)
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Phase A6-4（計畫 3-1 驗證③）：職業（ASAP）vs 業餘（PianoVAM）已知群組比較（2026-12-02）。

計畫書定稿（`nstc_draft/CM03_2_方法_第一年.md` 3-1）：「職業演奏（ASAP）的分數應優於業餘演奏
（PianoVAM），由於 PianoVAM 無樂譜，此比較只用力度變化與奏法等不需樂譜的指標。」

資料（都不進 git）：
- ASAP：`~/Desktop/asap-dataset`（GitHub fosfrancesco/asap-dataset，CC BY-NC-SA 4.0），
  1,067 段職業演奏（MAESTRO／Yamaha e-Competition），用 `metadata.csv` 的 `midi_performance`。
- PianoVAM v1.2：`~/Desktop/PianoVAM`（Hugging Face PianoVAM/PianoVAM_v1，CC BY-NC 4.0），
  107 段 MIDI＋`metadata.json`。全部是非音樂科系演奏者的日常練習（DailyPractice），
  10 位演奏者，自評 Beginner／Intermediate／Advanced。

看結果前寫定的設計（不事後增減）：
1. 單位是一段錄音。每段錄音從第一個音起切成不重疊的 30 秒視窗（至少 20 個音才算），
   每個視窗算指標，取各視窗中位數，避免錄音長短（PianoVAM 常是 10 分鐘練習）影響。
2. 指標（都不需要樂譜；左右手合併成一條，跟 PercePiano 驗證一樣）：
   有方向假設：
   - dynamic_range：velocity p90−p10（`sound_metrics.dynamics()` 同定義）。職業 > 業餘。
   - stops_per_min：相鄰起音間隔 > 2 秒的次數／分鐘（中斷、停下來重彈）。職業 < 業餘。
   只描述、不判斷好壞（沒有樂譜就無法判斷奏法「對不對」）：
   - legato_fraction_sounding：含半踏板（≥32）的圓滑比例（A6 改進後的系統奏法指標）。
   - pedal_depth_mean：踏板平均深度（0～1）。
   - mean_velocity：平均力度（看兩台琴的力度刻度差多少）。
3. 比較（95% 區間一律以「演奏者」為單位做 cluster bootstrap 2,000 次）：
   - 主要 A：ASAP vs PianoVAM，Cliff's delta（> 0 = 職業比較大）。
   - 主要 B：只在 PianoVAM 內，演奏者程度（初級 1、中級 2、高級 3）與指標的 Spearman ρ。
     同一套錄音設備，不受兩台琴力度刻度不同的影響。
   - 敏感度：ASAP 只留 PianoVAM 也有的作曲家，再比一次 A。
   - 排除：PianoVAM 四手聯彈 1 段。

已知混淆（看結果前就知道的）：兩份資料錄音的鋼琴不同，力度刻度不一定一致；
ASAP 是比賽演出、PianoVAM 是日常練習（停頓次數一部分反映的是「練習 vs 演出」）。

用法：
    .venv/bin/python validate_pro_vs_amateur.py            # 有快取就直接分析
    .venv/bin/python validate_pro_vs_amateur.py --recompute
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from midi_note_reader import read_midi_as_notes, read_midi_pedal_curve
from sound_metrics import (
    HALF_PEDAL_SOUNDING_THRESHOLD, _pedal_depth_mean, _pedal_intervals_from_curve,
    _with_sounding_duration, compute_gate_ratios, normalize_pedal_curve,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ASAP_DIR = os.environ.get("ASAP_DIR", os.path.expanduser("~/Desktop/asap-dataset"))
PIANOVAM_DIR = os.environ.get("PIANOVAM_DIR", os.path.expanduser("~/Desktop/PianoVAM"))
FEATURES_CSV = os.path.join(HERE, "pro_vs_amateur_features.csv")
RESULTS_CSV = os.path.join(HERE, "pro_vs_amateur_results.csv")

WINDOW_S = 30.0
MIN_NOTES_PER_WINDOW = 20
STOP_GAP_S = 2.0
N_BOOTSTRAP = 2000
RNG_SEED = 0
SKILL_RANK = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}

# (指標, 預期方向：+1 職業／程度高比較大，-1 比較小，0 只描述)
METRICS = [
    ("dynamic_range", +1),
    ("stops_per_min", -1),
    ("legato_fraction_sounding", 0),
    ("pedal_depth_mean", 0),
    ("mean_velocity", 0),
]

# 作曲家名稱對照：PianoVAM 寫法 → ASAP 資料夾名稱（敏感度分析用）
PIANOVAM_COMPOSER_TO_ASAP = {
    "J. S. Bach": "Bach", "L. Beethoven": "Beethoven", "F. Chopin": "Chopin", "W. A. Mozart": "Mozart",
    "R. Schumann": "Schumann", "S. Rachmaninoff": "Rachmaninoff", "M. Ravel": "Ravel",
    "F. Liszt": "Liszt", "F. Schubert": "Schubert", "J. Haydn": "Haydn", "C. Debussy": "Debussy",
    "J. Brahms": "Brahms", "S. Prokofiev": "Prokofiev", "A. Scriabin": "Scriabin",
    # metadata.json 裡同一位作曲家的其他寫法
    "Beethoven": "Beethoven", "L.V. Beethoven": "Beethoven", "L. V. Beethoven": "Beethoven",
    "Debussy": "Debussy", "R. Schubert": "Schubert", "N/A [Mozart]": "Mozart",
}


def _window_metrics(notes: pd.DataFrame, curve: list[tuple[float, int]], start: float, end: float) -> dict | None:
    w = notes[(notes["onset"] >= start) & (notes["onset"] < end)]
    if len(w) < MIN_NOTES_PER_WINDOW:
        return None
    vel = w["velocity"].to_numpy(dtype=float)
    onsets = np.sort(w["onset"].to_numpy())
    gaps = np.diff(onsets)
    pairs = pd.DataFrame({
        "hand": "Right", "perf_onset": w["onset"].to_numpy(), "key_offset": w["key_offset"].to_numpy(),
        "perf_duration": (w["key_offset"] - w["onset"]).to_numpy(), "pitch": w["note"].to_numpy(),
        "ref_time": None, "ref_duration": None,
    })
    key_end = float(w["key_offset"].max())
    half = _pedal_intervals_from_curve(curve, HALF_PEDAL_SOUNDING_THRESHOLD, key_end)
    gates = compute_gate_ratios(_with_sounding_duration(pairs, half), sounding=True)
    return {
        "dynamic_range": float(np.percentile(vel, 90) - np.percentile(vel, 10)),
        "stops_per_min": float((gaps > STOP_GAP_S).sum() / ((end - start) / 60.0)),
        "legato_fraction_sounding": float((gates["gate"] > 0).mean()) if len(gates) else np.nan,
        "pedal_depth_mean": _pedal_depth_mean(curve, start, end),
        "mean_velocity": float(vel.mean()),
    }


def recording_metrics(path: str) -> dict:
    notes = read_midi_as_notes(path)
    # 2026-12-02 事後加入（看過第一次結果後）：PianoVAM 踏板沒踩時數值不是 0，先扣掉基準值。
    # 只影響只描述的踏板深度、圓滑比例；有方向假設的力度幅度、停頓次數不受影響。
    curve = normalize_pedal_curve(read_midi_pedal_curve(path))
    if notes.empty:
        return {"n_windows": 0}
    t0, t1 = float(notes["onset"].min()), float(notes["onset"].max())
    rows = []
    start = t0
    while start < t1:
        end = start + WINDOW_S
        if end > t1 and rows:  # 最後不足 30 秒的尾巴不算（除非整段不到 30 秒）
            break
        m = _window_metrics(notes, curve, start, end)
        if m is not None:
            rows.append(m)
        start = end
    if not rows:
        return {"n_windows": 0}
    df = pd.DataFrame(rows)
    return {"n_windows": len(df), "duration_s": t1 - t0, **{c: float(df[c].median()) for c in df.columns}}


def asap_performer(stem: str) -> str:
    m = re.match(r"^([A-Za-z]+?)\d", stem)
    return m.group(1) if m else stem


def list_recordings() -> pd.DataFrame:
    rows = []
    meta = pd.read_csv(os.path.join(ASAP_DIR, "metadata.csv"))
    for _, r in meta.iterrows():
        stem = os.path.splitext(os.path.basename(r["midi_performance"]))[0]
        rows.append({"dataset": "ASAP", "path": os.path.join(ASAP_DIR, r["midi_performance"]),
                     "composer": r["composer"], "performer": "asap_" + asap_performer(stem),
                     "skill": "Professional", "skill_rank": 4})
    with open(os.path.join(PIANOVAM_DIR, "metadata.json"), encoding="utf-8") as f:
        pv = json.load(f)
    for item in pv.values():
        if item.get("performance_method") != "Solo":
            continue
        rows.append({"dataset": "PianoVAM", "path": os.path.join(PIANOVAM_DIR, "MIDI", f"{item['record_time']}.mid"),
                     "composer": PIANOVAM_COMPOSER_TO_ASAP.get(item["composer"], item["composer"]),
                     "performer": "pv_" + item["P1_name"].lower(), "skill": item["P1_skill"],
                     "skill_rank": SKILL_RANK[item["P1_skill"]]})
    return pd.DataFrame(rows)


def compute_features(recompute: bool = False) -> pd.DataFrame:
    if os.path.exists(FEATURES_CSV) and not recompute:
        return pd.read_csv(FEATURES_CSV)
    recs = list_recordings()
    with ProcessPoolExecutor() as pool:
        feats = list(pool.map(recording_metrics, recs["path"], chunksize=8))
    df = pd.concat([recs.reset_index(drop=True), pd.DataFrame(feats)], axis=1)
    df["path"] = df["path"].str.replace(os.path.expanduser("~"), "~", regex=False)
    df.to_csv(FEATURES_CSV, index=False)
    return df


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) − P(a < b)。"""
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def _cluster_boot(df: pd.DataFrame, fn, seed: int = RNG_SEED) -> tuple[float, float]:
    """以演奏者為單位重抽：兩組各自在自己的演奏者裡重抽，避免一組被抽光。"""
    rng = np.random.default_rng(seed)
    groups = {g: [d for _, d in sub.groupby("performer")] for g, sub in df.groupby("group")}
    vals = []
    for _ in range(N_BOOTSTRAP):
        parts = []
        for clusters in groups.values():
            pick = rng.integers(0, len(clusters), size=len(clusters))
            parts.extend(clusters[i] for i in pick)
        v = fn(pd.concat(parts))
        if v is not None and not np.isnan(v):
            vals.append(v)
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


def compare_groups(df: pd.DataFrame, metric: str) -> dict:
    data = df.dropna(subset=[metric])
    pro, ama = data[data.group == "pro"][metric].to_numpy(), data[data.group == "amateur"][metric].to_numpy()
    if len(pro) < 3 or len(ama) < 3:
        return {}
    fn = lambda d: cliffs_delta(d[d.group == "pro"][metric].to_numpy(), d[d.group == "amateur"][metric].to_numpy())
    lo, hi = _cluster_boot(data, fn)
    return {"n_pro": len(pro), "n_amateur": len(ama),
            "n_pro_performers": data[data.group == "pro"].performer.nunique(),
            "n_amateur_performers": data[data.group == "amateur"].performer.nunique(),
            "median_pro": float(np.median(pro)), "median_amateur": float(np.median(ama)),
            "effect": cliffs_delta(pro, ama), "ci_low": lo, "ci_high": hi}


def skill_trend(df: pd.DataFrame, metric: str) -> dict:
    data = df.dropna(subset=[metric]).assign(group="all")
    if len(data) < 5:
        return {}
    fn = lambda d: stats.spearmanr(d["skill_rank"], d[metric])[0]
    lo, hi = _cluster_boot(data, fn)
    med = data.groupby("skill")[metric].median()
    return {"n": len(data), "n_performers": data.performer.nunique(), "effect": float(fn(data)),
            "ci_low": lo, "ci_high": hi,
            **{f"median_{k.lower()}": float(v) for k, v in med.items()}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    df = compute_features(recompute=args.recompute)
    df = df[df["n_windows"] > 0].copy()
    df["group"] = np.where(df["dataset"] == "ASAP", "pro", "amateur")
    pv_composers = set(df.loc[df.dataset == "PianoVAM", "composer"])
    matched = df[(df.dataset == "PianoVAM") | df.composer.isin(pv_composers)]

    rows = []
    for metric, sign in METRICS:
        for analysis, data, fn in (
            ("A 職業 vs 業餘", df, compare_groups),
            ("A' 同作曲家", matched, compare_groups),
            ("B PianoVAM 內程度趨勢", df[df.dataset == "PianoVAM"], skill_trend),
        ):
            r = fn(data, metric)
            if not r:
                continue
            ok = None
            if sign != 0:
                ok = bool((sign > 0 and r["ci_low"] > 0) or (sign < 0 and r["ci_high"] < 0))
            rows.append({"analysis": analysis, "metric": metric, "expected_sign": sign, **r,
                         "supports_hypothesis": ok})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_CSV, index=False)

    print(f"錄音：ASAP {int((df.dataset == 'ASAP').sum())} 段／{df[df.dataset == 'ASAP'].performer.nunique()} 人；"
          f"PianoVAM {int((df.dataset == 'PianoVAM').sum())} 段／{df[df.dataset == 'PianoVAM'].performer.nunique()} 人；"
          f"同作曲家子集 ASAP {int((matched.dataset == 'ASAP').sum())} 段")
    cols = ["analysis", "metric", "expected_sign", "effect", "ci_low", "ci_high",
            "median_pro", "median_amateur", "median_beginner", "median_intermediate", "median_advanced",
            "supports_hypothesis"]
    print(res[[c for c in cols if c in res.columns]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

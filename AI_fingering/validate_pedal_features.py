"""踏板指標改進試做（2026-12-02）：在 PercePiano 上比較幾種踏板指標跟專家評分的一致程度。

背景：A6-3 的 `pedal_coverage`（CC64 二值化後的踩踏時間比例）在同一段樂曲內只有
ρ≈0.22～0.23，但專家彼此在這兩個維度上很一致（估計上限約 0.83～0.85），
代表指標太粗，不是專家評分太亂。

防止「看答案挑指標」：
1. 候選指標與預期方向在看結果前寫在 `CANDIDATES`（不事後增減）。
2. 段落（piece, segment）固定亂數切成 dev／test 兩半：只看 dev 決定要用哪一個，
   test 只用來報告最後的數字。全部資料的結果也印出，但只當參考。

候選指標（都不需要跟樂譜對齊，只讀演奏 MIDI）：
- pedal_coverage：A6-3 原指標（對照組）。
- pedal_coverage_fixed：同上，但完全沒踩踏板的演奏記 0（原本記成空值、被排除）。
- pedal_depth_mean：CC64 連續值（0～127，含半踏板）在整段時間上的加權平均，/127。
- sustain_extension：踏板讓音符多響的時間比例 = Σ(聲音結束−起音) / Σ(放鍵−起音) − 1。
- pedal_extra_pc：只因踏板而還在響的音級數（時間平均）＝含踏板的同時發聲音級數 − 手指按著的音級數。
- pedal_changes_per_sec：每秒放開踏板（CC64 由 ≥64 降到 <64）的次數。換得越勤，預期越「乾、清晰」。

用法：
    .venv/bin/python validate_pedal_features.py
"""

from __future__ import annotations

import glob
import os

import mido
import numpy as np
import pandas as pd

from midi_note_reader import PEDAL_CC, PEDAL_DOWN_THRESHOLD, read_midi_as_notes, read_midi_pedal
from validate_percepiano import (
    PERF_DIR, _within_segment_ranks, load_labels, parse_name, spearman_with_cluster_ci,
)

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES_CSV = os.path.join(HERE, "percepiano_pedal_features.csv")
RESULTS_CSV = os.path.join(HERE, "percepiano_pedal_results.csv")

WET = "Pedal_Sparse/dry_Saturated/wet"
BLUR = "Pedal_Clean_Blurred"

# (指標, 評分維度, 預期方向)——看結果前寫定。
CANDIDATES = [
    (f, lab, +1)
    for f in ("pedal_coverage", "pedal_coverage_fixed", "pedal_depth_mean",
              "sustain_extension", "pedal_extra_pc")
    for lab in (WET, BLUR)
] + [("pedal_changes_per_sec", WET, -1), ("pedal_changes_per_sec", BLUR, -1)]
BASELINE = "pedal_coverage"

SPLIT_SEED = 20261202
GRID_SEC = 0.01


def read_pedal_curve(path: str) -> list[tuple[float, int]]:
    """CC64 事件 → [(秒, 值)]，時間換算方式跟 `read_midi_pedal` 相同。"""
    mid = mido.MidiFile(path)
    tpb, tempo = mid.ticks_per_beat, 500000
    events = []
    for track in mid.tracks:
        sec = 0.0
        for msg in track:
            sec += mido.tick2second(msg.time, tpb, tempo)
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "control_change" and msg.control == PEDAL_CC:
                events.append((sec, msg.value))
    return sorted(events)


def _step_values(events: list[tuple[float, int]], grid: np.ndarray) -> np.ndarray:
    if not events:
        return np.zeros_like(grid)
    t = np.array([e[0] for e in events])
    v = np.array([e[1] for e in events], dtype=float)
    idx = np.searchsorted(t, grid, side="right") - 1
    return np.where(idx >= 0, v[np.clip(idx, 0, None)], 0.0)


def _mean_pitch_classes(notes: pd.DataFrame, end_col: str, grid: np.ndarray) -> float:
    counts = np.zeros((len(grid), 12), dtype=bool)
    for on, end, pitch in zip(notes["onset"], notes[end_col], notes["note"]):
        a, b = np.searchsorted(grid, [on, end])
        counts[a:b, int(pitch) % 12] = True
    return float(counts.sum(axis=1).mean())


def pedal_features(path: str) -> dict:
    notes = read_midi_as_notes(path, with_pedal=True)
    intervals = read_midi_pedal(path)
    curve = read_pedal_curve(path)
    if notes.empty:
        return {}
    start = float(notes["onset"].min())
    end = float(notes["frame_offset"].max())
    span = end - start
    if span <= 0:
        return {}
    grid = np.arange(start, end, GRID_SEC)
    onset_span = float(notes["onset"].max() - start)

    coverage = sum(e - s for s, e in intervals) / onset_span if intervals and onset_span > 0 else None
    depth = _step_values(curve, grid)
    held = (notes["key_offset"] - notes["onset"]).clip(lower=0).sum()
    sounding = (notes["frame_offset"] - notes["onset"]).clip(lower=0).sum()
    vals = [v for _, v in curve]
    releases = sum(1 for a, b in zip(vals, vals[1:]) if a >= PEDAL_DOWN_THRESHOLD > b)
    return {
        "pedal_coverage": coverage,
        "pedal_coverage_fixed": coverage if coverage is not None else 0.0,
        "pedal_depth_mean": float(depth.mean() / 127),
        "sustain_extension": float(sounding / held - 1) if held > 0 else None,
        "pedal_extra_pc": _mean_pitch_classes(notes, "frame_offset", grid)
        - _mean_pitch_classes(notes, "key_offset", grid),
        "pedal_changes_per_sec": releases / span,
    }


def compute_features() -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(PERF_DIR, "*.mid"))):
        stem = os.path.splitext(os.path.basename(path))[0].strip()
        info = parse_name(stem)
        if info is None or info["player"].startswith("Score"):
            continue
        rows.append({"name": stem, **info, **pedal_features(path)})
    return pd.DataFrame(rows)


def split_segments(df: pd.DataFrame) -> dict[tuple[str, int], str]:
    segs = sorted(set(zip(df["piece"], df["segment"])))
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(len(segs))
    half = len(segs) // 2
    return {segs[i]: ("dev" if k < half else "test") for k, i in enumerate(order)}


def main() -> None:
    feats = compute_features()
    feats.to_csv(FEATURES_CSV, index=False)
    labels = load_labels()
    human = labels[~labels["is_score_rendition"]].drop(columns=["piece", "player", "segment"])
    merged = feats.merge(human, on="name", how="inner")
    split = split_segments(merged)
    merged["split"] = [split[(p, s)] for p, s in zip(merged["piece"], merged["segment"])]

    metric_cols = sorted({c[0] for c in CANDIDATES})
    rows = []
    for subset in ("dev", "test", "all"):
        data = merged if subset == "all" else merged[merged["split"] == subset]
        within = _within_segment_ranks(data, metric_cols + [WET, BLUR])
        for metric, label, sign in CANDIDATES:
            r = spearman_with_cluster_ci(within, metric, label)
            rows.append({"subset": subset, "metric": metric, "label": label,
                         "expected_sign": sign, **r})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_CSV, index=False)

    print(f"演奏 {len(merged)} 筆；段落 dev {sum(v == 'dev' for v in split.values())}／"
          f"test {sum(v == 'test' for v in split.values())}")
    show = res.pivot_table(index=["label", "metric"], columns="subset", values="rho")
    print(show[["dev", "test", "all"]].round(3).to_string())

    print("\n== 依 dev 挑選（方向需符合預期），在 test 上報告 ==")
    for label in (WET, BLUR):
        dev = res[(res.subset == "dev") & (res.label == label)].copy()
        dev["signed"] = dev["rho"] * dev["expected_sign"]
        best = dev.sort_values("signed", ascending=False).iloc[0]["metric"]
        for m in (BASELINE, best):
            t = res[(res.subset == "test") & (res.label == label) & (res.metric == m)].iloc[0]
            print(f"{label:32s} {m:24s} test ρ={t.rho:.3f} [{t.ci_low:.3f}, {t.ci_high:.3f}] n={t.n}")


if __name__ == "__main__":
    main()

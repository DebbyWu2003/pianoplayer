"""和弦門檻敏感度分析：奏法的 PercePiano 驗證結果會不會因為 `CHORD_ONSET_TOL_SEC` 的選擇而大幅改變。

背景
----
2026-11-30 修正和弦 bug（`sound_metrics._group_chords()`）：同一手起音相差小於 30 ms 的音當成
同一個和弦。30 ms 沒有校準，這裡用 20 / 30 / 50 ms 各跑一次 PercePiano 奏法比對（含手指版和
含踏板版），看結論是否穩定。只重算奏法；其他指標不受這個門檻影響。
見 `docs/audio_expression_articulation_followup_2026-11-30.md`。

用法
----
    cd AI_fingering
    python validate_chord_tolerance.py
"""

from __future__ import annotations

import glob
import os

import pandas as pd

import sound_metrics
import validate_percepiano as vp
from performance_alignment import align_performance_to_reference

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_CSV = os.path.join(HERE, "percepiano_chord_tolerance_results.csv")
TOLERANCES_SEC = (0.02, 0.03, 0.05)
ART_COLS = ("legato_fraction", "mean_gate", "legato_fraction_sounding", "mean_gate_sounding")


def articulation_metrics() -> pd.DataFrame:
    """每段演奏只對齊一次，再用各個門檻算奏法。"""
    score_index = vp.index_score_files()
    rows = []
    for path in sorted(glob.glob(os.path.join(vp.PERF_DIR, "*.mid"))):
        stem = os.path.splitext(os.path.basename(path))[0].strip()
        info = vp.parse_name(stem)
        if info is None or info["player"].startswith("Score"):
            continue
        score = score_index.get((info["piece"], info["segment"]))
        if not score:
            continue
        detail, pedal = vp.read_performance_detail(path)
        alignment = align_performance_to_reference(detail, vp.read_score_reference(score))
        row = {"name": stem, **info}
        for tol in TOLERANCES_SEC:
            sound_metrics.CHORD_ONSET_TOL_SEC = tol
            raw = sound_metrics.articulation(alignment, pedal=pedal)["raw"]
            row.update({f"{c}@{int(tol * 1000)}ms": raw.get(c) for c in ART_COLS})
        rows.append(row)
    sound_metrics.CHORD_ONSET_TOL_SEC = 0.03
    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    metrics = articulation_metrics()
    labels = vp.load_labels()
    human = labels[~labels["is_score_rendition"]].drop(columns=["piece", "player", "segment"])
    merged = metrics.merge(human, on="name", how="inner")
    label = "Articulation_Short_Long"
    rows = []
    for tol in TOLERANCES_SEC:
        cols = [f"{c}@{int(tol * 1000)}ms" for c in ART_COLS]
        within = vp._within_segment_ranks(merged, cols + [label])
        for base, col in zip(ART_COLS, cols):
            for level, data in (("pooled", merged), ("within_segment", within)):
                r = vp.spearman_with_cluster_ci(data, col, label)
                rows.append({"tolerance_ms": int(tol * 1000), "metric": base, "level": level, **r})
    return pd.DataFrame(rows)


def main() -> None:
    if not os.path.isdir(vp.PERF_DIR):
        raise SystemExit(f"找不到 PercePiano 資料：{vp.PERF_DIR}")
    df = run()
    df.to_csv(RESULTS_CSV, index=False)
    show = df[df["level"] == "within_segment"].copy()
    show["結果"] = show.apply(lambda r: f"{r.rho:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]", axis=1)
    print("同一段樂曲內 ρ [95% CI]，專家「短→長」")
    print(show.pivot(index="metric", columns="tolerance_ms", values="結果").loc[list(ART_COLS)].to_string())


if __name__ == "__main__":
    main()

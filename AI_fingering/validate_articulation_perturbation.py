"""計畫書驗證 ①（合成擾動）：故意把真人演奏改得更斷奏／更圓滑，看奏法指標有沒有跟著動。

背景
----
2026-11-27 PercePiano 驗證（`validate_percepiano.py`）：奏法（只看手指放鍵的 gate）在同一段
樂曲內跟專家評分幾乎無關（ρ≈0.07）。國科會計畫書的驗證方式 ① 是「合成擾動：在正確演奏中
故意放入……跳音，分數應隨之下降」。這支程式不需要錄音，直接改 PercePiano 演奏 MIDI 的音符
長度，檢查兩件事：

A. 整體縮放：把每個音按住的時間乘上 f（0.3 = 很斷奏、1.5 = 拖長），在「保留原本踏板」與
   「拿掉踏板」兩種情況下，看奏法描述值（mean_gate、legato 比例，手指版與含踏板版）是不是
   隨 f 單調變大。預期：手指版不管有沒有踏板都會動；含踏板版在沒踏板時會動，有踏板時
   變化較小——因為踩著踏板時，手指彈斷奏聽起來還是連的。
B. 打亂奏法型態：奏法分數（`score_0_100`）是「演奏的 gate 型態跟樂譜時值型態的相關」。
   B1 隨機一半的音改成斷奏（f=0.3）；B2 每個音都按到下一個音之前一半（所有音同一種奏法，
   樂譜上長短音的差別被抹平）。預期分數下降。

方法
----
- 樣本：PercePiano 真人演奏中隨機抽 `N_SAMPLE` 段（固定 seed），樂譜、對齊、指標都用
  `validate_percepiano.py` 同一套。
- 擾動只改 `key_offset`；`frame_offset` 用 `midi_note_reader._extend_frame_offset` 依踏板重算
  （跟讀 MIDI 時的規則一樣）。音高、起音時間、力度都不動。

用法
----
    cd AI_fingering
    python validate_articulation_perturbation.py
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

import validate_percepiano as vp
from midi_note_reader import _extend_frame_offset
from performance_alignment import align_performance_to_reference
from sound_metrics import CHORD_ONSET_TOL_SEC, articulation

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_CSV = os.path.join(HERE, "articulation_perturbation_results.csv")

N_SAMPLE = 200
RNG_SEED = 0
SCALE_FACTORS = (0.3, 0.6, 1.0, 1.5)
STACCATO_FACTOR = 0.3
CHORD_TOL_SEC = CHORD_ONSET_TOL_SEC  # 跟奏法指標同一個和弦門檻，B2 找「下一個音」時跳過
RAW_COLS = ("mean_gate", "legato_fraction", "mean_gate_sounding", "legato_fraction_sounding")


# ========================================
# 擾動
# ========================================

def _rebuild_frame_offset(detail: pd.DataFrame, pedal: list[tuple[float, float]]) -> pd.DataFrame:
    out = detail.copy()
    out["frame_offset"] = [_extend_frame_offset(float(k), pedal) for k in out["key_offset"]]
    return out


def scale_durations(detail: pd.DataFrame, factor: float, pedal: list[tuple[float, float]],
                    mask: np.ndarray | None = None) -> pd.DataFrame:
    """按住時間乘 `factor`（`mask` 只改部分音），再依 `pedal` 重算聲音結束時間。"""
    out = detail.copy()
    dur = out["key_offset"] - out["onset"]
    new = out["onset"] + dur * factor
    out["key_offset"] = np.where(mask, new, out["key_offset"]) if mask is not None else new
    return _rebuild_frame_offset(out, pedal)


def uniform_detached(detail: pd.DataFrame, pedal: list[tuple[float, float]], frac: float = 0.5) -> pd.DataFrame:
    """每個音都按到「離下一個不同起音」的 `frac`：所有音同一種奏法，抹掉樂譜上的長短差別。
    最後一個起音沒有下一個音，維持原長度。"""
    out = detail.sort_values("onset").reset_index(drop=True).copy()
    onsets = np.sort(out["onset"].unique())
    new_off = []
    for onset, key_off in zip(out["onset"], out["key_offset"]):
        later = onsets[onsets > onset + CHORD_TOL_SEC]
        new_off.append(onset + frac * (later[0] - onset) if len(later) else key_off)
    out["key_offset"] = new_off
    return _rebuild_frame_offset(out, pedal)


# ========================================
# 跑實驗
# ========================================

def _articulation(detail: pd.DataFrame, reference: dict, pedal: list[tuple[float, float]]) -> dict:
    art = articulation(align_performance_to_reference(detail, reference), pedal=pedal)
    return {**{c: art["raw"].get(c) for c in RAW_COLS}, "score": art["score_0_100"]}


def sample_performances(n: int = N_SAMPLE, seed: int = RNG_SEED) -> list[tuple[str, str]]:
    score_index = vp.index_score_files()
    pairs = []
    for path in sorted(glob.glob(os.path.join(vp.PERF_DIR, "*.mid"))):
        info = vp.parse_name(os.path.splitext(os.path.basename(path))[0])
        if info is None or info["player"].startswith("Score"):
            continue
        score = score_index.get((info["piece"], info["segment"]))
        if score:
            pairs.append((path, score))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(pairs), size=min(n, len(pairs)), replace=False)
    return [pairs[i] for i in sorted(pick)]


def run(n: int = N_SAMPLE) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(RNG_SEED)
    for perf_path, score_path in sample_performances(n):
        name = os.path.splitext(os.path.basename(perf_path))[0].strip()
        reference = vp.read_score_reference(score_path)
        detail, pedal = vp.read_performance_detail(perf_path)
        has_pedal = bool(pedal)
        for pedal_cond, ped in (("原本踏板", pedal), ("拿掉踏板", [])):
            if pedal_cond == "原本踏板" and not has_pedal:
                continue  # 本來就沒踏板的演奏，兩種情況一樣，只算一次
            for f in SCALE_FACTORS:
                rows.append({"name": name, "has_pedal": has_pedal, "test": "A 整體縮放", "pedal": pedal_cond,
                             "condition": f"x{f}", "factor": f,
                             **_articulation(scale_durations(detail, f, ped), reference, ped)})
        # B：奏法型態（用原本踏板；分數只看手指版 gate，踏板不影響）
        mask = rng.random(len(detail)) < 0.5
        for cond, d in (("原始", detail),
                        ("B1 隨機一半斷奏", scale_durations(detail, STACCATO_FACTOR, pedal, mask)),
                        ("B2 全部同一種奏法", uniform_detached(detail, pedal))):
            rows.append({"name": name, "has_pedal": has_pedal, "test": "B 奏法型態", "pedal": "原本踏板",
                         "condition": cond, "factor": np.nan, **_articulation(d, reference, pedal)})
    return pd.DataFrame(rows)


def _monotonic_share(df: pd.DataFrame, col: str) -> float:
    """每段演奏的 `col` 是否隨 factor 嚴格遞增，回傳比例。"""
    ok = []
    for _, g in df.groupby("name"):
        v = g.sort_values("factor")[col].to_numpy(dtype=float)
        if np.isnan(v).any():
            continue
        ok.append(bool(np.all(np.diff(v) > 0)))
    return float(np.mean(ok)) if ok else np.nan


def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = df[df["test"] == "A 整體縮放"]
    a_rows = []
    for (pedal_cond, has_pedal), g in a.groupby(["pedal", "has_pedal"]):
        label = f"{pedal_cond}（{'原本有踩' if has_pedal else '原本沒踩'}）"
        for col in RAW_COLS:
            med = g.groupby("factor")[col].median()
            a_rows.append({"情況": label, "n": g["name"].nunique(), "指標": col,
                           **{f"x{f}": med.get(f) for f in SCALE_FACTORS},
                           "隨 f 遞增比例": _monotonic_share(g, col)})
    b = df[df["test"] == "B 奏法型態"].pivot_table(index="name", columns="condition", values="score")
    b = b.dropna()
    b_rows = []
    for cond in ("B1 隨機一半斷奏", "B2 全部同一種奏法"):
        b_rows.append({"擾動": cond, "n": len(b), "原始分數中位數": b["原始"].median(),
                       "擾動後中位數": b[cond].median(),
                       "分數下降的比例": float((b[cond] < b["原始"]).mean())})
    return pd.DataFrame(a_rows), pd.DataFrame(b_rows)


def main() -> None:
    if not os.path.isdir(vp.PERF_DIR):
        raise SystemExit(f"找不到 PercePiano 資料：{vp.PERF_DIR}")
    df = run()
    df.to_csv(RESULTS_CSV, index=False)
    a, b = summarize(df)
    pd.set_option("display.width", 200)
    print("A 整體縮放（各情況的中位數）")
    print(a.round(3).to_string(index=False))
    print("\nB 打亂奏法型態（奏法分數 0–100）")
    print(b.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

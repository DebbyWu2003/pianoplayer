"""Phase B4-1（聲音/情緒評分計劃 §5）：EMOPIA 方向性檢查——不需要使用者介入。

背景
----
用 EMOPIA（Hung et al. 2021，*EMOPIA: A Multi-Modal Pop Piano Dataset For
Emotion Recognition and Emotion-based Music Generation*, arXiv 2108.01374）
跑 `expressive_pipeline.compute_local_arousal()`（跟 Phase B1 `perf_arousal`
同一套函式/權重），看能不能分出高、低 arousal。

EMOPIA 檔名前綴 `Q1`~`Q4` 對應 Russell circumplex 模型的四象限：
Q1＝高喚醒＋正向、Q2＝高喚醒＋負向、Q3＝低喚醒＋負向、Q4＝低喚醒＋正向。
依喚醒程度分兩群：`Q1+Q2`（高）vs `Q3+Q4`（低），報 AUC。

資料
----
從 Zenodo 下載 `EMOPIA_1.0.zip`（https://zenodo.org/records/5090631/
files/EMOPIA_1.0.zip）解壓到 `emopia_data/EMOPIA_1.0/`，1078 個 MIDI 檔。
這個資料夾沒有加進版本控制（跟 `vgmidi_data/`／`pianovam_sample/` 同一個
慣例，見 `.gitignore`）。

⚠️ 已知限制（計劃書原文就寫明的）
----
EMOPIA 的情緒標籤大多來自**作曲本身**（這段音樂寫起來就是激動/平靜的），不是
**演奏處理**（同一首曲子刻意彈得激動或平靜）。這項驗證**只能證明「B1 用的
arousal 公式，線索方向沒有搞反」**，不能證明「這套方法真的能評出『演奏者』
的表情處理」——那個驗證需要同一首曲子、同一個人用不同意圖演奏的對照組，
是 Phase B4-2 的範圍（需要使用者自己錄音，決策 D7 標記 🛑，還沒開始）。

用法
----
    python validate_emotion_scoring.py
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from expressive_pipeline import compute_local_arousal
from midi_note_reader import read_midi_as_notes

EMOPIA_MIDI_DIR = os.path.join(os.path.dirname(__file__), "emopia_data", "EMOPIA_1.0", "midis")
HIGH_AROUSAL_QUADRANTS = {"Q1", "Q2"}
LOW_AROUSAL_QUADRANTS = {"Q3", "Q4"}
MIN_NOTES_PER_PIECE = 10  # 音符太少時這首曲子的 arousal 平均值不可靠，跳過


def _quadrant_from_filename(path: str) -> str | None:
    prefix = os.path.basename(path).split("_")[0]
    return prefix if prefix in (HIGH_AROUSAL_QUADRANTS | LOW_AROUSAL_QUADRANTS) else None


def compute_piece_arousal(midi_path: str) -> float | None:
    """整首曲子的平均 perf_arousal——跟 `expression_cues._arousal_per_note()`
    同一套轉欄位名方式餵給 `compute_local_arousal()`，差別是這裡整首當一個
    片段（EMOPIA 的標籤是整個 clip 一個，不是逐片段）。
    """
    notes = read_midi_as_notes(midi_path)
    if len(notes) < MIN_NOTES_PER_PIECE:
        return None
    df = pd.DataFrame({
        "onset_time": notes["onset"], "offset_time": notes["frame_offset"],
        "onset_vel": notes["velocity"], "temp_midi": notes["note"],
    }).sort_values("onset_time").reset_index(drop=True)
    return float(np.mean(compute_local_arousal(df)))


def main() -> None:
    paths = sorted(glob.glob(os.path.join(EMOPIA_MIDI_DIR, "*.mid")))
    print(f"找到 {len(paths)} 個 EMOPIA MIDI 檔案")
    if not paths:
        print(f"⚠️ 在 {EMOPIA_MIDI_DIR} 找不到任何 .mid 檔，請先下載解壓 EMOPIA_1.0.zip。")
        return

    rows = []
    n_skipped = 0
    for path in paths:
        quadrant = _quadrant_from_filename(path)
        if quadrant is None:
            continue
        arousal = compute_piece_arousal(path)
        if arousal is None:
            n_skipped += 1
            continue
        rows.append({
            "file": os.path.basename(path), "quadrant": quadrant,
            "high_arousal": quadrant in HIGH_AROUSAL_QUADRANTS, "perf_arousal": arousal,
        })
    df = pd.DataFrame(rows)
    out_csv = "emopia_arousal_validation.csv"
    df.to_csv(out_csv, index=False)
    print(f"算出 {len(df)} 首曲子的 perf_arousal（{n_skipped} 首音符太少跳過），存到 {out_csv}\n")

    print("=== 各象限 perf_arousal 分布 ===")
    print(df.groupby("quadrant")["perf_arousal"].describe()[["count", "mean", "std", "min", "max"]])

    auc = roc_auc_score(df["high_arousal"], df["perf_arousal"])
    high_mean = df.loc[df["high_arousal"], "perf_arousal"].mean()
    low_mean = df.loc[~df["high_arousal"], "perf_arousal"].mean()
    print(f"\n高喚醒（Q1+Q2，n={df['high_arousal'].sum()}）平均 perf_arousal = {high_mean:.3f}")
    print(f"低喚醒（Q3+Q4，n={(~df['high_arousal']).sum()}）平均 perf_arousal = {low_mean:.3f}")
    print(f"AUC（用 perf_arousal 分高/低喚醒）= {auc:.3f}")


if __name__ == "__main__":
    main()

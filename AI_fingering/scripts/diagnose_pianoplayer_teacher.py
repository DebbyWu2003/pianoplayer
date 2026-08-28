"""Phase 0 go/no-go 診斷：PianoPlayer 原始演算法在 PIG 測試集上的 GM。

在投入弱監督預訓練 pipeline 之前，先量測「教師」（PianoPlayer 自己的規則式
指法演算法）本身在 PIG 人工標註測試集上的表現。若這個數字明顯輸給現有
BiLSTM baseline，代表拿它的輸出當預訓練標籤的價值有限，應在繼續 Phase 1-4
前重新評估方向。

實作踩過兩個坑，記錄下來避免之後重蹈覆轍：

1. **anchor 洩漏**：一開始用 `pianoplayer.scorereader.reader_PIG` 讀檔、
   再清空 `is_anchor` 後呼叫 `Hand.generate()`，結果 RH 三個作曲家 GM 都是
   1.0000——查了 `hand.py:generate()` 才發現它判斷是否保留原指法用的是
   `preset_finger(an.fingering)`（任何 1-5 的既有值都會被當成 anchor 沿用），
   `is_anchor` 欄位其實沒有被 `generate()` 讀取，只清空它完全沒用，還是在抄
   人工標註答案。
2. **複合指法字串**：PIG 檔案的指法欄位偶爾是 `"-3_-1"` 這種換指記號，
   `reader_PIG` 對它直接 `int(finger)` 會噴例外。

兩個問題的根源都是「借用 reader_PIG 這條路徑本身」，所以這裡改成直接重用
`pig_pipeline.parse_pig_txt`（已經正確處理複合指法字串與排序）＋
`pig_pipeline._annotate_chords`（跟訓練時特徵工程共用同一份和弦/黑鍵/鍵盤
位置計算），自己組出全新的 `INote` 序列、指法固定從 0 開始，PianoPlayer
必須完全靠自己的演算法決定指法，不會有任何管道能讀到人工標註值。

使用方式:
    python scripts/diagnose_pianoplayer_teacher.py
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

from pig_pipeline import (
    _annotate_chords,
    general_match_rate,
    parse_pig_txt,
    run_pianoplayer_reference_fingering,
    tolerance_match_rate,
)

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(_REPO_ROOT, "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
HAND_SIZE = "M"

test_ids_map = {
    "Bach": set(range(1, 11)),
    "Mozart": set(range(11, 21)),
    "Chopin": set(range(21, 31)),
}

hand_map = {
    "RH": {"channel": 0, "side": "right"},
    "LH": {"channel": 1, "side": "left"},
}


def piece_id_from_path(file_path: str) -> int | None:
    file_name = os.path.basename(file_path)
    try:
        return int(file_name.split("-")[0])
    except (ValueError, IndexError):
        return None


def diagnose_file(file_path: str, channel: int, side: str) -> tuple[np.ndarray, np.ndarray] | None:
    """回傳 (y_true, y_pred)，0-based finger index；若曲子太短或無有效音符則回 None。"""
    df = parse_pig_txt(file_path)
    if df is None:
        return None

    df_hand = df[df["channel"] == channel].reset_index(drop=True)
    if len(df_hand) < 2:
        return None

    df_hand = _annotate_chords(df_hand)

    # 真實指法直接來自人工標註（finger_number 可能帶負號，用 abs 還原）；
    # run_pianoplayer_reference_fingering 建構給 PianoPlayer 的 INote 序列時
    # fingering 固定從 0 開始，完全不會放到這個真實值。
    true_finger = df_hand["finger_number"].abs().to_numpy()

    df_pred = run_pianoplayer_reference_fingering(df_hand, hand_side=side, hand_size=HAND_SIZE)
    pred_finger = df_pred["pp_finger"].to_numpy(dtype=np.int64)

    valid = (true_finger >= 1) & (true_finger <= 5) & (pred_finger >= 1) & (pred_finger <= 5)
    if not valid.any():
        return None

    return true_finger[valid] - 1, pred_finger[valid] - 1


def main() -> None:
    all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
    files_by_composer: dict[str, list[str]] = {composer: [] for composer in test_ids_map}
    for file_path in all_files:
        piece_id = piece_id_from_path(file_path)
        if piece_id is None:
            continue
        for composer, ids in test_ids_map.items():
            if piece_id in ids:
                files_by_composer[composer].append(file_path)
                break

    rows = []
    for hand_name, hand_cfg in hand_map.items():
        channel = hand_cfg["channel"]
        side = hand_cfg["side"]
        for composer, files in files_by_composer.items():
            all_true: list[np.ndarray] = []
            all_pred: list[np.ndarray] = []
            skipped = 0
            for file_path in files:
                result = diagnose_file(file_path, channel, side)
                if result is None:
                    skipped += 1
                    continue
                y_true, y_pred = result
                all_true.append(y_true)
                all_pred.append(y_pred)

            if not all_true:
                print(f"{hand_name} / {composer}: 無有效資料（skipped={skipped}）")
                continue

            y_true = np.concatenate(all_true)
            y_pred = np.concatenate(all_pred)
            gm = general_match_rate(y_true, y_pred)
            tol1 = tolerance_match_rate(y_true, y_pred, tolerance=1)
            rows.append(
                {
                    "hand": hand_name,
                    "composer": composer,
                    "gm": gm,
                    "tol1": tol1,
                    "samples": int(len(y_true)),
                    "files": len(files) - skipped,
                    "files_skipped": skipped,
                }
            )
            print(
                f"{hand_name} / {composer}: PianoPlayer raw GM={gm:.4f} tol1={tol1:.4f} "
                f"(samples={len(y_true)}, files={len(files) - skipped}/{len(files)})"
            )

    if not rows:
        print("沒有任何可用結果，請確認 folder_path 是否正確。")
        return

    df = pd.DataFrame(rows)
    output_dir = os.path.join(_AI_FINGERING_DIR, "outputs_diagnose_teacher")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "pianoplayer_raw_gm.csv")
    df.to_csv(output_path, index=False)

    overall_gm = float(np.average(df["gm"], weights=df["samples"]))
    print(f"\n整體加權平均 GM（跨全部 hand/composer）: {overall_gm:.4f}")
    print(f"結果已存檔: {output_path}")
    print(
        "\n下一步：把 overall_gm 及各 hand/composer 數字，"
        "跟 outputs_bilstm_hybrid/test_results_raw_vs_adaptive.csv 裡的 BiLSTM baseline GM 比較，"
        "確認是否達到繼續 Phase 1-4 的門檻。"
    )


if __name__ == "__main__":
    main()

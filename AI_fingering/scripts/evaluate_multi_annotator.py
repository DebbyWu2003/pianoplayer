"""量測人類標註者間的一致率，當作現有 BiLSTM baseline GM 的誠實上限參考。

背景：GM（General Match）只跟單一標註者比對，但指法選擇本身有多種合理解法。
PIG 測試集（Bach/Mozart/Chopin，piece_id 1-30）全部 30 首都有多個人工標註版本
（同一首曲子由不同人各自標一次指法），可以直接拿來算：

  1. single_gm            現行做法：模型預測 vs 單一（第一個）標註者版本，
                           對照組，應該接近 outputs_bilstm_hybrid/test_results_raw_vs_adaptive.csv
                           裡 raw 那行的數字。
  2. highest_match        模型預測 vs 該曲所有標註者中最接近的一個（PIG 文獻的 highest-M）。
  3. inter_annotator_agreement
                           該曲所有標註者兩兩之間的 GM 平均——人類彼此的一致率，
                           當作 GM 能合理期待打到的上限參考。

不需要重新訓練模型，直接載入 bilstm_new.py 訓練好的 checkpoints_bilstm_hybrid/*.keras。

使用方式:
    python scripts/evaluate_multi_annotator.py
"""

from __future__ import annotations

import glob
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import tensorflow as tf

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

from bilstm_common import predict_piece_probs
from pig_pipeline import (
    collect_multi_annotator_pieces,
    general_match_rate,
    highest_match_rate,
    inter_annotator_agreement,
    piece_id_from_path,
)

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(_AI_FINGERING_DIR),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
checkpoint_dir = os.path.join(_AI_FINGERING_DIR, "checkpoints_bilstm_hybrid")
output_dir = os.path.join(_AI_FINGERING_DIR, "outputs_multi_annotator")

test_ids_map = {
    "Bach": set(range(1, 11)),
    "Mozart": set(range(11, 21)),
    "Chopin": set(range(21, 31)),
}

hand_map = {
    "RH": {"channel": 0},
    "LH": {"channel": 1},
}


def group_files_by_piece(files: list[str]) -> dict[int, list[str]]:
    grouped: dict[int, list[str]] = defaultdict(list)
    for file_path in files:
        piece_id = piece_id_from_path(file_path)
        grouped[piece_id].append(file_path)
    return dict(grouped)


def main() -> None:
    os.makedirs(output_dir, exist_ok=True)

    all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
    test_files_map: dict[str, list[str]] = {k: [] for k in test_ids_map}
    for file_path in all_files:
        piece_id = piece_id_from_path(file_path)
        for composer, ids in test_ids_map.items():
            if piece_id in ids:
                test_files_map[composer].append(file_path)
                break

    rows = []
    for hand_name, hand_cfg in hand_map.items():
        hand_channel = hand_cfg["channel"]
        model_path = os.path.join(checkpoint_dir, f"{hand_name.lower()}_bilstm_full.keras")
        if not os.path.exists(model_path):
            print(f"警告: 找不到 {model_path}，略過 {hand_name}。")
            continue
        model = tf.keras.models.load_model(model_path)

        for composer, files in test_files_map.items():
            grouped = group_files_by_piece(files)

            single_gms: list[float] = []
            highest_matches: list[float] = []
            agreements: list[float] = []
            n_pieces = 0
            n_multi_annotator = 0

            for piece_id, piece_files in sorted(grouped.items()):
                result = collect_multi_annotator_pieces(piece_files, hand_channel)
                if result is None:
                    continue
                piece, y_variants = result

                probs = predict_piece_probs(model, piece)
                y_pred = np.argmax(probs, axis=1)

                n_pieces += 1
                single_gms.append(general_match_rate(y_variants[0], y_pred))
                highest_matches.append(highest_match_rate(y_variants, y_pred))

                if len(y_variants) >= 2:
                    n_multi_annotator += 1
                    agreements.append(inter_annotator_agreement(y_variants))

            if n_pieces == 0:
                print(f"{hand_name} / {composer}: 無有效資料")
                continue

            avg_single_gm = float(np.mean(single_gms))
            avg_highest_match = float(np.mean(highest_matches))
            avg_agreement = float(np.mean(agreements)) if agreements else float("nan")
            pct_of_ceiling = (
                avg_single_gm / avg_agreement * 100.0 if agreements and avg_agreement > 0 else float("nan")
            )

            rows.append(
                {
                    "hand": hand_name,
                    "composer": composer,
                    "n_pieces": n_pieces,
                    "n_multi_annotator_pieces": n_multi_annotator,
                    "single_gm": avg_single_gm,
                    "highest_match": avg_highest_match,
                    "inter_annotator_agreement": avg_agreement,
                    "single_gm_pct_of_agreement": pct_of_ceiling,
                }
            )
            print(
                f"{hand_name} / {composer}: single_gm={avg_single_gm:.4f} "
                f"highest_match={avg_highest_match:.4f} "
                f"inter_annotator_agreement={avg_agreement:.4f} "
                f"(模型 single_gm 達人類一致率的 {pct_of_ceiling:.1f}%, "
                f"{n_pieces} 首曲子, {n_multi_annotator} 首有多標註者)"
            )

    if not rows:
        print("沒有任何可用結果。")
        return

    df = pd.DataFrame(rows)
    output_path = os.path.join(output_dir, "comparison.csv")
    df.to_csv(output_path, index=False)

    overall_single_gm = float(np.average(df["single_gm"], weights=df["n_pieces"]))
    overall_highest_match = float(np.average(df["highest_match"], weights=df["n_pieces"]))
    valid_agreement = df.dropna(subset=["inter_annotator_agreement"])
    overall_agreement = (
        float(np.average(valid_agreement["inter_annotator_agreement"], weights=valid_agreement["n_multi_annotator_pieces"]))
        if len(valid_agreement) > 0
        else float("nan")
    )

    print(f"\n整體加權平均 single_gm: {overall_single_gm:.4f}")
    print(f"整體加權平均 highest_match: {overall_highest_match:.4f}")
    print(f"整體加權平均 inter_annotator_agreement: {overall_agreement:.4f}")
    if overall_agreement > 0:
        print(f"模型 single_gm 達人類標註者間一致率的 {overall_single_gm / overall_agreement * 100.0:.1f}%")
    print(f"結果已存檔: {output_path}")


if __name__ == "__main__":
    main()

"""`validate_finger_prototype_against_gt.py` 的延伸：套用 `key_grid_refine.py`
的鍵盤修正曲線後，重新跑一次 `pianovam_finger_prototype.py` 的指法判斷，
比較「有修正鍵盤」vs「沒修正（理論等間距模型）」對著官方 `Fingering_GT`
驗證的準確率差多少。

背景
----
`advisor_tasks_report_2026-10-20.md` 驗證 `pianovam_finger_prototype.py`
時，鍵盤位置用的是 `KEY_X_RATIO` 理論等間距模型，沒有套用 `key_grid_refine.py`
（方向 1-2 已經驗證過、能讓白鍵邊界誤差下降 26%~64% 的修正曲線）。這支腳本
補上這塊：用每筆錄音自己的第一個可用影格算出專屬的修正鍵位表，重跑指法
判斷，看看對「指法準確率」（不是鍵位誤差本身）有沒有幫助。

用法
----
    python validate_finger_prototype_with_key_refine.py --data-dir pianovam_sample
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from key_grid_refine import KEY_X_RATIO, refine_calibration_for_frame
from pianovam_finger_prototype import (
    corners_from_meta,
    load_handskeleton,
    load_metadata_entry,
    load_tsv,
    run_finger_detection,
)
from visualize_key_grid import find_first_usable_frame
from validate_finger_prototype_against_gt import HAND_MAP, align_one, load_gt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "pianovam_sample"))
    args = ap.parse_args()

    gt_dir = os.path.join(args.data_dir, "Fingering_GT")
    records = sorted(f[:-4] for f in os.listdir(gt_dir) if f.endswith(".tsv"))

    rows = []
    for record in records:
        video_path = os.path.join(args.data_dir, "Video", f"{record}.mp4")
        if not os.path.exists(video_path):
            print(f"[跳過] {record}：沒有下載影片，無法做鍵盤修正")
            continue

        meta = load_metadata_entry(args.data_dir, record)
        corners_px = corners_from_meta(meta)
        notes = load_tsv(args.data_dir, record)
        hs = load_handskeleton(args.data_dir, record)

        frame = find_first_usable_frame(video_path)
        refine_result = refine_calibration_for_frame(frame, corners_px)
        refined_table = refine_result["refined_key_x_ratio"]

        if refined_table is None:
            print(f"[{record}] 鍵盤修正失敗（{refine_result['error']}），這筆跳過比較")
            continue

        pred_refined = run_finger_detection(
            notes, hs, corners_px, key_x_ratio=refined_table, progress_every=0,
        )
        pred_refined["hand_pred"] = pred_refined["hand"].map(HAND_MAP)
        pred_refined["finger_pred"] = pred_refined["finger"]

        gt = load_gt(args.data_dir, record)
        aligned = align_one(gt, pred_refined)

        n = len(aligned)
        finger_correct = (
            (aligned["pred_finger"] == aligned["gt_finger"].astype(float)) & aligned["matched"]
        ).sum()
        hand_correct = ((aligned["pred_hand"] == aligned["gt_hand"]) & aligned["matched"]).sum()

        rows.append(
            {
                "record": record,
                "n_black_keys_detected": refine_result["n_black_keys_detected"],
                "n_white_boundaries_used": refine_result["n_white_boundaries_used"],
                "degree": refine_result["degree"],
                "hand_acc_refined": hand_correct / n,
                "finger_acc_refined": finger_correct / n,
            }
        )
        print(f"[{record}] 修正後指法正確率：{finger_correct/n:.1%}")

    refined_df = pd.DataFrame(rows)

    baseline = pd.read_csv(os.path.join(args.data_dir, "finger_prototype_vs_gt_summary.csv"))
    merged = refined_df.merge(
        baseline[["record", "finger_acc_exact", "hand_acc"]].rename(
            columns={"finger_acc_exact": "finger_acc_baseline", "hand_acc": "hand_acc_baseline"}
        ),
        on="record",
    )
    merged["finger_acc_delta"] = merged["finger_acc_refined"] - merged["finger_acc_baseline"]

    out_csv = os.path.join(args.data_dir, "finger_prototype_key_refine_comparison.csv")
    merged.to_csv(out_csv, index=False)

    print()
    print(merged[["record", "finger_acc_baseline", "finger_acc_refined", "finger_acc_delta"]].to_string(index=False))
    print()
    print(f"=== 總計（{len(merged)} 筆） ===")
    print(f"套用鍵盤修正前，指法平均正確率：{merged['finger_acc_baseline'].mean():.1%}")
    print(f"套用鍵盤修正後，指法平均正確率：{merged['finger_acc_refined'].mean():.1%}")
    print(f"平均改善：{merged['finger_acc_delta'].mean():+.1%}")
    print(f"\n逐錄音明細存到：{out_csv}")


if __name__ == "__main__":
    main()

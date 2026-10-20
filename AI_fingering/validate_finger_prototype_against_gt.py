"""拿 PianoVAM v1.2 官方人工標註（Fingering_GT/，1,800 個音符、11 筆錄音）
驗證 `pianovam_finger_prototype.py`（本專案自己重現的幾何演算法）的真實準確率。

背景
----
`pianovam_finger_prototype.py` 原本的檔頭說明寫「沒有 ground truth 可以驗證
準確率（Fingering/ 還沒公開）」——這在 2026-10-20 已經過時：PianoVAM 更新到
v1.2 後新增了 `Fingering_GT/`（人工標註）跟 `Fingering/`（官方演算法預測，
含~20%由人工從候選中選出）兩個資料夾。這支腳本比對本專案的 `*_finger_
prototype.csv` 輸出跟官方 `Fingering_GT/*.tsv`，用 onset+note 對齊（兩邊
都是從同一份 MIDI 推出來的，理論上應該完全對得上）。

用法
----
    python validate_finger_prototype_against_gt.py --data-dir pianovam_sample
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

ONSET_TOLERANCE = 0.005  # 秒，浮點數比對留一點容忍

HAND_MAP = {"Left": "L", "Right": "R"}


def load_gt(data_dir: str, record: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "Fingering_GT", f"{record}.tsv")
    df = pd.read_csv(path, sep="\t")
    df["note"] = df["note"].astype(int)
    return df


def load_pred(data_dir: str, record: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "outputs", f"{record}_finger_prototype.csv")
    df = pd.read_csv(path)
    df["midi_note"] = df["midi_note"].astype(int)
    df["hand_pred"] = df["hand"].map(HAND_MAP)
    df["finger_pred"] = df["finger"]
    return df


def align_one(gt: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """用 onset（容忍 5ms）+ note 對齊兩邊，回傳逐筆比對結果。"""
    pred_sorted = pred.sort_values("onset").reset_index(drop=True)
    rows = []
    for _, g in gt.iterrows():
        candidates = pred_sorted[
            (pred_sorted["midi_note"] == g["note"])
            & ((pred_sorted["onset"] - g["onset"]).abs() <= ONSET_TOLERANCE)
        ]
        if candidates.empty:
            rows.append(
                {
                    "onset": g["onset"], "note": g["note"],
                    "gt_hand": g["hand"], "gt_finger": g["finger"],
                    "pred_hand": None, "pred_finger": None, "matched": False,
                }
            )
            continue
        c = candidates.iloc[0]
        rows.append(
            {
                "onset": g["onset"], "note": g["note"],
                "gt_hand": g["hand"], "gt_finger": g["finger"],
                "pred_hand": c["hand_pred"], "pred_finger": c["finger_pred"],
                "matched": True,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "pianovam_sample"))
    args = ap.parse_args()

    gt_dir = os.path.join(args.data_dir, "Fingering_GT")
    records = sorted(f[:-4] for f in os.listdir(gt_dir) if f.endswith(".tsv"))

    all_rows = []
    per_record_summary = []
    for record in records:
        gt = load_gt(args.data_dir, record)
        pred_path = os.path.join(args.data_dir, "outputs", f"{record}_finger_prototype.csv")
        if not os.path.exists(pred_path):
            print(f"[跳過] {record}：找不到 {pred_path}，先跑 pianovam_finger_prototype.py")
            continue
        pred = load_pred(args.data_dir, record)
        aligned = align_one(gt, pred)
        aligned["record"] = record
        all_rows.append(aligned)

        n = len(aligned)
        matched = aligned["matched"].sum()
        has_pred = aligned["pred_finger"].notna().sum()
        hand_correct = ((aligned["pred_hand"] == aligned["gt_hand"]) & aligned["matched"]).sum()
        finger_correct = (
            (aligned["pred_finger"] == aligned["gt_finger"].astype(float)) & aligned["matched"]
        ).sum()
        finger_adjacent = (
            aligned["matched"]
            & aligned["pred_finger"].notna()
            & ((aligned["pred_finger"] - aligned["gt_finger"]).abs() <= 1)
        ).sum()
        per_record_summary.append(
            {
                "record": record,
                "n_notes": n,
                "aligned": matched,
                "has_prediction": has_pred,
                "hand_acc": hand_correct / n if n else float("nan"),
                "finger_acc_exact": finger_correct / n if n else float("nan"),
                "finger_acc_adjacent_ok": finger_adjacent / n if n else float("nan"),
            }
        )

    summary_df = pd.DataFrame(per_record_summary)
    combined = pd.concat(all_rows, ignore_index=True)

    out_csv = os.path.join(args.data_dir, "finger_prototype_vs_gt_detail.csv")
    combined.to_csv(out_csv, index=False)
    summary_csv = os.path.join(args.data_dir, "finger_prototype_vs_gt_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    print(summary_df.to_string(index=False))
    print()
    n_total = len(combined)
    n_aligned = combined["matched"].sum()
    hand_acc = ((combined["pred_hand"] == combined["gt_hand"]) & combined["matched"]).sum() / n_total
    finger_acc = (
        (combined["pred_finger"] == combined["gt_finger"].astype(float)) & combined["matched"]
    ).sum() / n_total
    finger_adj_acc = (
        combined["matched"]
        & combined["pred_finger"].notna()
        & ((combined["pred_finger"] - combined["gt_finger"]).abs() <= 1)
    ).sum() / n_total
    print(f"=== 總計（{len(records)} 筆錄音、{n_total} 個官方人工標註音符）===")
    print(f"對齊成功（onset+note 找得到對應預測）：{n_aligned}/{n_total} （{n_aligned/n_total:.1%}）")
    print(f"左右手正確率：{hand_acc:.1%}")
    print(f"指法完全正確率：{finger_acc:.1%}")
    print(f"指法正確率（容忍相鄰一指）：{finger_adj_acc:.1%}")
    print(f"\n逐筆明細存到：{out_csv}")
    print(f"逐錄音摘要存到：{summary_csv}")


if __name__ == "__main__":
    main()

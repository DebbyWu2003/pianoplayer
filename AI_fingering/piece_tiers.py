"""方向 2 Phase 2：用 Phase 1 驗證過的難度分數，把 PIG 150 首曲子切成幾個
難度層。

背景
----
`docs/advisor_tasks_report_2026-10-14.md`「方向 2」規劃：Phase 1 的
`piece_difficulty.py` 已經驗證過（跟 15 首知名曲目的難度共識相關係數
0.767），這裡直接用那份分數分級，不重新設計難度怎麼算。

方法
----
`difficulty_score`（Phase 1 算出的 z-score 平均值）用等份位數切成 N 層
（預設 3 層：初級/中級/高級，照規劃「不用切太細」），每層曲子數量大致
相等（`pd.qcut`），不是固定分數門檻——分數本身沒有絕對單位，用等份位數
切才不會因為分數分布不均勻，切出某幾層曲子數量差很多的情況。

2026-12-09：改以 Henle 等級分級（碩論範圍第 5 點，照國科會計畫書定稿）
----
等份位數切法的問題：三層只是「PIG 150 首裡的相對排序」，PIG 片段本身程度偏高，
切出來的「初級」Henle 中位數是 6 級，對初學者太難。現在預設 `--method henle`：

1. 每首曲子的 Henle 等級（`henle_level`）：
   - 有配對到 CIPI 的 85 首（`validate_piece_difficulty.HENLE_REFERENCE`）用真實
     Henle 等級（`henle_source` = `henle_exact`／`henle_work`；work 是整首奏鳴曲的
     等級套到單一樂章，Henle 本來就是以整本出版品評級）。
   - 其餘 65 首用 CIPI 652 首完整樂譜上學到的線性模型預測（`cipi_difficulty_eval.py`
     的 mean 聚合權重，test ρ≈0.72），四捨五入到 1～9（`henle_source` = `predicted`）。
2. 分級切點：Henle 1～3 初級、4～6 中級、7～9 高級。
3. 練習順序（`progression_order`）：先依 `henle_level`，同級再依模型的連續預測值
   （`henle_pred_score`）排，學習系統依這一欄解鎖。

⚠️ 預測那 65 首的可靠度有限：拿 85 首真實等級檢查，預測的三級分類只有 54% 對
（exact 50 首 64%），而且平均低估約 1 級（PIG 只標一小段）。試過整體加 1 級修正，
分級正確率沒有變好（0.54 → 0.52），所以不修正。細節見
`docs/henle_tiers_report_2026-12-09.md`。

用法
----
  python piece_tiers.py                       # Henle 分級（預設）
  python piece_tiers.py --method quantile     # 舊做法：等份位數切 3 層
  （讀 piece_difficulty_scores.csv，輸出 piece_tiers.csv；Henle 分級需要本機的
   CIPI 資料夾，以及先跑過 cipi_difficulty.py、cipi_difficulty_eval.py 產生權重）
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

DEFAULT_TIER_LABELS_3 = ["初級", "中級", "高級"]
HENLE_TIER_EDGES = (3, 6)  # Henle ≤3 初級、≤6 中級、其餘高級
WEIGHTS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cipi_cache", "cipi_learned_weights.json")
WEIGHTS_AGG = "mean"  # PIG 是單一片段，跟「各樂章取平均」的情境最接近


def henle_to_tier(level: int) -> int:
    return int(np.searchsorted(HENLE_TIER_EDGES, level))  # 1~3→0, 4~6→1, 7~9→2


def predict_henle_score(df: pd.DataFrame, weights: dict) -> np.ndarray:
    """CIPI 學到的線性模型：z-score（用 CIPI 的平均／標準差）後加權，輸出連續的 Henle 預測值。"""
    X = df[weights["features"]].values.astype(float)
    Z = (X - np.array(weights["cipi_mean"])) / np.array(weights["cipi_std"])
    return Z @ np.array(weights["linreg_w"]) + weights["linreg_b"]


def load_henle_reference() -> dict[int, tuple[int, str]]:
    """PIG piece_id → (Henle 等級, 配對層級)。等級執行時才從本機 CIPI index.json 讀。"""
    from validate_piece_difficulty import HENLE_REFERENCE, load_henle_labels

    index = load_henle_labels()
    return {pid: (int(index[key]["henle"]), level) for pid, key, level in HENLE_REFERENCE if key in index}


def assign_henle_tiers(df: pd.DataFrame, weights: dict, henle_ref: dict[int, tuple[int, str]]) -> pd.DataFrame:
    df = df.copy()
    df["henle_pred_score"] = predict_henle_score(df, weights)
    predicted = np.clip(np.rint(df["henle_pred_score"]), 1, 9).astype(int)
    known = df["piece_id"].map(lambda pid: henle_ref.get(int(pid)))
    df["henle_level"] = [k[0] if k else p for k, p in zip(known, predicted)]
    df["henle_source"] = [f"henle_{k[1]}" if k else "predicted" for k in known]
    df["tier_index"] = df["henle_level"].map(henle_to_tier)
    df["tier_label"] = df["tier_index"].map(dict(enumerate(DEFAULT_TIER_LABELS_3)))
    df = df.sort_values(["henle_level", "henle_pred_score"]).reset_index(drop=True)
    df["progression_order"] = range(len(df))
    return df


def assign_tiers(df: pd.DataFrame, n_tiers: int = 3, labels: list[str] | None = None) -> pd.DataFrame:
    if labels is None:
        labels = DEFAULT_TIER_LABELS_3 if n_tiers == 3 else [f"第{i + 1}級" for i in range(n_tiers)]
    if len(labels) != n_tiers:
        raise ValueError(f"labels 數量（{len(labels)}）要跟 n_tiers（{n_tiers}）一致。")

    df = df.copy()
    df["tier_index"] = pd.qcut(df["difficulty_score"], q=n_tiers, labels=False)
    df["tier_label"] = df["tier_index"].map(dict(enumerate(labels)))
    return df.sort_values(["tier_index", "difficulty_score"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-csv", default="piece_difficulty_scores.csv")
    ap.add_argument("--method", choices=["henle", "quantile"], default="henle")
    ap.add_argument("--tiers", type=int, default=3, help="quantile 才用：要切成幾層（預設 3）")
    ap.add_argument("--output", default="piece_tiers.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.scores_csv)
    if args.method == "henle":
        if not os.path.exists(WEIGHTS_JSON):
            raise SystemExit(f"找不到 {WEIGHTS_JSON}，請先跑 cipi_difficulty.py 和 cipi_difficulty_eval.py。")
        with open(WEIGHTS_JSON, encoding="utf-8") as f:
            weights = json.load(f)[WEIGHTS_AGG]
        tiered = assign_henle_tiers(df, weights, load_henle_reference())
    else:
        tiered = assign_tiers(df, n_tiers=args.tiers)
        tiered["progression_order"] = range(len(tiered))
    tiered.to_csv(args.output, index=False)

    print(f"已將 {len(tiered)} 首曲子分級（{args.method}），存到 {args.output}\n")
    if args.method == "henle":
        print(pd.crosstab(tiered["tier_label"], tiered["henle_source"], margins=True).to_string(), "\n")
    for tier_idx, group in tiered.groupby("tier_index"):
        label = group["tier_label"].iloc[0]
        score_lo, score_hi = group["difficulty_score"].min(), group["difficulty_score"].max()
        print(f"=== {label}（{len(group)} 首，等權重分數範圍 {score_lo:+.2f} ~ {score_hi:+.2f}）===")
        for _, row in group.head(5).iterrows():
            print(f"  [{row['piece_id']:>3}] {row['composer']} - {row['title']}")
        if len(group) > 5:
            print(f"  ...（還有 {len(group) - 5} 首）")
        print()


if __name__ == "__main__":
    main()

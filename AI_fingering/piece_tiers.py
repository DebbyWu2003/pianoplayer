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

用法
----
  python piece_tiers.py
  （預設讀 piece_difficulty_scores.csv，輸出 piece_tiers.csv）
  python piece_tiers.py --tiers 5   # 想切更細可以自己指定層數
"""

from __future__ import annotations

import argparse

import pandas as pd

DEFAULT_TIER_LABELS_3 = ["初級", "中級", "高級"]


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
    ap.add_argument("--tiers", type=int, default=3, help="要切成幾層（預設 3：初/中/高級）")
    ap.add_argument("--output", default="piece_tiers.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.scores_csv)
    tiered = assign_tiers(df, n_tiers=args.tiers)
    tiered.to_csv(args.output, index=False)

    print(f"已將 {len(tiered)} 首曲子分成 {args.tiers} 層，存到 {args.output}\n")
    for tier_idx, group in tiered.groupby("tier_index"):
        label = group["tier_label"].iloc[0]
        score_lo, score_hi = group["difficulty_score"].min(), group["difficulty_score"].max()
        print(f"=== {label}（{len(group)} 首，分數範圍 {score_lo:+.2f} ~ {score_hi:+.2f}）===")
        for _, row in group.head(5).iterrows():
            print(f"  [{row['piece_id']:>3}] {row['composer']} - {row['title']}")
        if len(group) > 5:
            print(f"  ...（還有 {len(group) - 5} 首）")
        print()


if __name__ == "__main__":
    main()

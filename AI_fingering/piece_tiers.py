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
   - 其餘 65 首（以及 CIPI 自己沒有真實標籤的狀況——目前不會發生，但函式本身
     通用）用模型預測，四捨五入到 1～9（`henle_source` = `predicted`）。
2. 分級切點：Henle 1～3 初級、4～6 中級、7～9 高級。
3. 練習順序（`progression_order`）：先依 `henle_level`，同級再依模型的連續預測值
   （`henle_pred_score`）排，學習系統依這一欄解鎖。

2026-12-29：預測模型改成「直接在 PIG 自己身上訓練」，不再借用 CIPI 的權重
----
舊做法（借用 `cipi_difficulty_eval.py` 在 CIPI 652 首完整樂譜上學到的線性權重，
套到 PIG 片段）：留一法驗證，85 首真實等級上三級分類只對 54%、相關係數 0.33，
而且換 ordinal 模型／不同聚合方式結果都差不多，顯示瓶頸不是「借哪套權重」，
是 CIPI（完整樂曲）跟 PIG（曲子裡一小段摘錄）本質上是兩個不同的資料分佈，
跨過去的模型遷移效果有限（這點 `docs/cipi_difficulty_handoff_2026-11-16.md` 當時
已經測出「套回 PIG 85 首沒有變好，0.39 → 0.33～0.34」，但那次之後分級仍然繼續用
借來的 CIPI 權重，這次才真的改掉）。

新做法：`fit_pig_henle_weights()` 直接拿這 85 首已知 Henle 等級的 PIG 曲子（的
4 個技巧特徵 z-score，`piece_difficulty.SIGNAL_COLUMNS` 的 `_z` 欄，跟整個混合
曲庫同一把尺）做 ridge regression（加 L2 正則化，`PIG_RIDGE_ALPHA`，避免只有
85 個樣本、4 個特徵時過擬合）。留一法驗證（每次拿掉 1 首重新訓練再預測，不是
同一批資料訓練完就拿自己考自己）：三級分類正確率 54%→58-59%、±1 級內
46%→61-64%、原本低估約 1.1 級的系統性偏誤修正到接近 0；但相關係數仍然只有
0.32-0.34（跟借用 CIPI 權重時幾乎一樣），**沒有實質變好**——顯示瓶頸真的是
「PIG 只標一小段」這件事本身能帶的難度資訊量就只有這麼多，不是演算法選得
不夠好。論文／跟老師報告時這兩面都要如實寫，細節見
`docs/henle_model_pig_direct_fit_2026-12-29.md`。

用法
----
  python piece_tiers.py                       # Henle 分級（預設，不再需要 CIPI 權重檔）
  python piece_tiers.py --method quantile     # 舊做法：等份位數切 3 層
  （讀 piece_difficulty_scores.csv，輸出 piece_tiers.csv；Henle 分級需要本機的
   CIPI 資料夾讀 Henle 標籤本身，但不再需要 cipi_difficulty_eval.py 的權重檔）
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from piece_difficulty import SIGNAL_COLUMNS

DEFAULT_TIER_LABELS_3 = ["初級", "中級", "高級"]
HENLE_TIER_EDGES = (3, 6)  # Henle ≤3 初級、≤6 中級、其餘高級
SIGNAL_Z_COLUMNS = [f"{c}_z" for c in SIGNAL_COLUMNS]
PIG_RIDGE_ALPHA = 20.0  # 留一法掃過 0/1/5/20/50，20 在三級分類正確率、±1 級內、MAE 三項都穩定較好，取整數值


def henle_to_tier(level: int) -> int:
    return int(np.searchsorted(HENLE_TIER_EDGES, level))  # 1~3→0, 4~6→1, 7~9→2


def fit_pig_henle_weights(df: pd.DataFrame, henle_ref: dict[int, tuple[int, str]],
                           alpha: float = PIG_RIDGE_ALPHA) -> dict:
    """直接在「已知真實 Henle 等級」的曲子上做 ridge regression（z-score 特徵 → Henle
    等級），取代舊做法「借用 CIPI 652 首完整樂譜訓練出的權重」。截距不加正則化
    （只懲罰斜率，避免系統性偏移被正則化拉歪）。"""
    piece_ids = df["piece_id"].astype(int)
    known_mask = piece_ids.map(lambda pid: pid in henle_ref)
    known_df = df[known_mask.values]
    if len(known_df) < len(SIGNAL_Z_COLUMNS) + 1:
        raise ValueError(f"已知 Henle 等級的曲子只有 {len(known_df)} 首，不足以訓練 {len(SIGNAL_Z_COLUMNS)} 個特徵的模型。")
    y = known_df["piece_id"].astype(int).map(lambda pid: henle_ref[pid][0]).values.astype(float)
    X = known_df[SIGNAL_Z_COLUMNS].values.astype(float)
    A = np.hstack([X, np.ones((len(X), 1))])
    AtA = A.T @ A + alpha * np.eye(A.shape[1])
    AtA[-1, -1] -= alpha  # 截距那一項不正則化
    coef = np.linalg.solve(AtA, A.T @ y)
    return {"z_columns": SIGNAL_Z_COLUMNS, "w": coef[:-1].tolist(), "b": float(coef[-1]),
            "alpha": alpha, "n_fit": int(len(known_df))}


def predict_henle_score(df: pd.DataFrame, weights: dict) -> np.ndarray:
    """套用 `fit_pig_henle_weights()` 訓練出的權重，算連續的 Henle 預測值。"""
    Z = df[weights["z_columns"]].values.astype(float)
    return Z @ np.array(weights["w"]) + weights["b"]


def load_henle_reference() -> dict[int, tuple[int, str]]:
    """PIG piece_id → (Henle 等級, 配對層級)。等級執行時才從本機 CIPI index.json 讀。"""
    from validate_piece_difficulty import HENLE_REFERENCE, load_henle_labels

    index = load_henle_labels()
    return {pid: (int(index[key]["henle"]), level) for pid, key, level in HENLE_REFERENCE if key in index}


def assign_henle_tiers(df: pd.DataFrame, henle_ref: dict[int, tuple[int, str]]) -> pd.DataFrame:
    df = df.copy()
    weights = fit_pig_henle_weights(df, henle_ref)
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
        tiered = assign_henle_tiers(df, load_henle_reference())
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

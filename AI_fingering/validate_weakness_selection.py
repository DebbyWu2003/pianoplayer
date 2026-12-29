"""國科會計畫 4-3「弱點導向選曲」演算法驗證：模擬學習者，不用真實學生資料。

為什麼要用模擬，不是真實資料
----
目前系統還沒有真實學生的練習紀錄（`learning_progress.json` 只在開發時塞過
合成資料測試，測完就清掉了）。這份驗證**不是**要證明「弱點導向選曲真的能
幫學生進步更快」——那需要真實學生的縱貫資料，模擬做不到，老實承認這個
限制。這份驗證能做、而且值得做的是：**檢查 `weakness_selection.py` 這支
演算法本身的邏輯有沒有達到它宣稱的效果**——

1. **弱點偵測的穩健性**：`weakest_dimension()` 只拿「全部歷史平均分數」判斷，
   單次測驗分數一定有雜訊（同一個人同一個弱點，每次彈的分數不會剛好一樣）。
   在雜訊存在的情況下，它還能不能穩定抓到真正的弱點？
2. **選曲是否真的對症**：`recommend_by_weakness()` 選出來的曲子，在候選池
   （跟 `candidate_pool()` 完全同一個候選池，確保比較公平）裡，是不是真的
   比「不管弱點、只挑最簡單的下一首」（difficulty-only 基準）、或「候選池
   裡隨機挑一首」（random 基準）更貼近那個弱點對應的曲目技巧特徵？
3. **候選池多常是空的**：`docs/weakness_selection_report_2026-12-15.md` 曾經
   誠實記錄「目前嚴格線性解鎖下，候選池『高一級』幾乎都是空的」這個已知限制
   （當時 CIPI 只收錄到 Henle 1-3，全部擠在 tier 0）；這裡用模擬掃過全部
   可能的進度位置量化這個限制，2026-12-23 擴充 CIPI 到 henle_max=9 之後
   重新量化一次，確認擴充後的改善幅度。

這份驗證跟計畫書 4-3 原文「比較本方法 vs 只看難度 vs 隨機選曲三者對弱點
覆蓋率」的設計精神一致，只是因為沒有真實學生，覆蓋率改成「候選池內的
特徵百分位數」這個可以離線算的代理指標。

方法
----
對三個弱點維度（note_accuracy／timing／articulation）分別模擬「假學習者」：
- 用 `make_synthetic_attempts()` 生出 5 筆假練習紀錄，被指定的弱點維度分數
  明顯偏低（平均 40 分），其餘兩維度正常（平均 78 分），兩者都加常態雜訊
  （低雜訊 sd=6、高雜訊 sd=18 兩組，模擬「弱點明顯」vs「弱點不穩定、常被
  雜訊蓋過」兩種情境）。
- 進度狀態（`unlocked_up_to_tier`／`passed_piece_ids`）在**全部曲目範圍**
  隨機取樣（2026-12-23 混合曲庫擴充到 CIPI henle_max=9、三個 tier 都有候選
  曲目之後，不用再像舊版那樣限制在 tier 0 範圍——候選池本來就大多非空了）；
  候選池還是偶爾會空（例如某個 tier 的 CIPI 剛好都被標成已過關），一樣算
  進統計裡，另外用全範圍進度掃描單獨量化空缺率。
  2026-12-29 補充：解鎖機制從「單一索引、一次解鎖一首」改成「整層一起
  解鎖、過關比例達門檻才晉級」之後，這裡隨機取樣「已解鎖範圍內任意子集
  已過關」的模擬狀態，第一次變成**真的對應真實系統可能出現的狀態**——
  舊機制下只有「已解鎖的曲子裡，剛好 0～1 首沒過關」是真實系統會出現的
  狀態，這份模擬當時刻意取樣任意子集，是為了量化「如果候選池有得選，
  弱點導向選得好不好」這個演算法邏輯本身的問題，不代表那個狀態在舊機制
  下真的會發生——這次解鎖機制改了，不用再特別強調這個落差。
- 對每筆模擬，分別跑「弱點導向」「只看難度（candidate_pool 裡挑最簡單的）」
  「隨機」三種選曲策略，算選出來的曲子在候選池裡對應弱點特徵的百分位數
  （1.0＝候選池裡最貼近這個弱點的曲子，0.5＝隨機挑選的期望值）。
- 用 Wilcoxon signed-rank（配對、非參數，因為百分位數分布不是常態）檢定
  「弱點導向」是否顯著優於另外兩個基準。

能證明什麼、不能證明什麼
----
✅ 能證明：演算法邏輯正確地利用了弱點訊號（比忽略訊號的基準更貼近弱點），
   而且在合理雜訊範圍內，弱點偵測步驟不會被單次測驗的雜訊帶偏。
❌ 不能證明：弱點導向選曲真的讓學生進步更快、或配對規則（timing→密集曲、
   articulation→換指負擔重的曲子）本身是教學上最優的對應——這兩點都需要
   真實學生資料才能驗證，目前沒有，誠實記錄為限制。

用法
----
    python validate_weakness_selection.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from learning_progress import sorted_tiers
from weakness_selection import WEAKNESS_DIMENSIONS, candidate_pool, weakest_dimension

SEED = 42
N_TRIALS_PER_CONDITION = 300
N_ATTEMPTS = 5
WEAK_MEAN = 40.0
STRONG_MEAN = 78.0
NOISE_LEVELS = {"低雜訊(sd=6)": 6.0, "高雜訊(sd=18)": 18.0}
N_EMPTINESS_TRIALS = 500


def make_synthetic_attempts(weak_dim: str, rng: np.random.Generator, noise_sd: float,
                             n_attempts: int = N_ATTEMPTS) -> list[dict]:
    """生出 `n_attempts` 筆假練習紀錄：`weak_dim` 平均偏低，其餘兩維正常，
    都加常態雜訊並裁切到 0~100（跟真實分數同一個值域）。"""
    attempts = []
    for _ in range(n_attempts):
        record = {}
        for dim in WEAKNESS_DIMENSIONS:
            mean = WEAK_MEAN if dim == weak_dim else STRONG_MEAN
            value = float(np.clip(rng.normal(mean, noise_sd), 0.0, 100.0))
            record[dim] = value
        attempts.append(record)
    return attempts


def make_synthetic_state(tiers_df: pd.DataFrame, weak_dim: str, rng: np.random.Generator,
                          noise_sd: float) -> dict:
    """隨機取一個進度位置（解鎖到第幾層）＋隨機已過關子集，搭配模擬的練習
    紀錄，組成一份完整的假 `state`。2026-12-23 擴充 CIPI 到 henle_max=9
    之後，三個 tier 都有 CIPI 候選曲目了，不再需要像舊版那樣把取樣範圍
    限制在 tier 0 才能保證候選池大多非空——直接在全部曲目範圍內取樣。
    2026-12-29：解鎖機制改成整層一起解鎖之後，「已解鎖範圍內任意子集已
    過關」本身就是真實系統會出現的狀態（同層內哪一首先過關不受限制），
    不再只是為了測試演算法邏輯而刻意構造的假設狀態。"""
    max_tier = int(tiers_df["tier_index"].max())
    frontier_tier = int(rng.integers(0, max_tier + 1))

    eligible_ids = tiers_df.loc[tiers_df["tier_index"] <= frontier_tier, "piece_id"].tolist()
    n_passed = int(rng.integers(0, len(eligible_ids) + 1))
    passed_piece_ids = rng.choice(eligible_ids, size=n_passed, replace=False).tolist() if n_passed else []

    return {
        "unlocked_up_to_tier": frontier_tier,
        "passed_piece_ids": [int(pid) for pid in passed_piece_ids],
        "attempts": make_synthetic_attempts(weak_dim, rng, noise_sd),
    }


def recommend_by_weakness_in_pool(pool: pd.DataFrame, dim: str) -> pd.Series:
    """跟 `weakness_selection.recommend_by_weakness()` 同一套選曲規則，但直接
    吃已經算好的候選池（避免重算一次 `candidate_pool`，也方便三種策略共用
    同一個候選池比較）。"""
    if dim == "note_accuracy":
        return pool.sort_values("difficulty_score").iloc[0]
    if dim == "timing":
        score = pool["note_density_z"].fillna(0) + pool["interval_velocity_z"].fillna(0)
        return pool.loc[score.idxmax()]
    score = pool["finger_cost_z"].fillna(pool["finger_cost_z"].min())
    return pool.loc[score.idxmax()]


def recommend_difficulty_only(pool: pd.DataFrame) -> pd.Series:
    """基準 1：不管弱點，就是候選池裡難度最低（最該接下來練）的那一首——
    等同「有弱點選曲功能以前，系統原本就會做的事」。"""
    return pool.sort_values("difficulty_score").iloc[0]


def recommend_random(pool: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """基準 2：候選池裡隨機挑一首。"""
    idx = rng.integers(0, len(pool))
    return pool.iloc[idx]


def feature_percentile(pool: pd.DataFrame, row: pd.Series, dim: str) -> float:
    """選出來的這首曲子，在候選池裡對應弱點維度的特徵百分位數（0~1）。
    1.0＝候選池裡最貼近這個弱點的曲子；隨機挑選的期望值是 0.5（排序型
    百分位數的對稱性質，可以當基準檢查用）。"""
    if dim == "note_accuracy":
        feature = pool["difficulty_score"]
        value = row["difficulty_score"]
        return float((feature >= value).mean())
    if dim == "timing":
        feature = pool["note_density_z"].fillna(0) + pool["interval_velocity_z"].fillna(0)
        value = float(row.get("note_density_z") or 0) + float(row.get("interval_velocity_z") or 0)
        return float((feature <= value).mean())
    feature = pool["finger_cost_z"].fillna(pool["finger_cost_z"].min())
    value = row.get("finger_cost_z")
    value = float(value) if pd.notna(value) else float(pool["finger_cost_z"].min())
    return float((feature <= value).mean())


def run_dimension_sweep(tiers_df: pd.DataFrame, dim: str, noise_label: str, noise_sd: float,
                         rng: np.random.Generator, n_trials: int = N_TRIALS_PER_CONDITION) -> pd.DataFrame:
    rows = []
    for _ in range(n_trials):
        state = make_synthetic_state(tiers_df, dim, rng, noise_sd)
        detected = weakest_dimension(state)
        pool = candidate_pool(tiers_df, state)
        pool_empty = pool.empty
        pct_weakness = pct_difficulty = pct_random = None
        if not pool_empty:
            pct_weakness = feature_percentile(pool, recommend_by_weakness_in_pool(pool, dim), dim)
            pct_difficulty = feature_percentile(pool, recommend_difficulty_only(pool), dim)
            pct_random = feature_percentile(pool, recommend_random(pool, rng), dim)
        rows.append({
            "true_weak_dim": dim, "noise_condition": noise_label,
            "detected_dim": detected, "detection_correct": detected == dim,
            "pool_size": len(pool), "pool_empty": pool_empty,
            "percentile_weakness": pct_weakness, "percentile_difficulty_only": pct_difficulty,
            "percentile_random": pct_random,
        })
    return pd.DataFrame(rows)


def run_frontier_emptiness_sweep(tiers_df: pd.DataFrame, rng: np.random.Generator,
                                  n_trials: int = N_EMPTINESS_TRIALS) -> pd.DataFrame:
    """跟選曲策略無關，單純掃過「隨機進度位置＋隨機已過關子集」，量化
    候選池是空的比例——把 `weakness_selection_report_2026-12-15.md` 已經
    質化記錄的已知限制，換成一個可以引用的數字。"""
    max_tier = int(tiers_df["tier_index"].max())
    rows = []
    for _ in range(n_trials):
        frontier_tier = int(rng.integers(0, max_tier + 1))
        eligible_ids = tiers_df.loc[tiers_df["tier_index"] <= frontier_tier, "piece_id"].tolist()
        n_passed = int(rng.integers(0, len(eligible_ids) + 1))
        passed_piece_ids = rng.choice(eligible_ids, size=n_passed, replace=False).tolist() if n_passed else []
        state = {
            "unlocked_up_to_tier": frontier_tier,
            "passed_piece_ids": [int(pid) for pid in passed_piece_ids],
            "attempts": [],
        }
        pool = candidate_pool(tiers_df, state)
        rows.append({"frontier_tier": frontier_tier, "pool_empty": pool.empty, "pool_size": len(pool)})
    return pd.DataFrame(rows)


def _wilcoxon_p(a: pd.Series, b: pd.Series) -> float | None:
    """配對 Wilcoxon signed-rank 檢定的 p 值；兩邊完全相同（差值全為 0，
    scipy 會報錯）時視為沒有差異，回傳 1.0。"""
    diff = (a - b).dropna()
    if len(diff) == 0 or (diff == 0).all():
        return 1.0
    return float(stats.wilcoxon(a, b).pvalue)


def summarize(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dim, noise), group in trials.groupby(["true_weak_dim", "noise_condition"]):
        non_empty = group[~group["pool_empty"]]
        row = {
            "true_weak_dim": dim, "noise_condition": noise,
            "n_trials": len(group),
            "detection_accuracy": group["detection_correct"].mean(),
            "pool_empty_rate": group["pool_empty"].mean(),
            "mean_percentile_weakness": non_empty["percentile_weakness"].mean(),
            "mean_percentile_difficulty_only": non_empty["percentile_difficulty_only"].mean(),
            "mean_percentile_random": non_empty["percentile_random"].mean(),
        }
        if len(non_empty) >= 2:
            row["p_weakness_vs_difficulty_only"] = _wilcoxon_p(
                non_empty["percentile_weakness"], non_empty["percentile_difficulty_only"])
            row["p_weakness_vs_random"] = _wilcoxon_p(
                non_empty["percentile_weakness"], non_empty["percentile_random"])
        else:
            row["p_weakness_vs_difficulty_only"] = None
            row["p_weakness_vs_random"] = None
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    tiers_df = pd.read_csv("piece_tiers.csv")
    rng = np.random.default_rng(SEED)

    all_trials = []
    for dim in WEAKNESS_DIMENSIONS:
        for noise_label, noise_sd in NOISE_LEVELS.items():
            all_trials.append(run_dimension_sweep(tiers_df, dim, noise_label, noise_sd, rng))
    trials = pd.concat(all_trials, ignore_index=True)
    trials.to_csv("weakness_validation_trials.csv", index=False)
    print(f"逐筆模擬結果已存到 weakness_validation_trials.csv（{len(trials)} 筆）\n")

    summary = summarize(trials)
    summary.to_csv("weakness_validation_summary.csv", index=False)
    print("=== 依弱點維度 × 雜訊程度的驗證摘要 ===")
    for _, row in summary.iterrows():
        print(f"\n【{row['true_weak_dim']} / {row['noise_condition']}】（n={row['n_trials']}）")
        print(f"  弱點偵測正確率：{row['detection_accuracy']:.1%}")
        print(f"  候選池是空的比例（此條件下，全部曲目範圍內取樣）：{row['pool_empty_rate']:.1%}")
        print(f"  平均百分位數　弱點導向={row['mean_percentile_weakness']:.3f}　"
              f"只看難度={row['mean_percentile_difficulty_only']:.3f}　"
              f"隨機={row['mean_percentile_random']:.3f}")
        if row["p_weakness_vs_difficulty_only"] is not None:
            print(f"  Wilcoxon p 值　弱點導向 vs 只看難度：{row['p_weakness_vs_difficulty_only']:.2e}　"
                  f"弱點導向 vs 隨機：{row['p_weakness_vs_random']:.2e}")

    print("\n=== 候選池空缺率（全範圍進度掃描，不限 tier 0） ===")
    emptiness = run_frontier_emptiness_sweep(tiers_df, rng)
    emptiness.to_csv("weakness_validation_emptiness_sweep.csv", index=False)
    overall_empty_rate = emptiness["pool_empty"].mean()
    print(f"整體候選池空缺率：{overall_empty_rate:.1%}（n={len(emptiness)} 次隨機進度取樣）")
    sorted_df = sorted_tiers(tiers_df)
    cipi_by_tier = sorted_df[sorted_df["source"] == "CIPI"]["tier_index"].value_counts().sort_index()
    print("（CIPI 各 tier 曲目數，決定候選池非空機率——", end="")
    print("；".join(f"tier {t}：{n} 首" for t, n in cipi_by_tier.items()), end="")
    print("；2026-12-23 之前只有 tier 0 有 CIPI，之後擴充到 henle_max=9 涵蓋全部三個 tier）")


if __name__ == "__main__":
    main()

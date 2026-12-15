"""方向 2 / 國科會計畫 4-3：依弱點安排下一首練習曲——演算法本身。

背景
----
`docs/mixed_repertoire_report_2026-12-15.md` 把混合曲庫的「資料」準備好了
（261 首都有 `piece_difficulty.SIGNAL_COLUMNS` 的 4 個技巧特徵），但「怎麼從
練習紀錄判斷弱點、怎麼挑下一首」這個演算法本身還沒寫。這支模組補上這一塊，
照 2026-12-15 使用者逐項確認過的設計：

1. **弱點輸入**：段落層級診斷（4-1）還沒做，不等它——直接用 `attempts` 裡
   整首曲子的聲音分項分數當弱點依據（使用者同意的退讓）。
2. **弱點範圍**：只看 `note_accuracy`／`timing`／`articulation` 三項，力度
   （`dynamics`）先不管——4 個技巧特徵裡沒有一項能對應到「力度」，與其硬湊
   一個關聯，不如老實跳過（使用者同意）。
3. **弱點怎麼算**：全部歷史的平均分數（不是只看最近幾次、不加衰減權重），
   使用者明確要求「想要全部歷史都算」。
4. **弱點配對到曲子特性**：
   - `timing` 不穩 → 音符密集或音程速度快的曲子更考驗節奏穩定度，
     用 `note_density_z + interval_velocity_z` 的合計排序。
   - `articulation` 不順 → 換指負擔重的曲子更考驗奏法控制，用
     `finger_cost_z` 排序。
   - `note_accuracy` 偏低 → 不急著加難度，先穩準確度，用
     `difficulty_score` 由低到高排序（挑候選範圍內較簡單的）。
   這份對應關係沒有文獻依據，是跟使用者討論後的合理猜測，不是已驗證的
   結論——之後若要寫進論文，要照實記錄「規則依據」就是這份對話的推理，
   不是既有理論。
5. **候選池**：計畫書 4-3 原文「候選曲目限於學習者目前程度（以其正在練習之
   曲目的難度等級估計）的同級或高一級」「候選曲目以混合曲庫中具難度分級的
   CIPI 完整曲目為主，PIG 片段不作為推薦對象」——沿用這個既有決定，不是
   這次新訂的。另外加了一條：**只從已經解鎖的曲子裡選**（呼應下一段「不影響
   現有功能」的要求，不會讓推薦曝露還沒解鎖的內容）。這代表在目前嚴格依序
   解鎖的機制下，「高一級」實務上幾乎都是空的（線性解鎖還沒推進到下一層時，
   下一層的曲子本來就還沒解鎖）——這份推薦大多數時候是在「同一層、已解鎖、
   還沒過關」的曲子裡挑，是已知限制，不是沒做到位。

跟既有解鎖機制的關係（刻意設計成「加法」，不是「替換」）
----
`learning_progress.py` 的 `unlocked_up_to_index`／`is_unlocked()`／
`mark_passed()` 完全不動——使用者明確要求「真的接進去，但不要影響現有功能」。
這支模組只多提供一個「建議練習哪一首」的推薦結果，純粹是 UI 上的額外提示
（`learning_app.py` 加一段「💡 建議練習」），候選範圍本身就限定在「已經解鎖」
的曲子裡（`is_unlocked()` 過濾），不會讓使用者看到還沒解鎖的曲子、也不會讓
任何曲子因為被推薦就提早解鎖。既有的線性解鎖、過關判定、測驗流程一行都沒改。

用法
----
  from weakness_selection import recommend_by_weakness
  rec = recommend_by_weakness(tiers_df, state)
  if rec:
      print(rec["piece_id"], rec["reason"])
"""

from __future__ import annotations

import pandas as pd

from learning_progress import is_unlocked, sorted_tiers

WEAKNESS_DIMENSIONS = ["note_accuracy", "timing", "articulation"]  # 力度（dynamics）故意不含在內，見檔頭第 2 點
MIN_SAMPLES_PER_DIMENSION = 3  # 樣本太少時這個平均值本身就不可靠，沿用專案一貫「樣本太少不判斷」的原則

_DIMENSION_LABEL_ZH = {"note_accuracy": "音符正確性", "timing": "節奏穩定度", "articulation": "奏法"}


def weakness_scores(state: dict) -> dict[str, tuple[float | None, int]]:
    """三個弱點維度的「全部歷史平均分數」(0~100，越低越弱) 與樣本數。
    樣本數 0 時平均分數回傳 None（避免 0/0）。"""
    buckets: dict[str, list[float]] = {d: [] for d in WEAKNESS_DIMENSIONS}
    for attempt in state.get("attempts", []):
        for dim in WEAKNESS_DIMENSIONS:
            value = attempt.get(dim)
            if value is not None:
                buckets[dim].append(float(value))
    return {
        dim: (sum(values) / len(values) if values else None, len(values))
        for dim, values in buckets.items()
    }


def weakest_dimension(state: dict, min_samples: int = MIN_SAMPLES_PER_DIMENSION) -> str | None:
    """樣本數足夠的維度裡，平均分數最低的那一個；全部維度樣本都不足則回傳 None
    （代表還不足以判斷弱點，呼叫端應該顯示「還需要多練幾次才能看出弱點」，
    不要硬推薦）。"""
    scores = weakness_scores(state)
    eligible = {dim: avg for dim, (avg, n) in scores.items() if avg is not None and n >= min_samples}
    if not eligible:
        return None
    return min(eligible, key=eligible.get)


def candidate_pool(tiers_df: pd.DataFrame, state: dict) -> pd.DataFrame:
    """候選曲目：已經解鎖、還沒過關、CIPI 完整曲目、難度層＝目前前緣所在層
    或高一層（計畫書 4-3「同級或高一級」）。"""
    sorted_df = sorted_tiers(tiers_df)
    frontier_idx = min(state.get("unlocked_up_to_index", 0), len(sorted_df) - 1)
    frontier_tier = sorted_df.iloc[frontier_idx]["tier_index"]
    passed = set(state.get("passed_piece_ids", []))

    pool = sorted_df[
        (sorted_df["source"] == "CIPI")
        & (sorted_df["tier_index"].isin([frontier_tier, frontier_tier + 1]))
        & (~sorted_df["piece_id"].isin(passed))
    ]
    unlocked_mask = pool["piece_id"].apply(lambda pid: is_unlocked(int(pid), tiers_df, state))
    return pool[unlocked_mask]


def recommend_by_weakness(tiers_df: pd.DataFrame, state: dict) -> dict | None:
    """回傳 {"piece_id", "composer", "title", "dimension", "dimension_label", "reason"}，
    候選池是空的、或弱點樣本不足時回傳 None（呼叫端自行決定顯示什麼訊息，
    這支函式不負責文案）。"""
    pool = candidate_pool(tiers_df, state)
    if pool.empty:
        return None
    dim = weakest_dimension(state)
    if dim is None:
        return None

    if dim == "note_accuracy":
        row = pool.sort_values("difficulty_score").iloc[0]
        reason = "最近音符正確性偏低，先挑一首難度沒有增加的曲子穩住準確度。"
    elif dim == "timing":
        score = pool["note_density_z"].fillna(0) + pool["interval_velocity_z"].fillna(0)
        row = pool.loc[score.idxmax()]
        reason = "最近節奏穩定度偏弱，這首音符較密集／音程速度較快，適合練節奏穩定度。"
    else:  # articulation
        row = pool.loc[pool["finger_cost_z"].fillna(pool["finger_cost_z"].min()).idxmax()]
        reason = "最近奏法分數偏弱，這首換指負擔較重，適合練奏法控制。"

    return {
        "piece_id": int(row["piece_id"]), "composer": row["composer"], "title": row["title"],
        "dimension": dim, "dimension_label": _DIMENSION_LABEL_ZH[dim], "reason": reason,
    }

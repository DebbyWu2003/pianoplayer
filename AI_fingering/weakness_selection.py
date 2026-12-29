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
   現有功能」的要求，不會讓推薦曝露還沒解鎖的內容）。

   ⚠️ 2026-12-15～2026-12-29 之間的已知限制、2026-12-29 已經修正一半：當時
   `learning_progress.py` 是嚴格依序、一次只解鎖一首的單一索引機制，推論
   下來「已解鎖但還沒過關」的曲子任何時刻最多只有 1 首（能推進到第 i 格，
   代表第 i-1 格以前全部都已經過關）——也就是說候選池「同層」實際上也幾乎
   永遠只有 0～1 首可選，不只「高一級」那半空，整個候選池多半沒有真正的
   「選擇」可言。2026-12-29 把解鎖機制改成「整層一起解鎖」（見
   `learning_progress.tier_progress()`／`UNLOCK_TIER_PASS_THRESHOLD`）之後，
   「同層」這半才真的有意義——同一層全部曲子一開始就解鎖，候選池會是
   「這層已解鎖、還沒過關」的所有曲子，弱點導向選曲才有實際選擇空間。
   「高一級」那半維持原狀，**仍然恆空**：候選曲子的 tier 必須同時滿足
   `is_unlocked()`（tier_index ≤ 目前前緣層），下一層定義上還沒解鎖，這是
   刻意的設計（不曝露還沒解鎖的內容），不是漏做。

跟既有解鎖機制的關係（刻意設計成「加法」，不是「替換」）
----
`learning_progress.py` 的 `unlocked_up_to_tier`／`is_unlocked()`／
`mark_passed()` 本身的行為這次（2026-12-29）改了（見上一點），但這支模組
跟它的介面沒變——使用者明確要求「真的接進去，但不要影響既有的過關判定／
測驗流程」。這支模組只多提供一個「建議練習哪一首」的推薦結果，純粹是 UI
上的額外提示（`learning_app.py` 加一段「💡 建議練習」），候選範圍本身就限定
在「已經解鎖」的曲子裡（`is_unlocked()` 過濾），不會讓使用者看到還沒解鎖的
曲子、也不會讓任何曲子因為被推薦就提早解鎖。過關判定、測驗流程一行都沒改。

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
    或高一層（計畫書 4-3「同級或高一級」；高一層目前恆空，見檔頭說明）。"""
    sorted_df = sorted_tiers(tiers_df)
    frontier_tier = state.get("unlocked_up_to_tier", 0)
    passed = set(state.get("passed_piece_ids", []))

    pool = sorted_df[
        (sorted_df["source"] == "CIPI")
        & (sorted_df["tier_index"].isin([frontier_tier, frontier_tier + 1]))
        & (~sorted_df["piece_id"].isin(passed))
    ]
    unlocked_mask = pool["piece_id"].apply(lambda pid: is_unlocked(int(pid), tiers_df, state))
    return pool[unlocked_mask]


def tier_has_unpassed_non_candidate_pieces(tiers_df: pd.DataFrame, state: dict) -> bool:
    """目前前緣層裡，是不是還有「不算候選池推薦對象、但還沒過關」的曲子
    （目前唯一的情況是 PIG：候選池只從 CIPI 挑，但晉級門檻
    `learning_progress.mark_passed()` 是算整層、不分來源）。2026-12-29 新增：
    候選池空的時候，呼叫端（`learning_app.describe_weakness_recommendation()`）
    要用這個區分「這層可推薦的曲子都過關了，還有其他曲子要練才能補滿門檻」
    跟「單純還沒解鎖夠多/弱點不夠明顯」兩種情況，文案不該混為一談——但用詞
    不能提到 PIG/CIPI 這種學生端看不到的內部資料集名稱，只能講「推薦範圍」。
    """
    frontier_tier = state.get("unlocked_up_to_tier", 0)
    passed = set(state.get("passed_piece_ids", []))
    tier_rows = tiers_df[(tiers_df["tier_index"] == frontier_tier) & (tiers_df["source"] != "CIPI")]
    if tier_rows.empty:
        return False
    return bool((~tier_rows["piece_id"].astype(int).isin(passed)).any())


def recommend_by_weakness(tiers_df: pd.DataFrame, state: dict) -> dict | None:
    """回傳 {"piece_id", "composer", "title", "tier_label", "dimension", "dimension_label", "reason"}，
    候選池是空的、或弱點樣本不足時回傳 None（呼叫端自行決定顯示什麼訊息，
    這支函式不負責文案）。2026-12-29 新增 `tier_label`：學習系統的選曲清單
    拆成三個難度層分頁之後，呼叫端要知道推薦的這首在哪一層，才能告訴使用者
    該去點哪個分頁。"""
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
        "tier_label": row["tier_label"],
        "dimension": dim, "dimension_label": _DIMENSION_LABEL_ZH[dim], "reason": reason,
    }

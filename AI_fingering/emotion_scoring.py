"""Phase B3（聲音/情緒評分計劃 §5）：情緒一致性評分與建議。

背景
----
依 Juslin 的 lens model：情緒沒有標準答案，這裡評的是「使用者想表達的情緒
方向，演奏線索有沒有往那個方向走」（類別一致性），以及「該激動的地方有沒有
比該平靜的地方更激動」（arousal 曲線跟隨度，不指定情緒時的主分數）。

方法
----
1. `category_consistency_score(cues, emotion)`：使用者選了目標情緒時用。
   把 `expression_cues.extract_cues()` 的 7 個線索統一轉成「正值＝偏向情緒表
   方向 +1 那一端」的符號（`_signed_cue_vector()`），跟
   `emotion_cue_profiles.get_profile(emotion)` 的方向向量做加權 cosine
   similarity，只算方向不是 0 的線索，片段平均後從 [-1,1] 映射到 0-100。
2. `arousal_following_score(perf_arousal, target_arousal)`：Spearman(目標,
   演奏)，映射到 0-100。這是「不指定」模式的主分數，也是所有模式都該看的
   參考分數。⚠️ 樂譜端 arousal 效度只有 r≈0.2（VGMIDI 驗證，見
   `docs/expressive_decode_report.md`），這個分數的 `notes_zh` 一定會標示
   「參考用」，不是真的準。
3. `target_arousal_from_reference(reference)`：B3-2 的目標曲線沒有 MusicXML
   時的退路——用 `compute_local_arousal()` 作用在參考序列上，逐小節平均。
   ⚠️ **已知限制**：`reference`（`transcribe_notes.py` 存的固定指法參考）沒有
   力度資料（跟 A3-3「力度目標符合度沒有接上真實資料」是同一個缺口），這裡
   對所有音符用**同一個假設 velocity**（`DEFAULT_REFERENCE_VELOCITY=64`），
   等於 arousal 公式裡的 dynamics 成分變成常數、不貢獻任何變化，算出來的
   「目標曲線」只反映速度/音程/斷奏三個成分，不是完整的四成分版本（跟
   `expression_cues.compute_local_arousal()` 用在真實演奏上的完整版本不對等，
   這裡誠實註記，不是忘記接上）。有 MusicXML 可用時，應該優先用
   `expression_analysis.analyze_expression()` 的逐小節 arousal 當目標曲線
   （這支模組沒有實作那條路徑，留給呼叫端自己對齊後直接傳數字進來）。
4. `generate_advice(cues, emotion)`：找出「跟目標方向差最多」的 2–3 個線索，
   套 `ADVICE_TEMPLATES_ZH` 的中文模板。

用法
----
    from expression_cues import extract_cues
    from emotion_scoring import category_consistency_score, arousal_following_score, generate_advice

    cues = extract_cues(alignment, pedal)
    consistency = category_consistency_score(cues, "悲傷")
    advice = generate_advice(cues, "悲傷")
"""

from __future__ import annotations

import pandas as pd
from scipy import stats

from emotion_cue_profiles import CUE_NAMES, get_profile
from expression_cues import BEATS_PER_MEASURE, _robust_zscore
from expressive_pipeline import compute_local_arousal

MIN_SEGMENTS_FOR_CONSISTENCY = 2  # 片段數少於這個，cosine similarity 平均值不可靠
MIN_SEGMENTS_FOR_SPEARMAN = 4  # Spearman 相關性至少要這麼多對才計算
DEFAULT_REFERENCE_VELOCITY = 64.0  # `reference` 沒有力度資料時的中性假設值（見檔頭已知限制）


def _signed_cue_vector(cues: pd.DataFrame) -> pd.DataFrame:
    """把 `extract_cues()` 的 7 個線索統一轉成「正值＝偏向情緒表方向 +1 那一端」
    的符號：
      - `tempo_ratio`：B1 定義是局部速度÷整首速度，數值小＝彈得快，跟情緒表
        「速度：+1＝快」方向相反，這裡轉成 `1 - tempo_ratio` 翻正。
      - `attack_sharpness`：B1 定義是片段÷整首的比值，>1＝比整首更尖銳，跟
        情緒表「起音：+1＝強」方向一致，轉成 `attack_sharpness - 1` 置中。
      - `level`/`level_var`：B1 已經是 z-score，正值＝比整首大聲/變化大，跟
        情緒表方向一致，不用轉。
      - `legato`/`legato_var`/`timing_var`：B1 回傳原始值（沒有跨片段正規化），
        這裡才對這三欄做跨片段 z-score（重用 `expression_cues._robust_
        zscore()`，跟 B1 處理 level/level_var 同一套方法），z-score 不翻轉
        正負號，正值＝比整首更圓滑/奏法更多變/時間更不規則，跟情緒表方向一致。
    """
    signed = pd.DataFrame(index=cues.index)
    signed["tempo_ratio"] = 1.0 - cues["tempo_ratio"]
    signed["level"] = cues["level"]
    signed["level_var"] = cues["level_var"]
    signed["legato"] = _robust_zscore(cues["legato"])
    signed["legato_var"] = _robust_zscore(cues["legato_var"])
    signed["timing_var"] = _robust_zscore(cues["timing_var"])
    signed["attack_sharpness"] = cues["attack_sharpness"] - 1.0
    return signed


def _weighted_cosine_similarity(signed_row: pd.Series, profile: dict) -> float | None:
    numerator = denom_a = denom_b = 0.0
    used = 0
    for cue_name, cue in profile.items():
        if cue.direction == 0:
            continue
        value = signed_row.get(cue_name)
        if value is None or pd.isna(value):
            continue
        numerator += cue.weight * cue.direction * value
        denom_a += cue.weight * cue.direction ** 2
        denom_b += cue.weight * value ** 2
        used += 1
    if used == 0 or denom_a <= 0 or denom_b <= 0:
        return None
    return numerator / (denom_a ** 0.5 * denom_b ** 0.5)


def category_consistency_score(cues: pd.DataFrame, emotion: str) -> dict:
    profile = get_profile(emotion)
    if profile is None:
        return {
            "raw": {}, "score_0_100": None, "n": 0,
            "notes_zh": [f"「{emotion}」沒有對應的線索方向表（可能是『不指定』），改用 arousal 曲線跟隨度。"],
        }
    if cues is None or cues.empty:
        return {"raw": {}, "score_0_100": None, "n": 0, "notes_zh": ["沒有片段資料可以評估。"]}

    signed = _signed_cue_vector(cues)
    sims = [
        _weighted_cosine_similarity(signed.iloc[i], profile)
        for i in range(len(signed))
    ]
    valid = [s for s in sims if s is not None]
    n = len(valid)
    if n < MIN_SEGMENTS_FOR_CONSISTENCY:
        return {
            "raw": {"per_segment": sims}, "score_0_100": None, "n": n,
            "notes_zh": [f"可評估的片段數太少（{n} < {MIN_SEGMENTS_FOR_CONSISTENCY}），不計分。"],
        }
    overall = sum(valid) / n
    score = 100 * max(0.0, min(1.0, (overall + 1) / 2))
    return {
        "raw": {"per_segment": sims, "overall_cosine": overall},
        "score_0_100": score, "n": n,
        "notes_zh": [f"跟「{emotion}」的表情線索方向一致程度：{score:.0f}/100（逐片段平均）。"],
    }


def arousal_following_score(perf_arousal, target_arousal) -> dict:
    """`perf_arousal`/`target_arousal`：位置對齊的兩條曲線（例如都是依小節號
    排序的逐片段 arousal）。長度不一樣時（例如使用者沒彈到參考最後幾個小節）
    截到比較短的那個，用能對上的部分計分，不直接報錯——跟專案一貫「資料不足
    就退回能做的範圍，不要整個放棄」的風格一致。
    """
    perf_list, target_list = list(perf_arousal), list(target_arousal)
    if len(perf_list) != len(target_list):
        n_common = min(len(perf_list), len(target_list))
        perf_list, target_list = perf_list[:n_common], target_list[:n_common]
    df = pd.DataFrame({"perf": perf_list, "target": target_list}).dropna()
    n = len(df)
    if n < MIN_SEGMENTS_FOR_SPEARMAN:
        return {
            "raw": {}, "score_0_100": None, "n": n,
            "notes_zh": [f"可比對的片段數太少（{n} < {MIN_SEGMENTS_FOR_SPEARMAN}），arousal 曲線跟隨度不計分。"],
        }
    rho, _ = stats.spearmanr(df["perf"], df["target"])
    if pd.isna(rho):
        return {"raw": {}, "score_0_100": None, "n": n, "notes_zh": ["目標曲線沒有變化（例如全曲同一個值），無法算相關性。"]}
    score = 100 * max(0.0, min(1.0, (rho + 1) / 2))
    return {
        "raw": {"spearman_rho": float(rho)},
        "score_0_100": score, "n": n,
        "notes_zh": [
            f"演奏的激動程度曲線跟目標曲線的相關性：{score:.0f}/100（Spearman ρ={rho:.2f}）。"
            "⚠️ 參考用：樂譜端 arousal 的效度只驗證到 r≈0.2，這個分數不代表精確的對錯，"
            "只能看大方向。",
        ],
    }


def target_arousal_from_reference(reference: dict, *, seconds_per_quarter: float = 0.5) -> list[float]:
    """B3-2 沒有 MusicXML 時的退路：用 `compute_local_arousal()` 作用在
    `reference`（左右手合併）上，逐小節平均，回傳依小節號排序的清單——順序跟
    `expression_cues.extract_cues(..., segment="phrase")` 在同一份參考上切出來
    的片段順序一致（兩邊都是依小節號 0,1,2,... 排序），呼叫端可以直接位置對齊
    餵給 `arousal_following_score()`。⚠️ 力度用常數假設值，見本模組檔頭已知限制。
    """
    notes = []
    for hand_notes in reference.values():
        notes.extend(hand_notes)
    if not notes:
        return []
    df = pd.DataFrame(notes).sort_values("time").reset_index(drop=True)
    duration = df["duration"].fillna(1.0) if "duration" in df.columns else pd.Series(1.0, index=df.index)
    arousal_input = pd.DataFrame({
        "onset_time": df["time"] * seconds_per_quarter,
        "offset_time": (df["time"] + duration) * seconds_per_quarter,
        "onset_vel": DEFAULT_REFERENCE_VELOCITY,
        "temp_midi": df["pitch"],
    })
    arousal = compute_local_arousal(arousal_input)
    measure = (df["time"] // BEATS_PER_MEASURE).astype(int)
    return (
        pd.DataFrame({"measure": measure, "arousal": arousal})
        .groupby("measure")["arousal"].mean()
        .sort_index()
        .tolist()
    )


ADVICE_TEMPLATES_ZH = {
    "tempo_ratio": {+1: "這段速度偏慢，可以彈快一點。", -1: "這段速度偏快，可以放慢一點。"},
    "level": {+1: "這段力度偏小，可以彈大聲一點。", -1: "這段力度偏大，可以收斂一點。"},
    "level_var": {+1: "音量變化太小，可以讓強弱對比更明顯。", -1: "音量變化太大，可以彈得更平穩一點。"},
    "legato": {+1: "奏法偏斷奏，可以彈得更圓滑連貫。", -1: "奏法偏圓滑，可以讓分句/斷奏感更明顯。"},
    "legato_var": {+1: "奏法變化太少，可以讓圓滑/斷奏的對比更明顯。", -1: "奏法變化太多，可以讓整段奏法更一致。"},
    "timing_var": {+1: "時間太規律，可以讓節奏更有彈性變化。", -1: "時間不夠穩定，可以彈得更規律一點。"},
    "attack_sharpness": {+1: "起音不夠明顯，可以用更清楚的觸鍵。", -1: "起音太尖銳，可以用更柔和的觸鍵。"},
}


def generate_advice(cues: pd.DataFrame, emotion: str, *, top_n: int = 3) -> list[str]:
    profile = get_profile(emotion)
    if profile is None or cues is None or cues.empty:
        return []
    signed = _signed_cue_vector(cues)
    relevant = {name: cue for name, cue in profile.items() if cue.direction != 0}

    # 「跟目標方向對齊的程度」＝ weight × direction × 平均值；數值越小（越負）
    # 代表這個線索越偏離目標方向（方向錯或力度不足），不是看絕對值大小。
    aligned = {}
    for cue_name, cue in relevant.items():
        avg_value = signed[cue_name].mean(skipna=True)
        if pd.isna(avg_value):
            continue
        aligned[cue_name] = cue.weight * cue.direction * avg_value

    if not aligned:
        return [f"沒有足夠的資料可以針對「{emotion}」給建議。"]

    worst = sorted(aligned.items(), key=lambda kv: kv[1])[:top_n]
    notes = [f"你想表達「{emotion}」，這幾個地方可以再調整："]
    for cue_name, _ in worst:
        direction = relevant[cue_name].direction
        notes.append(ADVICE_TEMPLATES_ZH[cue_name][direction])
    return notes

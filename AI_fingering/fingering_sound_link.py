"""Phase A4（聲音/情緒評分計劃 §4，研究亮點）：指法 × 聲音的連結分析。

背景／假設
----
「使用者實際彈的指法跟 AI 建議不一樣、或人體工學負擔比較高的轉移，當下的聲音品質會
比較不穩」——具體來說，那個音的時間/力度會比周圍的音更不規律（拇指穿指和跨指含手指
1 的轉移是重點觀察對象，因為這類轉移最容易讓業餘演奏者手忙腳亂）。這是 Li 2026（最
接近的競爭研究）沒做的分析角度，見 `docs/related_work_survey_2026-10-29.md` §3 F3。

方法（跟計劃書一致）
----
1. 用 `(hand, onset)` 把 `pipeline.analyze()` 的 `transitions`（含 `match`/`cost_real`/
   `cost_diff`，只存「後音」的指法）接到逐音聲音異常值上。
2. 對每個轉移算兩個局部聲音異常值（都是「後音」相對於周圍音的異常程度）：
   - `timing_residual_abs_ms`：後音的 IOI（跟前一個音的間隔）跟前後幾個音 IOI 中位數
     的絕對差（毫秒）。
   - `velocity_anomaly`：後音的 velocity 跟前後幾個音 velocity 中位數的絕對差。
3. 分組比較（match vs mismatch、`cost_real` 上四分位 vs 下四分位、拇指相關轉移 vs
   其他），用 Mann–Whitney U 檢定 + Cliff's delta 效果量。

⚠️ 跟計劃書字面不完全一樣的地方（刻意的設計決定，不是漏看）
----
計劃書寫「後音的 |timing residual|」，字面上容易聯想到 `sound_metrics.timing()`
那種「扣掉 Theil–Sen 整體速度後的殘差」（需要一份獨立的參考樂譜）。**這裡改成完全
自我參照**：後音的 IOI 跟它周圍幾個音 IOI 中位數的差，不需要任何參考樂譜。理由：
- A4「研究版本」要在 PianoVAM 全部可用的錄音上跑（計劃書原文的要求），但 PianoVAM
  的錄音沒有對應的參考樂譜（A0 報告 §4、A6 報告 §0 已經記錄這個資料缺口）——如果
  堅持用需要參考的版本，A4 在 PianoVAM 上就完全跑不動。
- 這個自我參照版本其實更貼近計劃書假設句裡講的「IOI 不平均」，跟「velocity 突變」
  用的是同一個邏輯（跟周圍比，不是跟理想樂譜比），兩個指標的計算方式一致、好解釋。
- 如果之後真的要接參考版本的殘差（`sound_metrics.timing()` 那種），可以在這份模組
  外面另外接，不影響這裡的核心分組比較邏輯。

用法
----
    from pipeline import analyze
    result = analyze(video_path, midi_path, calibration)
    link = link_fingering_to_sound(result["transitions"], result["detail"])
    print(link["advice_zh"])
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

from performance_alignment import build_self_alignment
from sound_metrics import _format_mmss

ANOMALY_WINDOW = 2  # 前後各看幾個音算中位數，跟 sound_metrics 的 melody-prominence
# 分組邏輯是不同的概念，這裡是「鄰近音」不是「同時發聲的和弦音」
MIN_GROUP_SIZE_FOR_TEST = 10  # 起始值，待校準：分組比較兩邊都要至少這麼多筆才做統計檢定
SOUND_ISSUE_PERCENTILE = 75  # 起始值，待校準：聲音異常值超過全曲這個百分位才算「也比較不穩」
THUMB_FINGER = 1


def _local_anomaly(values: np.ndarray, i: int, window: int = ANOMALY_WINDOW) -> float | None:
    """`values[i]` 跟 `values[i-window : i+window+1]`（不含自己）中位數的絕對差。
    自己或全部鄰居都是 NaN 時回傳 `None`。
    """
    n = len(values)
    if pd.isna(values[i]):
        return None
    lo, hi = max(0, i - window), min(n, i + window + 1)
    neighbor_idx = [j for j in range(lo, hi) if j != i]
    if not neighbor_idx:
        return None
    neighbor_vals = values[neighbor_idx]
    neighbor_vals = neighbor_vals[~pd.isna(neighbor_vals)]
    if not len(neighbor_vals):
        return None
    return float(abs(values[i] - np.median(neighbor_vals)))


def per_note_sound_anomaly(detail_df: pd.DataFrame) -> pd.DataFrame:
    """對每個音算 `timing_residual_abs_ms`（跟鄰近音 IOI 中位數的差）跟
    `velocity_anomaly`（跟鄰近音 velocity 中位數的差），逐手分開算（不同手的
    「前後」沒有意義）。直接吃 `detail_df`（`pipeline.analyze()` 的 `detail`），
    內部用 `build_self_alignment()` 整理成統一的逐音表格，不需要參考樂譜。
    """
    alignment = build_self_alignment(detail_df)
    pairs = alignment["pairs"]
    rows = []
    for hand, group in pairs.groupby("hand"):
        g = group.sort_values("perf_onset").reset_index(drop=True)
        onsets = g["perf_onset"].to_numpy()
        velocities = g["velocity"].to_numpy(dtype=float)
        iois = np.full(len(g), np.nan)
        iois[1:] = np.diff(onsets)
        for i in range(len(g)):
            timing_anomaly = _local_anomaly(iois, i)
            rows.append({
                # `midi_note`（不是 `pitch`）才能跟 `transitions`/`_prev_fingers` 的欄位名
                # 對上，用 (hand, onset, midi_note) 三個欄位一起當合併鍵——單用
                # (hand, onset) 在和弦（同一手同時按下多個不同音高）時不是唯一鍵，
                # 會讓後面的 merge 變成多對多笛卡兒積，列數不當暴增（這是真實資料
                # 測試才抓到的 bug，見 Phase A4 報告）。
                "hand": hand, "onset": float(onsets[i]), "midi_note": int(g.loc[i, "pitch"]),
                "timing_residual_abs_ms": timing_anomaly * 1000.0 if timing_anomaly is not None else None,
                "velocity_anomaly": _local_anomaly(velocities, i),
            })
    return pd.DataFrame(rows)


def _prev_fingers(detail_df: pd.DataFrame) -> pd.DataFrame:
    """`pipeline.analyze()` 的 `transitions` 只存「後音」的指法，沒有存「前音」的
    指法（`cost_real`/`cost_diff` 內部用到兩個指法，但輸出只留後音那個）。這裡從
    `detail_df` 自己重建，不改 `pipeline.py` 的 `transitions` 輸出格式。`midi_note`
    欄位是為了跟 `(hand, onset, midi_note)` 合併鍵對上（見 `per_note_sound_anomaly()`
    的說明：和弦時單用 (hand, onset) 不是唯一鍵）。
    """
    rows = []
    for hand, group in detail_df.groupby("hand"):
        g = group.sort_values("onset").reset_index(drop=True)
        for i in range(1, len(g)):
            rows.append({
                "hand": hand, "onset": float(g.loc[i, "onset"]), "midi_note": int(g.loc[i, "midi_note"]),
                "prev_real_finger": int(g.loc[i - 1, "real_finger"]),
                "prev_model_finger": int(g.loc[i - 1, "model_finger"]),
            })
    return pd.DataFrame(rows)


def _cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta = P(a > b) − P(a < b)，用排序法（跟 Mann–Whitney U 的關係：
    delta = 2*U/(n1*n2) - 1）算，不是 O(n*m) 暴力兩兩比較。"""
    n1, n2 = len(a), len(b)
    ranks = stats.rankdata(np.concatenate([a, b]))
    rank_sum_a = ranks[:n1].sum()
    u1 = rank_sum_a - n1 * (n1 + 1) / 2
    return float(2 * u1 / (n1 * n2) - 1)


def _compare_one_metric(a: pd.Series, b: pd.Series) -> dict:
    a, b = a.dropna().to_numpy(dtype=float), b.dropna().to_numpy(dtype=float)
    result = {
        "n_a": len(a), "n_b": len(b),
        "median_a": float(np.median(a)) if len(a) else None,
        "median_b": float(np.median(b)) if len(b) else None,
        "p_value": None, "cliffs_delta": None,
    }
    if len(a) < MIN_GROUP_SIZE_FOR_TEST or len(b) < MIN_GROUP_SIZE_FOR_TEST:
        return result
    _, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")
    result["p_value"] = float(p_value)
    result["cliffs_delta"] = _cliffs_delta(a, b)
    return result


def _compare_groups(group_a: pd.DataFrame, group_b: pd.DataFrame) -> dict:
    return {
        "timing_residual": _compare_one_metric(group_a["timing_residual_abs_ms"], group_b["timing_residual_abs_ms"]),
        "velocity_anomaly": _compare_one_metric(group_a["velocity_anomaly"], group_b["velocity_anomaly"]),
    }


def flag_problem_transitions(merged: pd.DataFrame) -> pd.DataFrame:
    """從 `merged` 挑出「指法跟建議不同、聲音也比較不穩定」的轉移，依嚴重度（時間偏差/
    力度突變取百分位排名較高的那個）由高到低排序。給 app.py 的清單跟 `_generate_advice()`
    的文字建議共用同一份邏輯，不要各自算一次。
    """
    mismatches = merged[~merged["match"]]
    if len(mismatches) == 0 or merged[["timing_residual_abs_ms", "velocity_anomaly"]].notna().sum().sum() == 0:
        return merged.iloc[0:0].copy()

    thresholds = merged[["timing_residual_abs_ms", "velocity_anomaly"]].quantile(SOUND_ISSUE_PERCENTILE / 100)
    flagged = mismatches.dropna(subset=["timing_residual_abs_ms", "velocity_anomaly"], how="all").copy()
    flagged["timing_flag"] = flagged["timing_residual_abs_ms"] >= thresholds["timing_residual_abs_ms"]
    flagged["velocity_flag"] = flagged["velocity_anomaly"] >= thresholds["velocity_anomaly"]
    flagged = flagged[flagged["timing_flag"] | flagged["velocity_flag"]].copy()
    if len(flagged):
        flagged["severity"] = flagged[["timing_residual_abs_ms", "velocity_anomaly"]].rank(pct=True).max(axis=1)
        flagged = flagged.sort_values("severity", ascending=False)
    return flagged


def _generate_advice(merged: pd.DataFrame, flagged: pd.DataFrame) -> list[str]:
    n_mismatch = int((~merged["match"]).sum())
    if n_mismatch == 0:
        return ["這次指法跟建議完全一致，沒有需要特別練習的轉移。"]

    notes = [f"你有 {n_mismatch} 處指法跟建議不同，其中 {len(flagged)} 處聲音也比較不穩定（時間不準或力度突變）。"]
    for _, row in flagged.head(5).iterrows():
        bits = []
        if row["timing_flag"]:
            bits.append(f"時間偏差 {row['timing_residual_abs_ms']:.0f}ms")
        if row["velocity_flag"]:
            bits.append(f"力度突變 {row['velocity_anomaly']:.0f}")
        notes.append(
            f"{_format_mmss(row['onset'])} 換指時（{'、'.join(bits)}），"
            f"建議改練 AI 建議的 {int(row['model_finger'])} 指（這次彈的是 {int(row['real_finger'])} 指）。"
        )
    return notes


def link_fingering_to_sound(transitions: pd.DataFrame, detail_df: pd.DataFrame) -> dict:
    """主函式：回傳
      merged: DataFrame，每一列是一個轉移 + 對應的聲音異常值 + 前音指法
      group_comparisons: {"match_vs_mismatch", "cost_real_top_vs_bottom_quartile",
                           "thumb_vs_other"}，各自是 Mann–Whitney U + Cliff's delta
      flagged: `merged` 的子集——指法跟建議不同、聲音也比較不穩定的轉移，依嚴重度
               由高到低排序（跟 `app.py` 既有的 `top_divergent` 表格欄位相容，可以
               直接沿用同一套「點表格列跳轉影片」互動）
      advice_zh: 給使用者看的中文建議，跟 `flagged` 前幾列一一對應
    """
    if len(transitions) == 0:
        empty = pd.DataFrame()
        return {
            "merged": empty, "group_comparisons": {}, "flagged": empty,
            "advice_zh": ["這次沒有足夠的轉移可以分析。"],
        }

    anomaly = per_note_sound_anomaly(detail_df)
    # 用 (hand, onset, midi_note) 三個欄位一起當合併鍵，不是單用 (hand, onset)——
    # 同一手同時按下的和弦（多個不同音高、相同 onset）會讓 (hand, onset) 不是唯一鍵，
    # 單用它合併會變成多對多笛卡兒積，列數不當暴增（真實資料測試才抓到，見
    # Phase A4 報告：4 筆 PianoVAM 錄音疊起來後列數比四筆 transitions 總和多了 2 倍以上）。
    merge_key = ["hand", "onset", "midi_note"]
    merged = transitions.merge(anomaly, on=merge_key, how="left")
    merged = merged.merge(_prev_fingers(detail_df), on=merge_key, how="left")
    merged["involves_thumb"] = (
        (merged["real_finger"] == THUMB_FINGER) | (merged["prev_real_finger"] == THUMB_FINGER)
    )

    comparisons = {"match_vs_mismatch": _compare_groups(merged[merged["match"]], merged[~merged["match"]])}
    if merged["cost_real"].notna().sum() >= 4:
        q1, q3 = merged["cost_real"].quantile([0.25, 0.75])
        comparisons["cost_real_top_vs_bottom_quartile"] = _compare_groups(
            merged[merged["cost_real"] >= q3], merged[merged["cost_real"] <= q1],
        )
    comparisons["thumb_vs_other"] = _compare_groups(merged[merged["involves_thumb"]], merged[~merged["involves_thumb"]])

    flagged = flag_problem_transitions(merged)
    return {
        "merged": merged, "group_comparisons": comparisons,
        "flagged": flagged, "advice_zh": _generate_advice(merged, flagged),
    }


def aggregate_across_recordings(per_recording: list[tuple[pd.DataFrame, pd.DataFrame]], recording_ids: list[str]) -> dict:
    """研究版本：把多筆錄音的 `transitions`/`detail` 各自算好 `merged` 表之後直接
    疊起來（pool），再做一次分組比較——單筆錄音的轉移數通常不夠（< 100），疊起來
    才有足夠樣本做 Mann–Whitney U。每筆錄音先各自跑 `link_fingering_to_sound()`，
    再取 `merged` 疊起來，不是重新發明一套邏輯。
    """
    frames = []
    for (transitions, detail_df), rec_id in zip(per_recording, recording_ids):
        link = link_fingering_to_sound(transitions, detail_df)
        if len(link["merged"]):
            m = link["merged"].copy()
            m["recording"] = rec_id
            frames.append(m)
    if not frames:
        return {"merged": pd.DataFrame(), "group_comparisons": {}, "n_recordings": 0}

    pooled = pd.concat(frames, ignore_index=True)
    comparisons = {"match_vs_mismatch": _compare_groups(pooled[pooled["match"]], pooled[~pooled["match"]])}
    if pooled["cost_real"].notna().sum() >= 4:
        q1, q3 = pooled["cost_real"].quantile([0.25, 0.75])
        comparisons["cost_real_top_vs_bottom_quartile"] = _compare_groups(
            pooled[pooled["cost_real"] >= q3], pooled[pooled["cost_real"] <= q1],
        )
    comparisons["thumb_vs_other"] = _compare_groups(pooled[pooled["involves_thumb"]], pooled[~pooled["involves_thumb"]])

    return {"merged": pooled, "group_comparisons": comparisons, "n_recordings": len(frames)}


# ==========================================================================
# 研究版本：在本機所有可用的 PianoVAM 錄音（影片+MIDI 都有的那幾筆）上跑一次，
# 輸出 `fingering_sound_link_results.csv` + 印整體效果量。
# ==========================================================================

PIANOVAM_SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "pianovam_sample")


def _find_video_midi_pairs(sample_dir: str = PIANOVAM_SAMPLE_DIR) -> list[str]:
    import glob

    records = []
    for midi_path in sorted(glob.glob(os.path.join(sample_dir, "MIDI", "*.mid"))):
        stem = os.path.splitext(os.path.basename(midi_path))[0]
        video_path = os.path.join(sample_dir, "Video", f"{stem}.mp4")
        if os.path.exists(video_path):
            records.append(stem)
    return records


def _print_comparison_table(comparisons: dict) -> None:
    for group_name, metrics in comparisons.items():
        print(f"  [{group_name}]")
        for metric_name, stat in metrics.items():
            delta = stat["cliffs_delta"]
            p = stat["p_value"]
            if delta is None:
                print(f"    {metric_name}: n_a={stat['n_a']}, n_b={stat['n_b']}（樣本太少，不計算檢定）")
            else:
                print(
                    f"    {metric_name}: n_a={stat['n_a']}, n_b={stat['n_b']}, "
                    f"median_a={stat['median_a']:.1f}, median_b={stat['median_b']:.1f}, "
                    f"Cliff's delta={delta:+.3f}, p={p:.4f}"
                )


def main() -> None:
    from pianovam_finger_prototype import load_metadata_entry
    from pipeline import analyze

    records = _find_video_midi_pairs()
    print(f"找到 {len(records)} 筆影片+MIDI 都有的 PianoVAM 錄音：{records}\n")

    per_recording = []
    recording_ids = []
    for record in records:
        print(f"=== {record} ===")
        try:
            meta = load_metadata_entry(PIANOVAM_SAMPLE_DIR, record)
        except KeyError as exc:
            print(f"  跳過：{exc}")
            continue
        calibration = {k: v for k, v in meta.items() if k.startswith("Point_")}
        video_path = os.path.join(PIANOVAM_SAMPLE_DIR, "Video", f"{record}.mp4")
        midi_path = os.path.join(PIANOVAM_SAMPLE_DIR, "MIDI", f"{record}.mid")
        result = analyze(video_path, midi_path, calibration)
        if len(result["transitions"]) == 0:
            print("  跳過：沒有足夠的高信心音符可以比對。")
            continue
        per_recording.append((result["transitions"], result["detail"]))
        recording_ids.append(record)
        link = link_fingering_to_sound(result["transitions"], result["detail"])
        print(f"  單筆錄音：{len(result['transitions'])} 個轉移，{(~result['transitions']['match']).sum()} 處指法跟建議不同")
        for note in link["advice_zh"][:3]:
            print(f"    - {note}")
        print()

    if not per_recording:
        print("沒有足夠的錄音可以做整體分析。")
        return

    print("=== 整體分析（疊起所有錄音的轉移） ===")
    aggregate = aggregate_across_recordings(per_recording, recording_ids)
    print(f"共 {aggregate['n_recordings']} 筆錄音、{len(aggregate['merged'])} 個轉移\n")
    _print_comparison_table(aggregate["group_comparisons"])

    out_csv = "fingering_sound_link_results.csv"
    aggregate["merged"].to_csv(out_csv, index=False)
    print(f"\n逐筆結果已存到 {out_csv}")


if __name__ == "__main__":
    main()

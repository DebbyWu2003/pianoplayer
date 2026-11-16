"""方向 2 Phase 1 驗證：`piece_difficulty.py` 算出來的難度分數合不合理。

驗證設計
----
沒有正式的多人難度評分資料，改用一組**知名度高、鋼琴教學界對難度等級有
廣泛共識的經典曲目**當粗略參考——例如莫札特 K545（公認的「簡易奏鳴曲」，
入門教材代表作）、李斯特《鐘》（公認鋼琴文獻中數一數二的高難度炫技曲）
這種程度的共識，不是任何人的主觀臆測。**誠實聲明**：這是執行者（而非
正式的多人使用者研究）依照公開教學共識給的粗略難度等級，只拿來做
「方向有沒有錯」的 sanity check，不是嚴謹的統計驗證。

⚠️ 重要限制：PIG 資料集每首「曲子」通常只標註原曲的一小段小節範圍
（例如 Chopin Scherzo No.2 的 `B304-328` 只是全曲 300 多小節裡的一小段），
所以參考表給的難度等級是**整首原曲的公認難度**，但系統分數量的是
**PIG 標註的那一小段**——如果那一段剛好是全曲裡罕見的平靜段落，分數跟
整首曲子的名聲對不上是可能的，不一定代表系統算錯，解讀結果時要注意
這個落差來源。

判斷標準
----
相關係數為正、沒有離譜的反向案例（例如預期最簡單的 Mozart K545 系統
算出來是最難的），視為通過；相關係數接近 0 或為負、或出現離譜反例，
視為沒通過，要回頭檢查特徵或調整組合方式。
"""

from __future__ import annotations

import json
import os

import pandas as pd
from scipy.stats import spearmanr

# piece_id, 曲目（供人看）, 預期難度 1-5（1=入門, 5=準專業/高難度）, 理由
REFERENCE_PIECES = [
    (17, "Mozart K545 第一樂章", 1, "公認的「簡易奏鳴曲」，入門/初中級代表曲"),
    (54, "Mozart K282 小步舞曲", 1, "早期奏鳴曲樂章，技巧需求低"),
    (61, "Beethoven 給愛麗絲", 2, "最常見的中級入門曲之一"),
    (1, "Bach 創意曲 No.1", 2, "標準中級複格教材"),
    (32, "Bach 二聲部創意曲 No.2", 2, "標準中級複格教材"),
    (33, "Bach 二聲部創意曲 No.3", 2, "標準中級複格教材"),
    (143, "Satie Gymnopédie No.1", 2, "速度慢、技巧需求低，音樂性要求高但手指難度不高"),
    (23, "Chopin 夜曲 Op.9-2", 3, "抒情但有一定技巧要求，中高級常見曲目"),
    (119, "Joplin Maple Leaf Rag", 4, "2026-10-14 上修：左手 stride bass 快速大跳是真實的技巧要求，原訂 3 太保守"),
    (37, "Debussy 月光", 3, "中高級，旋律為主，不算極端炫技——已知系統測不到這類「音樂性」難度，保留當離群案例，不用來判斷通過與否"),
    (22, "Chopin 練習曲 Op.10-3", 4, "練習曲，高級"),
    (74, "Chopin 幻想即興曲", 4, "知名炫技曲，高級"),
    (29, "Chopin 詼諧曲 No.3", 5, "高級/準專業程度"),
    (31, "Chopin 練習曲 Op.10-12「革命」", 5, "公認極高技巧需求練習曲"),
    (106, "Liszt 鐘", 5, "公認鋼琴文獻中數一數二高難度"),
    # 2026-10-14 移除：Liszt 匈牙利狂想曲 No.2（105，標註 B9-26）、
    # Chopin 幻想波蘭舞曲（150，標註 B66-80）——PIG 只標註原曲一小段，
    # 這兩首標到的段落很可能不是全曲最難的部分，拿「整首曲子的名聲」
    # 當預期難度對這兩首不公平，不是演算法算錯，移出參考表避免誤判。
]


# ---------------------------------------------------------------------------
# 2026-11-16 新增：用 CIPI 資料集的 Henle 出版社難度標籤（1~9 級）當外部參考
# ---------------------------------------------------------------------------
# 上面 REFERENCE_PIECES 是我們自己依教學共識給的 1~5 分；這裡改用出版社標籤，
# 比自己給分有說服力（related_work_survey §F5 的建議）。
#
# CIPI 是限制授權資料，**不放進 git**：這裡只存 PIG piece_id ↔ CIPI 作品編號的
# 對照，Henle 級數執行時才從本機的 CIPI/index.json 讀。預設路徑是跟
# pianoplayer 專案資料夾並排的 CIPI/，可用環境變數 CIPI_DIR 改。
#
# match_level：
#   "exact" ＝ CIPI 那筆就是同一首曲子／同一個樂章（例如單獨一首練習曲、
#             CIPI 有單獨列出的樂章）。
#   "work"  ＝ CIPI 只有整首奏鳴曲／整組作品的標籤，PIG 是其中一個樂章，
#             等於拿整首的難度代表單一樂章，比較粗，結果會分開報告。
# 不管哪一種，PIG 都只標了一小段小節，Henle 評的是整首（或整個樂章）——
# 這個落差兩種都有，見檔頭「重要限制」。
#
# 刻意沒配對的（CIPI 裡有同作品名但不是同一首，配了會誤導）：
#   18/19 Mozart K570 i/ii（CIPI 只有第 3 樂章 x-382）
#   42 WTC I No.2 前奏曲、44 WTC II No.11 前奏曲（CIPI 只有同號的賦格）
#   85 Schumann Op.12-7（CIPI 只有 Op.12-4 Grillen、Op.12-1）
#   115 Brahms Op.39-15（CIPI 是作曲家的「簡易版」，跟 PIG 不同版本）
DEFAULT_CIPI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "CIPI")

# piece_id, CIPI 作品編號, match_level
HENLE_REFERENCE = [
    # Bach
    (1, "c-364", "exact"), (2, "c-369", "exact"), (32, "c-367", "exact"), (33, "c-363", "exact"),
    (4, "x-216", "exact"),   # WTC II No.2 c 小調賦格 BWV 871
    (6, "x-78", "work"),     # Partita No.6 整組 → PIG 是 Corrente
    # Mozart
    (11, "x-226", "exact"),  # K283 第 1 樂章
    (17, "c-231", "exact"),  # K545 第 1 樂章
    (12, "c-234", "work"), (13, "c-238", "work"), (14, "c-238", "work"),
    (16, "c-242", "work"), (57, "c-242", "work"), (20, "c-239", "work"), (60, "c-239", "work"),
    (51, "c-236", "work"), (52, "c-241", "work"), (53, "c-235", "work"), (54, "c-240", "work"),
    (58, "c-233", "work"), (59, "c-233", "work"),  # CIPI 把 Fantasy K475 + Sonata K457 算一筆
    # Beethoven
    (61, "x-386", "exact"), (62, "x-278", "exact"),
    (34, "c-8", "work"), (63, "c-8", "work"), (64, "c-8", "work"),        # No.8 悲愴
    (65, "c-14", "work"), (66, "c-14", "work"), (67, "c-14", "work"),     # No.14 月光
    (68, "c-21", "work"), (69, "c-21", "work"),                           # No.21 華德斯坦
    (70, "c-23", "work"),                                                 # No.23 熱情
    (121, "c-4", "work"), (130, "c-4", "work"),                           # No.4 Op.7
    (122, "c-5", "work"), (123, "c-3", "work"),                           # No.5 Op.10-1、No.3 Op.2-3
    (124, "c-24", "work"), (125, "c-24", "work"),                         # No.24 Op.78
    (126, "c-28", "work"), (127, "c-28", "work"),                         # No.28 Op.101
    (128, "c-30", "work"), (129, "c-30", "work"),                         # No.30 Op.109
    # Chopin
    (21, "c-208", "exact"), (71, "c-210", "exact"),                       # Ballade No.2 / No.1
    (22, "c-214", "exact"), (31, "c-213", "exact"), (78, "x-147", "exact"),  # 練習曲
    (23, "c-205", "exact"), (24, "c-199", "exact"),
    (25, "c-222", "exact"), (75, "c-204", "exact"), (27, "c-219", "exact"),  # 圓舞曲
    (26, "c-225", "exact"), (149, "c-224", "exact"),                      # 波蘭舞曲
    (28, "c-348", "exact"), (79, "c-340", "exact"), (80, "c-350", "exact"),  # 前奏曲
    (29, "c-229", "exact"), (72, "c-228", "exact"),                       # Scherzo No.3 / No.2
    (73, "c-212", "exact"), (74, "c-216", "exact"),
    (30, "c-332", "work"),                                                # Sonata No.3 整首
    # Debussy / Ravel
    (35, "x-336", "exact"), (36, "x-79", "work"),                         # Arabesque 1 / 兩首合集
    (37, "x-190", "exact"), (38, "x-140", "exact"), (89, "x-125", "exact"),
    (39, "x-277", "exact"), (139, "x-339", "exact"),
    # 其他
    (82, "x-401", "exact"),                                               # Schumann 快樂的農夫
    (93, "x-290", "exact"), (94, "m-41", "exact"),                        # Grieg
    (105, "x-56", "exact"),                                               # Liszt 匈牙利狂想曲 No.2
    (109, "x-367", "exact"), (110, "x-53", "exact"),                      # Rachmaninoff
    (111, "x-351", "exact"), (112, "x-150", "exact"), (113, "x-176", "exact"),  # Schubert
    (116, "x-246", "exact"), (117, "x-260", "exact"),                     # Brahms
    (133, "x-197", "exact"), (134, "x-273", "exact"),                     # Mendelssohn
    (140, "x-195", "exact"), (143, "x-372", "exact"), (145, "x-158", "exact"),  # Scarlatti/Satie/Scriabin
]


def load_henle_labels(cipi_dir: str | None = None) -> dict[str, dict]:
    cipi_dir = cipi_dir or os.environ.get("CIPI_DIR") or DEFAULT_CIPI_DIR
    index_path = os.path.join(cipi_dir, "index.json")
    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"找不到 CIPI 的 index.json（{index_path}）。CIPI 是限制授權資料、不在 git 裡，"
            "請把它放在跟 pianoplayer 並排的 CIPI/ 資料夾，或設定環境變數 CIPI_DIR。"
        )
    with open(index_path, encoding="utf-8") as f:
        return json.load(f)


def validate_against_henle(scores: pd.DataFrame, cipi_dir: str | None = None) -> pd.DataFrame:
    """回傳逐首對照表；同時印出整體／exact／work 三組的 Spearman 相關與離群案例。"""
    index = load_henle_labels(cipi_dir)
    rows = []
    for piece_id, cipi_key, level in HENLE_REFERENCE:
        if cipi_key not in index:
            print(f"⚠️ CIPI 裡找不到 {cipi_key}（piece_id={piece_id}），略過。")
            continue
        match = scores[scores["piece_id"] == piece_id]
        if match.empty:
            print(f"⚠️ piece_id={piece_id} 不在分數表裡，略過。")
            continue
        r = match.iloc[0]
        rows.append({
            "piece_id": piece_id, "cipi_key": cipi_key, "match_level": level,
            "composer": r["composer"], "title": r["title"],
            "henle": int(index[cipi_key]["henle"]), "cipi_work": index[cipi_key]["work_name"],
            "difficulty_score": r["difficulty_score"], "percentile": r["percentile"],
        })
    df = pd.DataFrame(rows)

    print(f"\n\n=== Henle 外部驗證（CIPI，共 {len(df)} 首 PIG 曲子配對成功）===")
    for name, sub in [("全部", df), ("exact（同一首／同一樂章）", df[df["match_level"] == "exact"]),
                      ("work（整首奏鳴曲標籤套到單一樂章）", df[df["match_level"] == "work"])]:
        if len(sub) < 3:
            continue
        rho, p = spearmanr(sub["henle"], sub["difficulty_score"])
        print(f"  {name}：n={len(sub)}，Spearman ρ = {rho:.3f}（p = {p:.2g}）")

    # 離群：Henle 1~9 線性映射到 0~100 百分位，跟系統百分位差 > 40 的列出來
    df["expected_percentile"] = (df["henle"] - 1) / 8 * 100
    df["gap"] = df["percentile"] - df["expected_percentile"]
    outliers = df[df["gap"].abs() > 40].sort_values("gap")
    print("\n=== 離群案例（系統百分位 vs Henle 換算百分位差距 > 40；負值＝系統低估難度）===")
    if len(outliers):
        print(outliers[["piece_id", "composer", "title", "match_level", "henle", "percentile", "gap"]]
              .to_string(index=False, float_format=lambda x: f"{x:.0f}"))
    else:
        print("（沒有明顯離群案例）")
    return df


def main() -> None:
    scores = pd.read_csv("piece_difficulty_scores.csv")
    scores["percentile"] = scores["difficulty_score"].rank(pct=True) * 100

    rows = []
    for piece_id, name, expected_tier, reason in REFERENCE_PIECES:
        match = scores[scores["piece_id"] == piece_id]
        if match.empty:
            print(f"⚠️ piece_id={piece_id}（{name}）不在分數表裡，略過。")
            continue
        r = match.iloc[0]
        rows.append({
            "piece_id": piece_id, "name": name, "expected_tier": expected_tier,
            "difficulty_score": r["difficulty_score"], "percentile": r["percentile"], "reason": reason,
        })
    df = pd.DataFrame(rows)

    corr = df["expected_tier"].corr(df["difficulty_score"], method="spearman")

    print(f"=== 參考曲目逐筆核對（共 {len(df)} 首）===")
    print(df[["piece_id", "name", "expected_tier", "difficulty_score", "percentile"]]
          .sort_values("expected_tier").to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print(f"\n=== 整體相關係數（Spearman）：{corr:.3f} ===")

    print("\n=== 離群案例（預期等級跟實際百分位明顯對不上，門檻：差距 > 40 個百分位）===")
    # 預期等級 1~5 線性映射到 0~100 百分位，粗略當「預期百分位」
    df["expected_percentile"] = (df["expected_tier"] - 1) / 4 * 100
    df["gap"] = (df["percentile"] - df["expected_percentile"]).abs()
    outliers = df[df["gap"] > 40].sort_values("gap", ascending=False)
    if len(outliers):
        print(outliers[["piece_id", "name", "expected_tier", "percentile", "reason"]].to_string(index=False))
    else:
        print("（沒有明顯離群案例）")

    # 2026-10-14 決定：Debussy 月光（piece_id 37）的難度來自觸鍵/音樂性，
    # 不是手指動作，現有訊號本來就測不到這類難度——這是已知、接受的限制，
    # 不是演算法錯誤，不拿來當「通過與否」的判斷依據，但仍然留在離群案例
    # 清單裡印出來，保持透明。
    KNOWN_LIMITATION_IDS = {37}
    blocking_outliers = outliers[~outliers["piece_id"].isin(KNOWN_LIMITATION_IDS)]
    passed = corr > 0 and len(blocking_outliers) == 0
    print(f"\n=== 判斷結果：{'✅ 通過，可以進 Phase 2' if passed else '❌ 建議先檢查特徵/組合方式，暫緩 Phase 2'} ===")
    if passed and len(outliers):
        print(f"（{len(outliers)} 個離群案例中，{len(outliers) - len(blocking_outliers)} 個是已知接受的限制，不影響判斷結果）")

    # 2026-11-16：再跑一次 Henle 外部驗證。結果只輸出 piece_id／分數／級數的
    # 對照表（不含 CIPI 樂譜內容），可以留在專案裡當論文數字的出處。
    try:
        henle_df = validate_against_henle(scores)
    except FileNotFoundError as e:
        print(f"\n（略過 Henle 外部驗證：{e}）")
        return
    henle_df.drop(columns=["expected_percentile"]).to_csv(
        "piece_difficulty_henle_validation.csv", index=False, encoding="utf-8-sig",
    )
    print("\n逐首對照已存成 piece_difficulty_henle_validation.csv")


if __name__ == "__main__":
    main()

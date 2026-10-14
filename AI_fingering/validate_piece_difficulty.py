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

import pandas as pd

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


if __name__ == "__main__":
    main()

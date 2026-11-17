"""Phase B2（聲音/情緒評分計劃 §5）：情緒跟表情線索的對照表。

背景
----
依 Juslin 的 lens model，整理決策 D6 的 5 類情緒各自對應的表情線索方向
（+1＝增加、-1＝減少、0＝不是這個情緒的區辨線索）跟權重，供 Phase B3 算
「一致性分數」（使用者選的目標情緒 vs 演奏線索方向）時查表用。

來源（2026-11-17 更新：改以 Eerola et al. 2013 為線索方向依據）
----
**現行依據**：Eerola, T., Friberg, A., & Bresin, R. (2013). Emotional expression in
music: Contribution, linearity, and additivity of primary musical cues.
*Frontiers in Psychology*, 4, 487. DOI 10.3389/fpsyg.2013.00487（CC BY 開放取用）。
該研究以 Juslin & Laukka (2003) 為理論基礎，系統性操控速度、力度、奏法等線索。
對照其 Table 1 後，本表「速度／音量／奏法」三欄與論文一致，**數值不需修改**；
唯一不一致是「不安」的音量（論文的「恐怖」把憤怒與恐懼合併、結果是變大聲），
維持現值並列為已知限制。另外 4 欄（音量變化、奏法變化、時間變化、起音）論文
沒有涵蓋，沿用原預設值，以公開資料實測驗證。完整對照見
`docs/nstc_references_verified_2026-11-17.md` 第 6 節。

以下是 2026-10-30 嘗試核對 Juslin & Laukka (2003) 原文的歷史紀錄（當時沒有成功）：

計劃書原本就寫好這張對照表（§5 B2），依據 Juslin 2000（JEP:HPP）、
Juslin & Laukka 2003（*Psychological Bulletin*, 129(5), 770–814,
DOI 10.1037/0033-2909.129.5.770）二手資料整理，計劃書作者已經核對過
「快樂」「悲傷」兩列，**這兩列這次原封不動照抄**。

計劃書標記 🔎（不是 🛑）要求這次開工時再核對一次 Juslin & Laukka (2003) 原文
Table，修正「憤怒」「恐懼」「溫柔」三列，並寫上頁碼。**這次嘗試了，但沒有
成功**，過程記錄如下：

1. `WebFetch` 兩個原文 PDF 來源（`brainmusic.org/.../Juslin_emotion2003.pdf`、
   `speech.kth.se/publications/pdfs/bresin_r.pdf`）：兩次 fetch 工具本身都
   回報「PDF 文字層壓縮/編碼方式無法可靠抽出表格內容」，沒辦法讀到 Table 7/8
   的逐欄文字，當然也就沒有頁碼可以寫。
2. `WebSearch` 多個二手來源（Bresin & Friberg 2000, *Computer Music Journal*
   的 Table 1；PMC 上引用 Juslin & Laukka 2003 的後續綜述論文）：有找到片段
   引用，但**不同二手來源對「恐懼」的奏法線索方向互相矛盾**——其中一個摘要
   說恐懼用 legato（圓滑），跟計劃書原本的預設值（奏法 `-1`，偏斷奏）相反。
   這個矛盾本身也符合文獻常提到的「恐懼是最難跨研究一致溝通的情緒類別」
   （Juslin & Laukka 2003 自己的結論之一）。
3. 沒有任何管道能可靠讀到原文逐欄文字，所以**這次維持計劃書原本的預設值
   不變**，不基於互相矛盾、沒驗證成功的二手資料去改「憤怒」「恐懼」「溫柔」
   三列，避免引入比原預設更不可靠的數字。

**寫進論文時**：線索方向引用 Eerola et al. (2013)；Juslin & Laukka (2003) 只引用其
理論結論（摘要層級）。原文對照表因台科大未訂閱 APA 資料庫，2026-11-17 決定不再追。
舊紀錄見 `docs/audio_expression_phaseB2_report_2026-10-30.md`。

決策 D6（情緒類別，5 類 + 不指定）
----
快樂、悲傷、溫柔、激昂（憤怒）、不安（恐懼），對應 `expressive_pipeline`／
`app.py`（Phase B5）未來下拉選單用的短標籤。「不指定」模式不查這張表，改用
Phase B3-2 的 arousal 曲線跟隨度，`get_profile()` 對不存在的情緒名稱回傳 `None`，
呼叫端要自己處理退路，不是這支模組的責任。

權重
----
起始值全部是 **1.0**（假設值，待 Phase B4 用使用者自錄的不同意圖演奏校準）。
"強"/"很不規則" 這類表格裡的強度形容詞，這次只當描述性註解，不代表起始權重
不一樣——計劃書明確寫「起始值全部是 1」，統一處理，校準之後才會因情緒/線索而異。

用法
----
    from emotion_cue_profiles import EMOTION_PROFILES, get_profile

    profile = get_profile("快樂")
    profile["tempo_ratio"].direction  # +1
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_WEIGHT = 1.0  # 假設值，待 Phase B4 校準（見檔頭「權重」說明）


@dataclass(frozen=True)
class CueDirection:
    """一個線索對某個情緒的方向（+1/-1/0）跟權重。"""

    direction: int
    weight: float = DEFAULT_WEIGHT


# 跟 `expression_cues.extract_cues()` 回傳的欄位名對齊，Phase B3 算一致性分數
# 時可以直接用同一組 key 查表，不用另外做欄位名映射。`pedal_ratio` 跟
# `perf_arousal` 不在這張表裡——踏板沒有明確的 Juslin 線索方向，`perf_arousal`
# 是 B3-2「不指定」模式單獨使用的整體線索，不屬於這張逐情緒對照表。
CUE_NAMES = ("tempo_ratio", "level", "level_var", "legato", "legato_var", "timing_var", "attack_sharpness")

EMOTION_LABELS_ZH = ("快樂", "悲傷", "溫柔", "激昂", "不安")

# 速度｜音量｜音量變化｜奏法(legato)｜奏法變化｜時間變化｜起音
_RAW_TABLE: dict[str, tuple[int, int, int, int, int, int, int]] = {
    # 快樂、悲傷：計劃書作者已核對過二手資料，原封不動照抄。
    "快樂": (+1, +1, 0, -1, +1, -1, +1),
    "悲傷": (-1, -1, 0, +1, -1, +1, -1),
    # 以下三列：速度／音量／奏法已對照 Eerola et al. (2013) Table 1（見檔頭說明）；
    # 「不安」的音量與論文「恐怖」（憤怒＋恐懼合併）方向相反，維持現值、列為限制。
    "溫柔": (-1, -1, 0, +1, 0, +1, -1),
    "激昂": (+1, +1, 0, -1, 0, -1, +1),  # 憤怒／激昂：音量、起音的「強」只是描述性註解
    "不安": (0, -1, +1, -1, +1, +1, 0),  # 恐懼／不安：時間變化的「很不規則」只是描述性註解
}

EMOTION_PROFILES: dict[str, dict[str, CueDirection]] = {
    emotion: dict(zip(CUE_NAMES, (CueDirection(d) for d in directions)))
    for emotion, directions in _RAW_TABLE.items()
}


def get_profile(emotion: str) -> dict[str, CueDirection] | None:
    """`emotion` 不在 `EMOTION_PROFILES`（例如使用者選「不指定」，或打錯字）時
    回傳 `None`——呼叫端（Phase B3）要自己判斷要不要退回 arousal 曲線跟隨度，
    這支函式不幫忙猜。
    """
    return EMOTION_PROFILES.get(emotion)

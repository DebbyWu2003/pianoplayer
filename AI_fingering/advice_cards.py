"""把 `sound_metrics.sound_summary()` 的 `advice_zh` 句子轉成「建議卡片」。

只負責顯示：用正規表達式辨認每一句是哪一種，換成標題＋白話說明，
不改任何分數、門檻或排序（排序沿用 advice_zh 原本的嚴重度順序）。

每句會被分成三種：
  - "advice"：真正的練習建議，做成卡片（最多顯示 3 張）
  - "info"  ：描述性的數據，放進「技術細節 › 分數怎麼算的？」
  - "system"：系統訊息（缺參考、資料不足），放在聲音表現卡片的說明文字

「praise」是 advice 的變體：數據表現好的時候給鼓勵卡，建議不足 3 張時拿來補位。

用法
----
  from advice_cards import build_advice_cards
  cards = build_advice_cards(sound["advice_zh"])
  cards["advice"]   # [{"title", "body", "category", "kind", "time"}, ...] 已排序
  cards["info"]     # [原句, ...]
  cards["system"]   # [原句, ...]
"""

from __future__ import annotations

import re

# 只用在「要不要給鼓勵卡／要用哪種措辭」的顯示門檻，不影響任何分數。
MELODY_GOOD_RATIO = 0.70   # 旋律比伴奏大聲的比例 ≥ 70%：鼓勵
MELODY_OK_RATIO = 0.50     # 50%～70%：「可以再突出一點」；< 50%：「讓旋律浮出來」


def _short(t: str) -> str:
    """「0:42.37」→「0:42」，卡片標題不需要到百分之一秒。"""
    return t.split(".")[0]


def _pct(s: str) -> float:
    return float(s.rstrip("%")) / 100


def _rules():
    """(正規表達式, 處理函式)。處理函式收 match，回傳卡片 dict 或 ("info"/"system", None)。"""
    R = []

    def rule(pattern):
        def deco(fn):
            R.append((re.compile(pattern), fn))
            return fn
        return deco

    # ---------- 系統訊息 ----------
    for p in (
        r"^沒有提供練習參考",
        r"^沒有偵測到任何音符",
        r"^配對到的音符數太少",
        r"^沒有足夠的相鄰音符轉移",
        r"^⚠️ 這份參考沒有足夠的音符時值變化",
        r"^沒有偵測到足夠的和弦",
        r"^力度控制沒有標準答案",
    ):
        R.append((re.compile(p), lambda m: ("system", None)))

    # ---------- 正確性 ----------
    @rule(r"^音符正確性：精確率 (\d+)%、召回率 (\d+)%（F1 = (\d+)%）")
    def _(m):
        f1 = int(m.group(3))
        if f1 >= 90:
            return dict(kind="praise", category="正確性", title="音彈得很準",
                        body=f"跟練習譜比對，正確率有 {f1}%。")
        return dict(kind="advice", category="正確性", title="先把音彈對",
                    body=f"跟練習譜比對，正確率 {f1}%。先放慢速度，確定每個音都對再加速。")

    @rule(r"^(\d+:\d{2}(?:\.\d+)?) 附近有 (\d+) 個漏音/錯音")
    def _(m):
        t, n = m.group(1), m.group(2)
        return dict(kind="advice", category="正確性", time=t, title=f"{_short(t)} 附近再熟一點",
                    body=f"這裡有 {n} 個音漏掉或彈錯，可以把這一小段拿出來單獨慢練。")

    @rule(r"^另外有 \d+ 個漏彈的音")
    def _(m):
        return ("info", None)

    # ---------- 節奏 ----------
    @rule(r"^整體速度比")
    def _(m):
        return ("info", None)

    @rule(r"^(\d+:\d{2}(?:\.\d+)?) 附近速度(變快|變慢)（局部速度偏離整體 (\d+)%）")
    def _(m):
        t, d, p = m.group(1), m.group(2), m.group(3)
        return dict(kind="advice", category="節奏", time=t, title=f"{_short(t)} 附近不小心{d}了",
                    body=f"這裡的速度跟整首比差了 {p}%，可以開節拍器把這一段慢練幾次。")

    @rule(r"^同時值音群的時間間隔變異係數 (\d+)%（顆粒均不均勻，建議 < (\d+)%）")
    def _(m):
        cv, bad = int(m.group(1)), int(m.group(2))
        if cv < bad:
            return dict(kind="praise", category="節奏", title="顆粒很均勻",
                        body=f"一樣長的音，間隔差異只有 {cv}%，節奏很穩。")
        return dict(kind="advice", category="節奏", title="讓每個音的間隔更平均",
                    body=f"一樣長的音，彈出來的間隔差了約 {cv}%（建議在 {bad}% 以內）。可以用節拍器慢練音階或這段的快速音群。")

    @rule(r"^目標情緒是「")
    def _(m):
        return ("info", None)  # rubato 說明：附在節奏卡或細節裡

    # ---------- 力度 ----------
    @rule(r"^同時值音群的力度標準差 ([\d.]+)（力度平不平均，建議 < (\d+)）")
    def _(m):
        std, bad = float(m.group(1)), float(m.group(2))
        if std < bad:
            return ("info", None)
        return dict(kind="advice", category="力度", title="同一組音，力度再平均一點",
                    body=f"一樣的音群裡，有的音特別大聲、有的特別小聲（差異 {std:.0f}，建議在 {bad:.0f} 以內）。試著讓每根手指出一樣的力氣。")

    @rule(r"^整首力度變化很小（velocity 只差 (\d+)）")
    def _(m):
        return dict(kind="advice", category="力度", title="強弱再分明一點",
                    body=f"整首最強和最弱的音只差 {m.group(1)}（滿分 127），試著把弱音彈得更輕、強音彈得更飽滿。")

    @rule(r"^整首力度幅度（p90-p10）")
    def _(m):
        return ("info", None)

    @rule(r"^旋律音有 (\d+)% 的比例比伴奏大聲（(\d+) 組和弦）")
    def _(m):
        r, n = _pct(m.group(1) + "%"), m.group(2)
        p = round(r * 100)
        if r >= MELODY_GOOD_RATIO:
            return dict(kind="praise", category="力度", title="旋律有唱出來",
                        body=f"{n} 組和弦裡，有 {p}% 的時候旋律比伴奏大聲。")
        if r >= MELODY_OK_RATIO:
            return dict(kind="advice", category="力度", title="旋律可以再突出一點",
                        body=f"{n} 組和弦裡，只有 {p}% 的時候旋律比伴奏大聲。伴奏可以再輕一點。")
        return dict(kind="advice", category="力度", title="讓旋律浮出來",
                    body=f"{n} 組和弦裡，只有 {p}% 的時候旋律比伴奏大聲，旋律常被蓋過去。伴奏放輕，旋律那根手指多出點力。")

    # ---------- 奏法 ----------
    @rule(r"^整體奏法偏(圓滑|斷奏)（.*?）（(\d+)% 的轉移是重疊/圓滑的）")
    def _(m):
        style, p = m.group(1), m.group(2)
        if style == "斷奏":
            return dict(kind="advice", category="奏法", title="你的奏法偏斷奏",
                        body=f"只有 {p}% 的音是連起來的。如果這段要圓滑，試著在前一個音放開之前，就按下下一個音。")
        return dict(kind="advice", category="奏法", title="你的奏法偏圓滑",
                    body=f"有 {p}% 的音連在一起。如果譜上有斷奏記號，記得把那些音彈短一點。")

    @rule(r"^奏法一致性：同類型音群的圓滑/斷奏比例標準差 ([\d.]+)（.*?，建議 < ([\d.]+)）")
    def _(m):
        # 2026-12-18 新增：`app.py`（沒有綁定練習譜）的奏法替代分數——跟上面「整體奏法偏
        # 圓滑/斷奏」是同一顆 `articulation()` 回傳的 notes_zh，但問的是不同的事（這句只在
        # `gate_corr` 算不出來、改用 `consistency_std` 當分數時才會出現，見 sound_metrics.py）。
        std, bad = float(m.group(1)), float(m.group(2))
        if std < bad:
            return dict(kind="praise", category="奏法", title="奏法選擇很一致",
                        body=f"同類型音群的圓滑/斷奏標準差只有 {std:.2f}，觸鍵選擇很穩定一致。")
        return dict(kind="advice", category="奏法", title="奏法選擇再穩定一點",
                    body=f"同類型音群裡，圓滑/斷奏的選擇標準差有 {std:.2f}（建議 < {bad:.1f}），"
                         "試著同一種音型用同一種觸鍵方式彈完，不要忽圓滑忽斷奏。")

    @rule(r"^算進踏板延音後，(\d+)% 的轉移聽起來是連著的")
    def _(m):
        return ("info", None)  # 附在奏法卡片當第二行，見 build_advice_cards

    @rule(r"^(\d+:\d{2}(?:\.\d+)?)–(\d+:\d{2}(?:\.\d+)?) 踏板期間音符不協和度偏高")
    def _(m):
        t1, t2 = m.group(1), m.group(2)
        return dict(kind="advice", category="奏法", time=t1, title=f"{_short(t1)} 這裡踏板換早一點",
                    body=f"{_short(t1)}–{_short(t2)} 踩著踏板時聲音有點混。和弦換的時候，踏板也跟著換。")

    @rule(r"^踏板(平均深度|覆蓋率)")
    def _(m):
        return ("info", None)

    return R


_RULES = _rules()


def classify(note: str):
    """回傳 ("advice", card) / ("info", None) / ("system", None)。認不出來的句子當 info。"""
    for pattern, fn in _RULES:
        m = pattern.search(note.strip())
        if m:
            out = fn(m)
            if isinstance(out, tuple):
                return out
            out.setdefault("time", None)
            out["source"] = note
            return ("advice", out)
    return ("info", None)


def build_advice_cards(advice_zh: list[str], max_cards: int = 3) -> dict:
    advice, praise, info, system = [], [], [], []
    pedal_line = None
    for note in advice_zh or []:
        m = re.search(r"^算進踏板延音後，(\d+)% 的轉移聽起來是連著的", note)
        if m:
            pedal_line = f"算進踏板之後，有 {m.group(1)}% 聽起來是連著的。"
        kind, card = classify(note)
        if kind == "advice":
            (praise if card["kind"] == "praise" else advice).append(card)
        elif kind == "system":
            system.append(note)
        else:
            info.append(note)
    if pedal_line:
        for c in advice + praise:
            if c["category"] == "奏法" and c["title"].startswith("你的奏法"):
                c["body"] += pedal_line
                break
    cards = (advice + praise)[:max_cards]  # 建議不夠 3 張時，才用鼓勵卡補
    return {"advice": cards, "more": (advice + praise)[max_cards:], "info": info, "system": system}


if __name__ == "__main__":
    sample = [
        "沒有提供練習參考（reference），只能描述演奏本身，無法評估跟參考的符合度。",
        "整首力度變化很小（velocity 只差 13），可以嘗試更明顯的強弱對比。",
        "旋律音有 40% 的比例比伴奏大聲（5 組和弦）。",
        "整體奏法偏斷奏（detached）（10% 的轉移是重疊/圓滑的）。",
        "算進踏板延音後，10% 的轉移聽起來是連著的。",
        "同時值音群的力度標準差 8.3（力度平不平均，建議 < 20）。",
        "整體速度比（使用者彈奏／量化理想節奏）≈ 0.92（僅供參考，不影響分數——練習時放慢是正常的）。",
        "0:42.37 附近速度變快（局部速度偏離整體 23%）。",
        "1:05.80 附近有 3 個漏音/錯音。",
        "0:31.20–0:36.04 踏板期間音符不協和度偏高（0.71），可能和聲混濁，考慮提早換踏板。",
        "同時值音群的時間間隔變異係數 31%（顆粒均不均勻，建議 < 25%）。",
        "音符正確性：精確率 92%、召回率 88%（F1 = 90%）。",
        "踏板平均深度 45%（0% = 完全沒踩，100% = 一直踩到底；半踏板也算進去）。",
        "奏法一致性：同類型音群的圓滑/斷奏比例標準差 0.52（沒有樂譜意圖可以比對「彈得對不對」，只看「彈得穩不穩」，建議 < 0.4）。",
    ]
    for s in sample:
        k, c = classify(s)
        print(f"[{k:6}] {(c['title'] + ' ｜ ' + c['body']) if c else ''}  ← {s[:28]}…")
    print()
    out = build_advice_cards(sample[:6])
    for c in out["advice"]:
        print("卡片：", c["category"], "｜", c["title"], "｜", c["body"])
    print("system:", out["system"])

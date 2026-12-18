import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

from advice_cards import build_advice_cards
from app import _format_timestamp, _parse_timestamp, render_advice_cards

# 2026-12-18 使用者實測回報：`learning_app.py` 真的綁定練習譜時，「正確性」／
# 「節奏」的建議句會帶時間戳記（例如 "0:01.49 附近有 5 個漏音/錯音。"），這種
# 句子排進「最重要的建議」前三名時，`render_advice_cards()` 會對 `card["time"]`
# （已經是 "M:SS.ss" 格式的字串）呼叫 `_format_timestamp()`（要吃秒數），直接
# TypeError 崩潰——`app.py` 自己的頁面因為沒有綁定練習譜，正確性/節奏一律是
# 「資料不足」、從來不會產生帶時間戳記的句子，所以這個路徑之前沒被真的走到過。


def test_format_and_parse_timestamp_roundtrip():
    assert _format_timestamp(65.8) == "1:05.80"
    assert _parse_timestamp("1:05.80") == 65.8
    assert _parse_timestamp(_format_timestamp(123.45)) == 123.45


def test_render_advice_cards_handles_timestamped_card_without_crash():
    sample = [
        "0:01.49 附近有 5 個漏音/錯音。",
        "0:12.34 附近有 5 個漏音/錯音。",
        "整首力度變化很小（velocity 只差 13），可以嘗試更明顯的強弱對比。",
    ]
    cards = build_advice_cards(sample, max_cards=3)
    html, jump_specs = render_advice_cards(cards)

    assert "0:01" in html or "0:12" in html  # 卡片標題本身就帶時間（_short()）
    assert len(jump_specs) == 3
    timed = [s for s in jump_specs if s["visible"]]
    assert timed, "至少一張帶時間戳記的卡片應該是 visible 的"
    for spec in timed:
        assert isinstance(spec["time"], float)
        assert spec["time"] >= 0
        assert "跳到" in spec["label"]

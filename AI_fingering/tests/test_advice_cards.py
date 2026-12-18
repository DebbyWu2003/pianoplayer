import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

from advice_cards import build_advice_cards, classify

# 每一種句型照 sound_metrics.py 實際產生的格式各造一句（見
# docs/design_v2/建議卡片文案表.png 的對照表），確認都分到正確的類型/類別。


def test_note_accuracy_low_f1_is_advice():
    kind, card = classify("音符正確性：精確率 60%、召回率 55%（F1 = 58%）。")
    assert kind == "advice"
    assert card["category"] == "正確性"
    assert card["kind"] == "advice"


def test_note_accuracy_high_f1_is_praise():
    kind, card = classify("音符正確性：精確率 92%、召回率 88%（F1 = 90%）。")
    assert kind == "advice"
    assert card["kind"] == "praise"
    assert card["category"] == "正確性"


def test_missed_notes_near_time_is_advice_with_time():
    kind, card = classify("1:05.80 附近有 3 個漏音/錯音。")
    assert kind == "advice"
    assert card["category"] == "正確性"
    assert card["time"] == "1:05.80"


def test_missed_notes_unlocated_is_info():
    kind, card = classify("另外有 2 個漏彈的音，因為配對數太少無法估計實際時間點。")
    assert kind == "info"
    assert card is None


def test_overall_tempo_ratio_is_info():
    kind, card = classify("整體速度比（使用者彈奏／量化理想節奏）≈ 0.92（僅供參考，不影響分數——練習時放慢是正常的）。")
    assert kind == "info"


def test_local_tempo_deviation_is_advice_with_time():
    kind, card = classify("0:42.37 附近速度變快（局部速度偏離整體 23%）。")
    assert kind == "advice"
    assert card["category"] == "節奏"
    assert card["time"] == "0:42.37"


def test_evenness_cv_bad_is_advice():
    kind, card = classify("同時值音群的時間間隔變異係數 31%（顆粒均不均勻，建議 < 25%）。")
    assert kind == "advice"
    assert card["category"] == "節奏"


def test_evenness_cv_good_is_praise():
    kind, card = classify("同時值音群的時間間隔變異係數 10%（顆粒均不均勻，建議 < 25%）。")
    assert kind == "advice"
    assert card["kind"] == "praise"
    assert card["category"] == "節奏"


def test_target_emotion_rubato_line_is_info():
    kind, card = classify("目標情緒是「快樂」，時值處理可以比平常更自由（rubato）一點。")
    assert kind == "info"


def test_dynamics_evenness_std_bad_is_advice():
    kind, card = classify("同時值音群的力度標準差 25.0（力度平不平均，建議 < 20）。")
    assert kind == "advice"
    assert card["category"] == "力度"


def test_dynamics_evenness_std_ok_is_info():
    kind, card = classify("同時值音群的力度標準差 8.3（力度平不平均，建議 < 20）。")
    assert kind == "info"


def test_small_dynamic_range_is_advice():
    kind, card = classify("整首力度變化很小（velocity 只差 13），可以嘗試更明顯的強弱對比。")
    assert kind == "advice"
    assert card["category"] == "力度"


def test_dynamic_range_description_is_info():
    kind, card = classify("整首力度幅度（p90-p10）= 40。")
    assert kind == "info"


def test_melody_prominence_low_is_advice():
    kind, card = classify("旋律音有 30% 的比例比伴奏大聲（5 組和弦）。")
    assert kind == "advice"
    assert card["category"] == "力度"
    assert "浮出來" in card["title"]


def test_melody_prominence_mid_is_advice_different_wording():
    kind, card = classify("旋律音有 60% 的比例比伴奏大聲（5 組和弦）。")
    assert kind == "advice"
    assert "突出" in card["title"]


def test_melody_prominence_high_is_praise():
    kind, card = classify("旋律音有 80% 的比例比伴奏大聲（5 組和弦）。")
    assert kind == "advice"
    assert card["kind"] == "praise"


def test_no_chords_for_prominence_is_system():
    # advice_cards.py 把「沒有偵測到足夠的和弦...」歸類成系統訊息（放進聲音表現
    # 卡片下方的說明文字），不是 info（技術細節），見 `_rules()` 開頭的系統訊息清單。
    kind, card = classify("沒有偵測到足夠的和弦/多聲部同時發聲的情況，無法評估旋律是否被凸顯。")
    assert kind == "system"


def test_dynamics_no_target_is_system():
    kind, card = classify("力度控制沒有標準答案的目標值，這裡只評相對的平均度/對比，不代表要往某個固定方向改。")
    assert kind == "system"


def test_articulation_detached_is_advice():
    kind, card = classify("整體奏法偏斷奏（detached）（10% 的轉移是重疊/圓滑的）。")
    assert kind == "advice"
    assert card["category"] == "奏法"
    assert "斷奏" in card["title"]


def test_articulation_legato_is_advice():
    kind, card = classify("整體奏法偏圓滑（legato）（90% 的轉移是重疊/圓滑的）。")
    assert kind == "advice"
    assert card["category"] == "奏法"
    assert "圓滑" in card["title"]


def test_articulation_no_transitions_is_system():
    kind, card = classify("沒有足夠的相鄰音符轉移可以評估奏法。")
    assert kind == "system"


def test_articulation_no_duration_variance_is_system():
    kind, card = classify("⚠️ 這份參考沒有足夠的音符時值變化可以比較，奏法只能描述實際彈法，不能判斷對錯。")
    assert kind == "system"


def test_articulation_consistency_bad_is_advice():
    # 2026-12-18 新增：app.py 沒有參考時，articulation() 改用 consistency_std 當分數
    # （見 sound_metrics.py），這句只在那種情況下出現。
    kind, card = classify(
        "奏法一致性：同類型音群的圓滑/斷奏比例標準差 0.52"
        "（沒有樂譜意圖可以比對「彈得對不對」，只看「彈得穩不穩」，建議 < 0.4）。"
    )
    assert kind == "advice"
    assert card["category"] == "奏法"
    assert card["kind"] == "advice"
    assert "穩定" in card["title"]


def test_articulation_consistency_good_is_praise():
    kind, card = classify(
        "奏法一致性：同類型音群的圓滑/斷奏比例標準差 0.15"
        "（沒有樂譜意圖可以比對「彈得對不對」，只看「彈得穩不穩」，建議 < 0.4）。"
    )
    assert kind == "advice"
    assert card["kind"] == "praise"
    assert card["category"] == "奏法"


def test_pedal_sounding_legato_is_info():
    kind, card = classify("算進踏板延音後，10% 的轉移聽起來是連著的。")
    assert kind == "info"


def test_pedal_dissonance_window_is_advice_with_time():
    kind, card = classify("0:31.20–0:36.04 踏板期間音符不協和度偏高（0.71），可能和聲混濁，考慮提早換踏板。")
    assert kind == "advice"
    assert card["category"] == "奏法"
    assert card["time"] == "0:31.20"


def test_pedal_depth_is_info():
    kind, card = classify("踏板平均深度 45%（0% = 完全沒踩，100% = 一直踩到底；半踏板也算進去）。")
    assert kind == "info"


def test_pedal_coverage_is_info():
    kind, card = classify("踏板覆蓋率 60%（實驗性指標，僅供參考）。")
    assert kind == "info"


def test_system_messages_go_to_system_bucket():
    for note in [
        "沒有提供練習參考（reference），只能描述演奏本身，無法評估跟參考的符合度。",
        "沒有偵測到任何音符，無法評分。",
        "配對到的音符數太少（3 < 5），節奏指標不計分。",
        "沒有足夠的相鄰音符轉移可以評估奏法。",
        "沒有偵測到足夠的和弦/多聲部同時發聲的情況，無法評估旋律是否被凸顯。",
        "力度控制沒有標準答案的目標值，這裡只評相對的平均度/對比，不代表要往某個固定方向改。",
    ]:
        kind, card = classify(note)
        assert kind == "system"


def test_build_advice_cards_orders_and_caps_at_three():
    sample = [
        "整首力度變化很小（velocity 只差 13），可以嘗試更明顯的強弱對比。",
        "0:42.37 附近速度變快（局部速度偏離整體 23%）。",
        "1:05.80 附近有 3 個漏音/錯音。",
        "整體奏法偏斷奏（detached）（10% 的轉移是重疊/圓滑的）。",
    ]
    cards = build_advice_cards(sample, max_cards=3)
    assert len(cards["advice"]) == 3
    assert len(cards["more"]) == 1
    # 排序沿用 advice_zh 原本的嚴重度順序（不是重新排序）
    assert cards["advice"][0]["category"] == "力度"
    assert cards["more"][0]["category"] == "奏法"


def test_build_advice_cards_pads_with_praise_when_fewer_than_three_advice():
    sample = [
        "音符正確性：精確率 92%、召回率 88%（F1 = 90%）。",  # praise
        "0:42.37 附近速度變快（局部速度偏離整體 23%）。",  # advice
    ]
    cards = build_advice_cards(sample, max_cards=3)
    assert len(cards["advice"]) == 2
    assert any(c["kind"] == "praise" for c in cards["advice"])


def test_build_advice_cards_appends_pedal_line_to_articulation_card():
    sample = [
        "整體奏法偏斷奏（detached）（10% 的轉移是重疊/圓滑的）。",
        "算進踏板延音後，35% 的轉移聽起來是連著的。",
    ]
    cards = build_advice_cards(sample)
    articulation_card = next(c for c in cards["advice"] if c["category"] == "奏法")
    assert "35%" in articulation_card["body"]

import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

from emotion_cue_profiles import CUE_NAMES, EMOTION_LABELS_ZH, EMOTION_PROFILES, get_profile


def test_all_five_emotions_present_with_expected_labels():
    assert set(EMOTION_PROFILES.keys()) == set(EMOTION_LABELS_ZH)
    assert set(EMOTION_LABELS_ZH) == {"快樂", "悲傷", "溫柔", "激昂", "不安"}


def test_every_emotion_has_all_seven_cue_names():
    for emotion, profile in EMOTION_PROFILES.items():
        assert set(profile.keys()) == set(CUE_NAMES), emotion


def test_all_directions_are_valid_and_weights_start_flat_at_one():
    """計劃書明確要求『權重起始值全部是 1』，不該有任何情緒/線索的起始權重
    不一樣——表格裡的『強』/『很不規則』這類形容詞只是描述性註解。"""
    for emotion, profile in EMOTION_PROFILES.items():
        for cue_name, cue in profile.items():
            assert cue.direction in (-1, 0, 1), (emotion, cue_name)
            assert cue.weight == 1.0, (emotion, cue_name)


def test_happy_and_sad_match_the_pre_vetted_plan_table_exactly():
    """計劃書作者已經核對過二手資料的兩列，這次原封不動照抄，用這個測試鎖住，
    不要被之後的重構不小心改掉。"""
    happy = EMOTION_PROFILES["快樂"]
    assert [happy[c].direction for c in CUE_NAMES] == [1, 1, 0, -1, 1, -1, 1]

    sad = EMOTION_PROFILES["悲傷"]
    assert [sad[c].direction for c in CUE_NAMES] == [-1, -1, 0, 1, -1, 1, -1]


def test_happy_and_sad_are_exact_opposites():
    """快樂／悲傷在這張表裡的方向應該逐項相反（這是 Juslin 模型對這兩個
    高激動/低激動情緒一貫的描述方式），用來交叉檢查這兩列抄錯的機率。"""
    happy = EMOTION_PROFILES["快樂"]
    sad = EMOTION_PROFILES["悲傷"]
    for cue in CUE_NAMES:
        assert happy[cue].direction == -sad[cue].direction


def test_get_profile_returns_none_for_unspecified_or_unknown_emotion():
    assert get_profile("不指定") is None
    assert get_profile("隨便打的字") is None


def test_get_profile_returns_same_object_as_dict_lookup():
    assert get_profile("激昂") is EMOTION_PROFILES["激昂"]

"""Phase A5：驗證 `learning_gate.evaluate_attempt()` 新增的音符正確率過關規則（決策
D2），不跑真的 `pipeline.analyze()`（太重，需要影片/MIDI/模型），用 monkeypatch 換成
假的回傳值，只測過關判定邏輯本身。
"""

import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import learning_gate


def _fake_sound(note_accuracy_score: float | None) -> dict:
    return {
        "note_accuracy": {"raw": {}, "score_0_100": note_accuracy_score, "n": 10, "notes_zh": []},
        "timing": {"raw": {}, "score_0_100": 90.0, "n": 10, "notes_zh": []},
        "dynamics": {"raw": {}, "score_0_100": 80.0, "n": 10, "notes_zh": []},
        "articulation": {"raw": {}, "score_0_100": 85.0, "n": 10, "notes_zh": []},
        "overall": 85.0, "sub": {"note_accuracy": note_accuracy_score, "timing": 90.0,
                                  "dynamics": 80.0, "articulation": 85.0},
        "advice_zh": ["測試建議"],
    }


def _patch_analyze(monkeypatch, match_rate: float | None, n_transitions: int, sound: dict | None):
    def fake_analyze(*args, **kwargs):
        return {
            "summary": {"match_rate": match_rate, "n_transitions": n_transitions},
            "detail": None, "transitions": None, "top_divergent": None,
            "work_dir": "x", "audio_align": {}, "key_grid_refine": {}, "pedal": [],
            "sound": sound,
        }
    monkeypatch.setattr(learning_gate, "analyze", fake_analyze)


def test_pass_when_fingering_and_notes_both_above_threshold(monkeypatch):
    _patch_analyze(monkeypatch, match_rate=0.6, n_transitions=20, sound=_fake_sound(90.0))
    result = learning_gate.evaluate_attempt("v.mp4", "m.mid", {}, piece_id=None)
    assert result["verdict"] == "pass"
    assert result["passed"] is True


def test_fail_notes_when_fingering_passes_but_note_accuracy_too_low(monkeypatch):
    _patch_analyze(monkeypatch, match_rate=0.6, n_transitions=20, sound=_fake_sound(50.0))
    result = learning_gate.evaluate_attempt("v.mp4", "m.mid", {}, piece_id=None)
    assert result["verdict"] == "fail_notes"
    assert result["passed"] is False
    assert "音符正確率" in result["message"]


def test_fail_fingering_takes_priority_over_note_accuracy(monkeypatch):
    _patch_analyze(monkeypatch, match_rate=0.3, n_transitions=20, sound=_fake_sound(95.0))
    result = learning_gate.evaluate_attempt("v.mp4", "m.mid", {}, piece_id=None)
    assert result["verdict"] == "fail"  # 指法符合率本身就沒過，不是 fail_notes
    assert result["passed"] is False


def test_sound_analysis_off_falls_back_to_original_fingering_only_gate(monkeypatch):
    """沒有聲音資料（`sound=None`，例如 `sound_analysis=False` 或資料不足）時，
    不能因為缺資料就判不過關——維持原本只看指法符合率的行為。"""
    _patch_analyze(monkeypatch, match_rate=0.6, n_transitions=20, sound=None)
    result = learning_gate.evaluate_attempt("v.mp4", "m.mid", {}, piece_id=None)
    assert result["verdict"] == "pass"
    assert result["passed"] is True
    assert result["sound"] is None


def test_sound_key_present_in_return_dict(monkeypatch):
    sound = _fake_sound(90.0)
    _patch_analyze(monkeypatch, match_rate=0.6, n_transitions=20, sound=sound)
    result = learning_gate.evaluate_attempt("v.mp4", "m.mid", {}, piece_id=None)
    assert result["sound"] is sound

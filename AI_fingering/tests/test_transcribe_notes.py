"""`transcribe_notes.py` 在檔頭就 `import infer_fingering`，而 `infer_fingering.py`
又 `import tensorflow as tf`——這台機器上 TensorFlow 的 DLL 載入失敗（見
`docs/audio_expression_phaseA0_report_2026-10-30.md` §0），所以這個測試檔案在這台機器上
collect 階段就會失敗，不是這次新寫的程式碼有問題。換一台 TensorFlow 能正常載入的機器
（或修好這台機器的 TensorFlow 安裝）就能跑。
"""

import os
import sys
from types import SimpleNamespace

import pytest

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

transcribe_notes = pytest.importorskip(
    "transcribe_notes",
    reason="transcribe_notes 匯入 infer_fingering -> tensorflow，這台機器的 TF 安裝壞了",
)


def _mk_note(pitch, time, finger, duration, measure):
    return SimpleNamespace(pitch=pitch, time=time, fingering=finger, duration=duration, measure=measure)


def test_entry_includes_duration_beat_measure_when_measure_known():
    n = _mk_note(pitch=72, time=4.0, finger=1, duration=1.5, measure=2)
    entry = transcribe_notes._note_to_reference_entry(n)
    assert entry["pitch"] == 72
    assert entry["time"] == pytest.approx(4.0)
    assert entry["finger"] == 1
    assert entry["duration"] == pytest.approx(1.5)
    assert entry["measure"] == 2
    assert entry["beat"] == pytest.approx(1.0)  # 第 2 小節開頭 = 拍 1


def test_entry_beat_in_middle_of_measure():
    n = _mk_note(pitch=76, time=5.5, finger=2, duration=0.25, measure=2)
    entry = transcribe_notes._note_to_reference_entry(n)
    assert entry["measure"] == 2
    assert entry["beat"] == pytest.approx(2.5)  # (5.5 - 4) + 1


def test_entry_omits_beat_measure_when_measure_missing():
    """舊檔/沒有小節資訊時，不該硬掰一個 measure/beat 出來。"""
    n = _mk_note(pitch=60, time=0.0, finger=5, duration=1.0, measure=0)
    entry = transcribe_notes._note_to_reference_entry(n)
    assert "measure" not in entry
    assert "beat" not in entry
    assert entry["time"] == pytest.approx(0.0)
    assert entry["duration"] == pytest.approx(1.0)


def test_entry_defaults_finger_and_duration_when_missing():
    n = SimpleNamespace(pitch=60, time=0.0, measure=1)  # 沒有 fingering/duration 屬性
    entry = transcribe_notes._note_to_reference_entry(n)
    assert entry["finger"] == 0
    assert entry["duration"] == pytest.approx(0.0)

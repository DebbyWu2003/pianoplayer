import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import validate_articulation_perturbation as vap  # noqa: E402


def _detail():
    return pd.DataFrame({
        "onset": [0.0, 0.0, 1.0, 2.0],          # 前兩個音是和弦
        "key_offset": [0.8, 0.8, 1.4, 2.9],
        "frame_offset": [0.8, 0.8, 1.4, 2.9],
    })


def test_scale_durations_scales_key_and_reapplies_pedal():
    out = vap.scale_durations(_detail(), 0.5, pedal=[(1.0, 1.9)])
    assert out["key_offset"].tolist() == pytest.approx([0.4, 0.4, 1.2, 2.45])
    assert out["frame_offset"].tolist() == pytest.approx([0.4, 0.4, 1.9, 2.45])  # 1.2 落在踏板內


def test_scale_durations_mask_only_changes_selected_notes():
    out = vap.scale_durations(_detail(), 0.5, pedal=[], mask=np.array([True, False, False, True]))
    assert out["key_offset"].tolist() == pytest.approx([0.4, 0.8, 1.4, 2.45])


def test_uniform_detached_skips_chord_partner_and_keeps_last():
    out = vap.uniform_detached(_detail(), pedal=[], frac=0.5)
    # 和弦兩音的「下一個音」是 1.0 秒那個，不是彼此；最後一個音保持原長度
    assert out["key_offset"].tolist() == pytest.approx([0.5, 0.5, 1.5, 2.9])

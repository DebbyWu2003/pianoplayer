import os
import sys

import mido
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import validate_percepiano as vp  # noqa: E402


def test_parse_name_uses_last_field_as_segment():
    assert vp.parse_name("Schubert_D960_mv2_8bars_3_07") == {
        "piece": "Schubert_D960_mv2_8bars", "player": "3", "segment": 7,
    }
    assert vp.parse_name("Beethoven_WoO80_var10_8bars_Score2_8")["player"] == "Score2"
    assert vp.parse_name(" Schubert_D935_no.3_4bars_2_1 ")["segment"] == 1  # 官方有前置空白的檔名
    assert vp.parse_name("not_a_percepiano_name") is None


def _write_midi(path, notes, tpb=480):
    """notes: [(start_tick, end_tick, pitch)]"""
    mid = mido.MidiFile(ticks_per_beat=tpb)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    events = []
    for s, e, p in notes:
        events.append((s, 1, mido.Message("note_on", note=p, velocity=64)))
        events.append((e, 0, mido.Message("note_off", note=p, velocity=0)))
    events.sort(key=lambda x: (x[0], x[1]))
    last = 0
    for tick, _, msg in events:
        track.append(msg.copy(time=tick - last))
        last = tick
    mid.save(path)


def test_read_score_reference_in_beats(tmp_path):
    path = tmp_path / "x_Score_1.mid"
    _write_midi(path, [(0, 480, 60), (0, 480, 64), (480, 1440, 62)])
    ref = vp.read_score_reference(str(path))
    assert ref["left"] == []
    times = sorted((n["time"], n["pitch"], n["duration"]) for n in ref["right"])
    assert times == [(0.0, 60, 1.0), (0.0, 64, 1.0), (1.0, 62, 2.0)]


def test_index_prefers_score_over_score2(tmp_path):
    for name in ("P_8bars_Score_1.mid", "P_8bars_Score2_1.mid", "P_8bars_Score2_2.mid", "P_8bars_3_1.mid"):
        _write_midi(tmp_path / name, [(0, 480, 60)])
    idx = vp.index_score_files(str(tmp_path))
    assert os.path.basename(idx[("P_8bars", 1)]) == "P_8bars_Score_1.mid"
    assert os.path.basename(idx[("P_8bars", 2)]) == "P_8bars_Score2_2.mid"
    assert len(idx) == 2  # 真人演奏檔不算樂譜


def test_within_segment_ranks_remove_between_piece_offset():
    # 兩段：B 段的指標和評分都整體高很多，段落內則完全沒有關係（反向）。
    df = pd.DataFrame({
        "piece": ["A"] * 4 + ["B"] * 4, "segment": [1] * 8,
        "m": [1, 2, 3, 4, 101, 102, 103, 104],
        "y": [4, 3, 2, 1, 14, 13, 12, 11],
    })
    pooled = vp.spearman_with_cluster_ci(df.assign(segment=[1] * 4 + [2] * 4), "m", "y", n_boot=50)
    within = vp._within_segment_ranks(df, ["m", "y"])
    assert within["m"].between(0, 1).all()
    r_within, _ = __import__("scipy").stats.spearmanr(within["m"], within["y"])
    assert r_within < -0.9  # 段落內是反向
    assert pooled["n"] == 8


def test_spearman_ci_brackets_rho():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    df = pd.DataFrame({"x": x, "y": x + rng.normal(scale=0.5, size=200),
                       "piece": "P", "segment": np.repeat(np.arange(20), 10)})
    r = vp.spearman_with_cluster_ci(df, "x", "y", n_boot=200)
    assert r["rho"] > 0.7
    assert r["ci_low"] <= r["rho"] <= r["ci_high"]
    assert r["n_segments"] == 20


def test_too_few_rows_returns_none():
    df = pd.DataFrame({"x": [1, 2], "y": [1, 2], "piece": "P", "segment": [1, 1]})
    assert vp.spearman_with_cluster_ci(df, "x", "y")["rho"] is None

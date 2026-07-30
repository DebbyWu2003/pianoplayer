# Expressive Fingering Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a validated arousal signal (computed locally per note, no MusicXML metadata needed) influence the fingering decoder's soft-rule penalties, and document the result — together with the already-verified Viterbi DP engineering improvement and the VGMIDI arousal/valence validation findings — as one coherent research narrative.

**Architecture:** Two new pure-function additions in a new module (`expressive_pipeline.py`) reuse existing, unmodified helpers from `pig_pipeline.py`, `expression_analysis.py`, and `midi_expression_features.py` to compute a per-note arousal proxy and a decode variant that scales SOFT-rule penalties by it. A new script (`bilstm_expressive_decode.py`) loads the *already-trained* `checkpoints_bilstm_hybrid_only/` models (no retraining) and compares baseline vs. arousal-conditioned decoding on the existing val/test split. A new report file assembles the findings.

**Tech Stack:** Python, NumPy, pandas, TensorFlow/Keras (inference only), pytest.

## Global Constraints

- 只新增檔案，絕不修改任何既有檔案——`pig_pipeline.py`、`bilstm_common.py`、`bilstm_hybrid_only.py`、`expression_analysis.py`、`midi_expression_features.py`、`pianoplayer/hand.py` 一行都不動。
- 不重新訓練 BiLSTM 模型；一律載入 `checkpoints_bilstm_hybrid_only/{rh,lh}_bilstm_full.keras` 既有權重做推論。
- 所有新檔案放在 `AI_fingering/`（測試放 `AI_fingering/tests/`），程式碼註解/docstring 使用繁體中文，比照現有專案慣例（`pig_pipeline.py`、`bilstm_common.py` 等）的風格。
- 執行環境固定用 `AI_fingering/.venv/Scripts/python.exe`（已裝 pandas 3.0.3、numpy 2.4.6、tensorflow 2.21.0、scikit-learn 1.9.0；本計畫 Task 1 會另外裝 pytest）。
- HARD 違規規則永遠完全禁止，不受 arousal 影響——這是延續現有 `tiered` 解碼模式的既有設計原則，本計畫任何新解碼邏輯都不能打破這一點。

---

### Task 1: `compute_local_arousal` — 逐音局部 arousal 估計

**Files:**
- Create: `AI_fingering/expressive_pipeline.py`
- Create: `AI_fingering/tests/test_expressive_pipeline.py`

**Interfaces:**
- Produces: `compute_local_arousal(df_hand: pd.DataFrame) -> np.ndarray`（輸入需含欄位 `onset_time`, `offset_time`, `onset_vel`, `temp_midi`；輸出長度 = `len(df_hand)`，值域 `[-1, 1]`）
- Produces: `compute_local_arousal_for_piece(file_path: str, hand_channel: int) -> np.ndarray`（回傳跟 `pig_pipeline.build_piece_sequence` 產出的 `PieceData.events` 逐一對齊的局部 arousal 陣列）
- Consumes（既有、不修改）：`expression_analysis._clip`、`expression_analysis._tempo_to_arousal`、`expression_analysis._dynamics_to_signal`、`midi_expression_features._velocity_to_dynamics_level`、`midi_expression_features._STACCATO_GATE_RATIO`、`pig_pipeline.parse_pig_txt`、`pig_pipeline._annotate_chords`

- [ ] **Step 1: 在 AI_fingering venv 裝 pytest**

Run: `AI_fingering/.venv/Scripts/python.exe -m pip install pytest`
Expected: 安裝成功（此 venv 目前只有 pandas/numpy/tensorflow/sklearn，沒有 pytest）。

- [ ] **Step 2: 建立測試檔與失敗中的測試**

Create `AI_fingering/tests/test_expressive_pipeline.py`:

```python
import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import numpy as np
import pandas as pd
import pytest

from expressive_pipeline import compute_local_arousal, compute_local_arousal_for_piece


def _mk_df(onset_time, offset_time, onset_vel, temp_midi):
    return pd.DataFrame(
        {
            "onset_time": onset_time,
            "offset_time": offset_time,
            "onset_vel": onset_vel,
            "temp_midi": temp_midi,
        }
    )


def test_compute_local_arousal_returns_values_in_range():
    df = _mk_df(
        onset_time=[0.0, 0.5, 1.0, 1.5, 2.0],
        offset_time=[0.4, 0.9, 1.4, 1.9, 2.4],
        onset_vel=[60, 60, 60, 60, 60],
        temp_midi=[60, 62, 64, 65, 67],
    )
    arousal = compute_local_arousal(df)
    assert arousal.shape == (5,)
    assert np.all(arousal >= -1.0) and np.all(arousal <= 1.0)


def test_fast_loud_wide_leap_scores_higher_than_slow_soft_small_step():
    # 前段：快、大聲、大跳進（onset 間隔 0.1 秒、velocity 120、跳 12 半音）
    fast_df = _mk_df(
        onset_time=[0.0, 0.1, 0.2],
        offset_time=[0.08, 0.18, 0.28],
        onset_vel=[120, 120, 120],
        temp_midi=[60, 72, 60],
    )
    # 後段：慢、輕聲、級進（onset 間隔 1.0 秒、velocity 30、跳 1 半音）
    slow_df = _mk_df(
        onset_time=[0.0, 1.0, 2.0],
        offset_time=[0.9, 1.9, 2.9],
        onset_vel=[30, 30, 30],
        temp_midi=[60, 61, 60],
    )
    fast_arousal = compute_local_arousal(fast_df)
    slow_arousal = compute_local_arousal(slow_df)
    assert fast_arousal[1:].mean() > slow_arousal[1:].mean()


def test_compute_local_arousal_empty_df_returns_empty_array():
    df = _mk_df(onset_time=[], offset_time=[], onset_vel=[], temp_midi=[])
    arousal = compute_local_arousal(df)
    assert arousal.shape == (0,)


def test_compute_local_arousal_for_piece_aligns_with_valid_label_filter(tmp_path):
    # 手刻一個最小 PIG 格式檔案：3 個右手（channel 0）有效音符 + 1 個無效指法（99）會被濾掉。
    pig_text = (
        "0\t0.0\t0.4\tC4\t60\t60\t0\t1\n"
        "1\t0.5\t0.9\tD4\t70\t60\t0\t2\n"
        "2\t1.0\t1.4\tE4\t80\t60\t0\t99\n"
        "3\t1.5\t1.9\tF4\t90\t60\t0\t3\n"
    )
    pig_path = tmp_path / "999-1_fingering.txt"
    pig_path.write_text(pig_text, encoding="utf-8")

    arousal = compute_local_arousal_for_piece(str(pig_path), hand_channel=0)
    assert arousal.shape == (3,)  # 第三個音（指法 99）被濾掉，只剩 3 個有效音


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
```

- [ ] **Step 3: 執行測試確認失敗**

Run: `AI_fingering/.venv/Scripts/python.exe -m pytest AI_fingering/tests/test_expressive_pipeline.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'expressive_pipeline'`（檔案還沒建立）。

- [ ] **Step 4: 實作 `expressive_pipeline.py`**

Create `AI_fingering/expressive_pipeline.py`:

```python
"""表情感知指法解碼：從 PIG 原始音符資料估計逐音局部 arousal，並提供一個
會依 arousal 動態縮放 SOFT 規則懲罰的 Viterbi 混合解碼變體。

只讀取/呼叫 pig_pipeline.py、expression_analysis.py、midi_expression_features.py
既有的函式，不修改這三個檔案任何一行。

背景：expression_analysis.py 的 valence/arousal 公式是為「有小節/調性/速度標記的
MusicXML」設計的；PIG 指法資料集只有逐音的 onset/offset/velocity/音高，沒有小節、
調性、速度標記。本模組把 arousal 公式（VGMIDI 驗證過方向性的部分）改成逐音局部
估計，且刻意排除 valence（VGMIDI 驗證證明「大調=正向」假設不成立，即使已知調性
仍無相關，見 expressive_decode_report.md）與 density（PIG 無小節結構，逐小節密度
在此不適用）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from expression_analysis import _dynamics_to_signal, _tempo_to_arousal
from midi_expression_features import _STACCATO_GATE_RATIO, _velocity_to_dynamics_level
from pig_pipeline import _annotate_chords, parse_pig_txt

# 逐音局部 arousal 的四個成分權重，比例沿用 expression_analysis.py 的
# W_TEMPO_AROUSAL/W_DYNAMICS_AROUSAL/W_INTERVAL_AROUSAL/W_STACCATO_AROUSAL
# （0.35/0.20/0.10/0.10），扣掉不適用的 W_DENSITY_AROUSAL 後重新正規化至總和 1。
_RAW_WEIGHTS = {"tempo": 0.35, "dynamics": 0.20, "interval": 0.10, "staccato": 0.10}
_WEIGHT_SUM = sum(_RAW_WEIGHTS.values())
W_TEMPO = _RAW_WEIGHTS["tempo"] / _WEIGHT_SUM
W_DYNAMICS = _RAW_WEIGHTS["dynamics"] / _WEIGHT_SUM
W_INTERVAL = _RAW_WEIGHTS["interval"] / _WEIGHT_SUM
W_STACCATO = _RAW_WEIGHTS["staccato"] / _WEIGHT_SUM

MIN_IOI_SECONDS = 0.05  # 避免同時起奏（IOI=0）時除以零，夾在一個很快但有限的速度


def compute_local_arousal(df_hand: pd.DataFrame) -> np.ndarray:
    """對已跑過 _annotate_chords 的單手 DataFrame，逐音估計局部 arousal（[-1,1]）。

    需要欄位：onset_time, offset_time, onset_vel, temp_midi。
    """
    n = len(df_hand)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    onsets = df_hand["onset_time"].to_numpy(dtype=np.float64)
    offsets = df_hand["offset_time"].to_numpy(dtype=np.float64)
    velocities = df_hand["onset_vel"].to_numpy(dtype=np.float64)
    pitches = df_hand["temp_midi"].to_numpy(dtype=np.float64)

    ioi = np.diff(onsets, prepend=onsets[0])
    ioi = np.maximum(ioi, MIN_IOI_SECONDS)
    local_bpm = 60.0 / ioi
    tempo_signal = np.array([_tempo_to_arousal(bpm) for bpm in local_bpm])

    dynamics_level = np.array([_velocity_to_dynamics_level(v) for v in velocities])
    dynamics_signal = np.array([_dynamics_to_signal(level) for level in dynamics_level])

    intervals = np.abs(np.diff(pitches, prepend=pitches[0]))
    interval_signal = np.clip(intervals / 12.0, 0.0, 1.0)

    next_onset = np.roll(onsets, -1)
    next_onset[-1] = offsets[-1]
    gap = np.maximum(next_onset - onsets, 1e-6)
    duration = np.maximum(offsets - onsets, 0.0)
    gate_ratio = duration / gap
    staccato_signal = np.where(gate_ratio < _STACCATO_GATE_RATIO, 1.0, -1.0)

    arousal = (
        W_TEMPO * tempo_signal
        + W_DYNAMICS * dynamics_signal
        + W_INTERVAL * interval_signal
        + W_STACCATO * staccato_signal
    )
    return np.clip(arousal, -1.0, 1.0)


def compute_local_arousal_for_piece(file_path: str, hand_channel: int) -> np.ndarray:
    """對單一 PIG 檔案的其中一手，回傳跟 pig_pipeline.build_piece_sequence 產出的
    PieceData.events 逐一對齊的局部 arousal 陣列（套用同樣的 valid_mask 篩選邏輯，
    確保跟該曲目的 PieceData.y / events 順序、長度一致）。
    """
    df = parse_pig_txt(file_path)
    if df is None:
        return np.empty(0, dtype=np.float64)

    df_hand = df[df["channel"] == hand_channel].copy()
    if len(df_hand) < 2:
        return np.empty(0, dtype=np.float64)

    df_hand = _annotate_chords(df_hand)
    labels = df_hand["finger_number"].abs().to_numpy() - 1
    valid_mask = (labels >= 0) & (labels <= 4)
    if not valid_mask.all():
        df_hand = df_hand.loc[valid_mask].reset_index(drop=True)

    return compute_local_arousal(df_hand)
```

- [ ] **Step 5: 執行測試確認通過**

Run: `AI_fingering/.venv/Scripts/python.exe -m pytest AI_fingering/tests/test_expressive_pipeline.py -v`
Expected: 4 個測試全部 PASS。

- [ ] **Step 6: Commit**

`expressive_pipeline.py` imports from `expression_analysis.py` and
`midi_expression_features.py`, both of which are currently untracked in git
(pre-existing files from earlier work, not part of this plan's changes).
Commit them alongside `expressive_pipeline.py` so the import resolves in a
fresh clone — this task is what makes them load-bearing dependencies, so
this is where they should enter version control:

```bash
git add AI_fingering/expressive_pipeline.py AI_fingering/tests/test_expressive_pipeline.py AI_fingering/expression_analysis.py AI_fingering/midi_expression_features.py
git commit -m "Add local arousal proxy for PIG note-level fingering data

Computes a per-note arousal estimate (tempo/dynamics/interval/articulation,
same directional weights validated on VGMIDI) directly from PIG's raw
onset/velocity/pitch columns, since the fingering dataset has no measure,
key, or tempo markings for expression_analysis.py's measure-level formula
to use. Deliberately excludes valence (shown invalid on VGMIDI even with
known key) and density (no measure structure in PIG).

Also commits expression_analysis.py and midi_expression_features.py, which
were previously untracked but are now load-bearing import dependencies of
expressive_pipeline.py."
```

---

### Task 2: `viterbi_hybrid_decode_expressive` — arousal 條件式解碼

**Files:**
- Modify: `AI_fingering/expressive_pipeline.py`（延續 Task 1 建立的檔案，新增函式）
- Modify: `AI_fingering/tests/test_expressive_pipeline.py`（延續 Task 1 建立的檔案，新增測試）

**Interfaces:**
- Consumes: Task 1 的 `compute_local_arousal`／`compute_local_arousal_for_piece`（本任務不直接呼叫，但同一檔案）
- Consumes（既有、不修改）：`pig_pipeline.NEG_INF`、`pig_pipeline.NoteEvent`、`pig_pipeline.HybridDecodeConfig`、`pig_pipeline.RuleSeverity`、`pig_pipeline.direction_bucket`、`pig_pipeline.hand_size_factor`、`pig_pipeline.transition_rule_severity`、`pig_pipeline.viterbi_hybrid_decode`（只在測試裡用來做等價性比對）
- Produces: `viterbi_hybrid_decode_expressive(emission_probs: np.ndarray, events: list[NoteEvent], local_arousal: np.ndarray, *, hand_side: Literal["right","left"], decode_config: HybridDecodeConfig, arousal_sensitivity: float = 0.0, transition_log_prior: np.ndarray | None = None) -> np.ndarray`（後續 Task 3 會呼叫這個函式）

- [ ] **Step 1: 新增失敗中的測試**

Append to `AI_fingering/tests/test_expressive_pipeline.py` (在既有 imports 下方加一行，並在檔案結尾 `if __name__` 之前加入新測試):

```python
from pig_pipeline import HybridDecodeConfig, NoteEvent, viterbi_hybrid_decode

from expressive_pipeline import viterbi_hybrid_decode_expressive


def _mk_event(midi, onset, key_x, is_chord=False, chord_id=-1, chord_nr=0, n_in_chord=1):
    return NoteEvent(
        midi=midi,
        onset=onset,
        duration=0.3,
        is_black=False,
        key_x=key_x,
        is_chord=is_chord,
        chord_id=chord_id,
        chord_nr=chord_nr,
        n_in_chord=n_in_chord,
    )


def test_expressive_decode_matches_baseline_when_sensitivity_zero():
    rng = np.random.default_rng(0)
    events = [_mk_event(60 + i, onset=float(i), key_x=float(i) * 2.0) for i in range(6)]
    probs = rng.dirichlet(np.ones(5), size=len(events))
    config = HybridDecodeConfig(hand_size="M", soft_log_penalty=-2.5, transition_weight=0.0)
    local_arousal = rng.uniform(-1, 1, size=len(events))

    baseline = viterbi_hybrid_decode(probs, events, hand_side="right", decode_config=config)
    expressive = viterbi_hybrid_decode_expressive(
        probs,
        events,
        local_arousal,
        hand_side="right",
        decode_config=config,
        arousal_sensitivity=0.0,
    )
    assert np.array_equal(baseline, expressive)


def test_expressive_decode_still_blocks_hard_violation_regardless_of_arousal():
    # 同一和弦兩音用同一指是 HARD 違規，理應永遠被禁止，不管 arousal 多極端。
    events = [
        _mk_event(60, onset=0.0, key_x=0.0, is_chord=True, chord_id=0, chord_nr=0, n_in_chord=2),
        _mk_event(64, onset=0.0, key_x=5.0, is_chord=True, chord_id=0, chord_nr=1, n_in_chord=2),
    ]
    # emission 機率刻意讓「兩音都用食指」看起來最誘人（index 1 = finger 2）。
    probs = np.array([[0.05, 0.8, 0.05, 0.05, 0.05], [0.05, 0.8, 0.05, 0.05, 0.05]])
    config = HybridDecodeConfig(hand_size="M", soft_log_penalty=-2.5, transition_weight=0.0)
    local_arousal = np.array([1.0, 1.0])

    result = viterbi_hybrid_decode_expressive(
        probs,
        events,
        local_arousal,
        hand_side="right",
        decode_config=config,
        arousal_sensitivity=10.0,
    )
    assert result[0] != result[1]


def test_expressive_decode_length_mismatch_raises():
    events = [_mk_event(60, onset=0.0, key_x=0.0), _mk_event(62, onset=1.0, key_x=2.0)]
    probs = np.full((2, 5), 0.2)
    config = HybridDecodeConfig(hand_size="M")
    with pytest.raises(ValueError):
        viterbi_hybrid_decode_expressive(
            probs, events, np.array([0.0]), hand_side="right", decode_config=config,
        )
```

- [ ] **Step 2: 執行測試確認失敗**

Run: `AI_fingering/.venv/Scripts/python.exe -m pytest AI_fingering/tests/test_expressive_pipeline.py -v`
Expected: 新增的 3 個測試 FAIL — `ImportError: cannot import name 'viterbi_hybrid_decode_expressive'`。

- [ ] **Step 3: 實作 `viterbi_hybrid_decode_expressive`**

Append to `AI_fingering/expressive_pipeline.py` (在檔案結尾追加，並把 import 區塊擴充為下列完整內容，取代 Task 1 寫的 import 區塊):

```python
from typing import Literal

from pig_pipeline import (
    NEG_INF,
    HybridDecodeConfig,
    NoteEvent,
    RuleSeverity,
    _annotate_chords,
    direction_bucket,
    hand_size_factor,
    parse_pig_txt,
    transition_rule_severity,
)
```

（這行取代 Task 1 原本 `from pig_pipeline import _annotate_chords, parse_pig_txt`。）

然後在檔案結尾新增：

```python
def viterbi_hybrid_decode_expressive(
    emission_probs: np.ndarray,
    events: list[NoteEvent],
    local_arousal: np.ndarray,
    *,
    hand_side: Literal["right", "left"],
    decode_config: HybridDecodeConfig,
    arousal_sensitivity: float = 0.0,
    transition_log_prior: np.ndarray | None = None,
) -> np.ndarray:
    """跟 pig_pipeline.viterbi_hybrid_decode 相同的 Viterbi 解碼，差異只在：
    SOFT 規則的懲罰強度會依每個音的局部 arousal 動態縮放
    （scale = clip(1 - arousal_sensitivity * local_arousal[t], 0, 1)）。
    HARD 規則永遠完全禁止，不受 arousal 影響。arousal_sensitivity=0 時的行為
    與呼叫 pig_pipeline.viterbi_hybrid_decode(..., decode_config=decode_config,
    transition_log_prior=transition_log_prior) 完全相同。
    """
    if len(events) == 0:
        return np.empty((0,), dtype=np.int64)
    if len(events) == 1:
        return np.array([int(np.argmax(emission_probs[0]))], dtype=np.int64)
    if len(local_arousal) != len(events):
        raise ValueError(
            f"local_arousal 長度（{len(local_arousal)}）必須跟 events 長度（{len(events)}）一致"
        )

    hf = hand_size_factor(decode_config.hand_size)
    log_emit = np.log(np.clip(emission_probs, 1e-9, 1.0))
    n_states = 5
    use_prior = transition_log_prior is not None and decode_config.transition_weight != 0.0

    dp = log_emit[0].copy()
    back = np.zeros((len(events), n_states), dtype=np.int64)

    for t in range(1, len(events)):
        new_dp = np.full(n_states, NEG_INF, dtype=np.float64)
        na = events[t - 1]
        nb = events[t]
        bucket = direction_bucket(na, nb) if use_prior else 0
        arousal_scale = float(np.clip(1.0 - arousal_sensitivity * local_arousal[t], 0.0, 1.0))

        for fb in range(n_states):
            best_score = NEG_INF
            best_fa = 0
            for fa in range(n_states):
                severity = transition_rule_severity(fa + 1, fb + 1, na, nb, hf, hand_side)
                penalty = decode_config.resolve_penalty(severity)
                if severity == RuleSeverity.SOFT and penalty > NEG_INF / 2:
                    penalty = penalty * arousal_scale
                if penalty <= NEG_INF / 2:
                    score = NEG_INF
                else:
                    score = dp[fa] + penalty + log_emit[t, fb]
                    if use_prior:
                        score += decode_config.transition_weight * transition_log_prior[bucket, fa, fb]
                if score > best_score:
                    best_score = score
                    best_fa = fa
            new_dp[fb] = best_score
            back[t, fb] = best_fa
        dp = new_dp

    path = np.zeros(len(events), dtype=np.int64)
    path[-1] = int(np.argmax(dp))
    for t in range(len(events) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path
```

- [ ] **Step 4: 執行測試確認通過**

Run: `AI_fingering/.venv/Scripts/python.exe -m pytest AI_fingering/tests/test_expressive_pipeline.py -v`
Expected: 全部 7 個測試（Task 1 的 4 個 + Task 2 的 3 個）PASS。

- [ ] **Step 5: Commit**

```bash
git add AI_fingering/expressive_pipeline.py AI_fingering/tests/test_expressive_pipeline.py
git commit -m "Add arousal-conditioned Viterbi hybrid decode variant

viterbi_hybrid_decode_expressive scales SOFT-rule penalties by each note's
local arousal (sensitivity=0 is proven bit-identical to the existing
pig_pipeline.viterbi_hybrid_decode via regression test); HARD rules stay
absolutely forbidden regardless of arousal, unchanged from the existing
tiered decode design."
```

---

### Task 3: `bilstm_expressive_decode.py` — 用既有 checkpoint 比較 baseline 與 expressive 解碼

**Files:**
- Create: `AI_fingering/bilstm_expressive_decode.py`

**Interfaces:**
- Consumes: Task 1/2 的 `compute_local_arousal_for_piece`、`viterbi_hybrid_decode_expressive`
- Consumes（既有、不修改）：`bilstm_common.predict_piece_probs`、`bilstm_common.save_csv_safe`、`pig_pipeline.{HybridDecodeConfig, collect_piece_sequences, count_constraint_violations, general_match_rate, split_train_val_by_piece, tolerance_match_rate, viterbi_hybrid_decode}`
- Produces: 執行後在 `AI_fingering/outputs_bilstm_expressive/` 產出 `{rh,lh}_arousal_sweep.csv`（驗證集網格搜尋結果）與 `expressive_vs_baseline.csv`（測試集 baseline vs expressive 比較，供 Task 4 報告使用）

- [ ] **Step 1: 撰寫腳本**

Create `AI_fingering/bilstm_expressive_decode.py`:

```python
"""比較 baseline hybrid 解碼 vs 表情感知（arousal-conditioned）解碼。

只載入 checkpoints_bilstm_hybrid_only/ 既有的訓練結果，不重新訓練模型——這個實驗
只測「解碼階段導入局部 arousal 訊號」有沒有幫助，跟模型本身無關。

使用方式:
    AI_fingering/.venv/Scripts/python.exe bilstm_expressive_decode.py
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf

from bilstm_common import predict_piece_probs, save_csv_safe
from expressive_pipeline import compute_local_arousal_for_piece, viterbi_hybrid_decode_expressive
from pig_pipeline import (
    HybridDecodeConfig,
    collect_piece_sequences,
    count_constraint_violations,
    general_match_rate,
    split_train_val_by_piece,
    tolerance_match_rate,
    viterbi_hybrid_decode,
)

CHECKPOINT_DIR = os.path.join(os.getcwd(), "checkpoints_bilstm_hybrid_only")
OUTPUT_DIR = os.path.join(os.getcwd(), "outputs_bilstm_expressive")
os.makedirs(OUTPUT_DIR, exist_ok=True)

FOLDER_PATH = r"C:\pianoplayer\PianoFingeringDataset_v1.2\PianoFingeringDataset_v1.2\FingeringFiles"
VAL_RATIO = 0.15
VAL_SEED = 42

TRAIN_IDS = set(range(31, 151))
TEST_IDS_MAP = {
    "Bach": set(range(1, 11)),
    "Mozart": set(range(11, 21)),
    "Chopin": set(range(21, 31)),
}
HAND_MAP = {
    "RH": {"channel": 0, "side": "right"},
    "LH": {"channel": 1, "side": "left"},
}
AROUSAL_SENSITIVITIES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def _load_files() -> tuple[list[str], dict[str, list[str]]]:
    all_files = glob.glob(os.path.join(FOLDER_PATH, "*_fingering.txt"))
    train_files_all: list[str] = []
    test_files_map: dict[str, list[str]] = {k: [] for k in TEST_IDS_MAP}
    for file_path in all_files:
        file_name = os.path.basename(file_path)
        try:
            piece_id = int(file_name.split("-")[0])
        except (ValueError, IndexError):
            continue
        if piece_id in TRAIN_IDS:
            train_files_all.append(file_path)
        else:
            for composer, ids in TEST_IDS_MAP.items():
                if piece_id in ids:
                    test_files_map[composer].append(file_path)
                    break
    return train_files_all, test_files_map


def _arousal_arrays(pieces, hand_channel: int) -> list[np.ndarray]:
    arrays = []
    for piece in pieces:
        arousal = compute_local_arousal_for_piece(piece.file_path, hand_channel)
        if len(arousal) != len(piece.events):
            raise ValueError(
                f"{piece.file_path}: arousal 長度 {len(arousal)} 跟 events 長度 "
                f"{len(piece.events)} 不一致"
            )
        arrays.append(arousal)
    return arrays


def _evaluate(model, pieces, arousal_arrays, hand_side, decode_fn) -> dict:
    all_y, all_pred = [], []
    violations = hard_violations = soft_violations = 0
    for piece, arousal in zip(pieces, arousal_arrays):
        probs = predict_piece_probs(model, piece)
        pred = decode_fn(probs, piece.events, arousal)
        all_y.append(piece.y)
        all_pred.append(pred)
        violations += count_constraint_violations(pred, piece.events, hand_side=hand_side)
        hard_violations += count_constraint_violations(
            pred, piece.events, hand_side=hand_side, severity="hard"
        )
        soft_violations += count_constraint_violations(
            pred, piece.events, hand_side=hand_side, severity="soft"
        )
    y_true = np.concatenate(all_y) if all_y else np.empty(0, dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.empty(0, dtype=np.int64)
    return {
        "gm": general_match_rate(y_true, y_pred),
        "tol1": tolerance_match_rate(y_true, y_pred, tolerance=1),
        "violations": violations,
        "hard_violations": hard_violations,
        "soft_violations": soft_violations,
        "samples": int(len(y_true)),
    }


def main() -> None:
    train_files_all, test_files_map = _load_files()
    _, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=VAL_SEED)

    summary_rows: list[dict] = []

    for hand_name, hand_cfg in HAND_MAP.items():
        hand_channel = hand_cfg["channel"]
        hand_side = hand_cfg["side"]
        model_path = os.path.join(CHECKPOINT_DIR, f"{hand_name.lower()}_bilstm_full.keras")
        policy_path = os.path.join(CHECKPOINT_DIR, f"{hand_name.lower()}_decode_policy.json")
        prior_path = os.path.join(CHECKPOINT_DIR, f"{hand_name.lower()}_transition_prior.npy")
        if not (os.path.exists(model_path) and os.path.exists(policy_path)):
            print(f"警告: 找不到 {hand_name} 的既有 checkpoint，略過（請先跑過 bilstm_hybrid_only.py）。")
            continue

        model = tf.keras.models.load_model(model_path)
        with open(policy_path, "r", encoding="utf-8") as f:
            policy_json = json.load(f)
        transition_prior = np.load(prior_path) if os.path.exists(prior_path) else None

        base_config = HybridDecodeConfig(
            hand_size="M",
            soft_log_penalty=policy_json["soft_log_penalty"],
            constraint_mode=policy_json["constraint_mode"],
            apply_soft_rules=policy_json["apply_soft_rules"],
            transition_weight=policy_json["transition_weight"],
        )

        val_pieces = collect_piece_sequences(val_files, hand_channel)
        val_arousal = _arousal_arrays(val_pieces, hand_channel)

        print(f"\n{hand_name}: 在驗證集上搜尋 arousal_sensitivity（曲數={len(val_pieces)}）")
        best_sensitivity = 0.0
        best_gm = -1.0
        best_violations = None
        sweep_rows = []
        for sensitivity in AROUSAL_SENSITIVITIES:

            def decode_fn(probs, events, arousal, s=sensitivity):
                return viterbi_hybrid_decode_expressive(
                    probs,
                    events,
                    arousal,
                    hand_side=hand_side,
                    decode_config=base_config,
                    arousal_sensitivity=s,
                    transition_log_prior=transition_prior,
                )

            metrics = _evaluate(model, val_pieces, val_arousal, hand_side, decode_fn)
            sweep_rows.append({"arousal_sensitivity": sensitivity, **metrics})
            if metrics["gm"] > best_gm + 1e-9 or (
                abs(metrics["gm"] - best_gm) <= 1e-9
                and (best_violations is None or metrics["violations"] < best_violations)
            ):
                best_gm = metrics["gm"]
                best_violations = metrics["violations"]
                best_sensitivity = sensitivity

        sweep_df = pd.DataFrame(sweep_rows)
        sweep_path = save_csv_safe(
            sweep_df, os.path.join(OUTPUT_DIR, f"{hand_name.lower()}_arousal_sweep.csv")
        )
        print(
            f"{hand_name}: 最佳 arousal_sensitivity={best_sensitivity}"
            f"（驗證集 GM={best_gm:.4f}），掃描結果存於 {sweep_path}"
        )

        for composer, files in test_files_map.items():
            test_pieces = collect_piece_sequences(files, hand_channel)
            if not test_pieces:
                continue
            test_arousal = _arousal_arrays(test_pieces, hand_channel)

            def baseline_decode(probs, events, arousal):
                return viterbi_hybrid_decode(
                    probs,
                    events,
                    hand_side=hand_side,
                    decode_config=base_config,
                    transition_log_prior=transition_prior,
                )

            def expressive_decode(probs, events, arousal, s=best_sensitivity):
                return viterbi_hybrid_decode_expressive(
                    probs,
                    events,
                    arousal,
                    hand_side=hand_side,
                    decode_config=base_config,
                    arousal_sensitivity=s,
                    transition_log_prior=transition_prior,
                )

            baseline_metrics = _evaluate(model, test_pieces, test_arousal, hand_side, baseline_decode)
            expressive_metrics = _evaluate(model, test_pieces, test_arousal, hand_side, expressive_decode)

            print(
                f"{hand_name}-{composer}: baseline GM={baseline_metrics['gm']:.4f} "
                f"expressive GM={expressive_metrics['gm']:.4f} "
                f"(Δ{expressive_metrics['gm'] - baseline_metrics['gm']:+.4f}), "
                f"violations {baseline_metrics['violations']}→{expressive_metrics['violations']}"
            )

            summary_rows.append(
                {
                    "hand": hand_name,
                    "composer": composer,
                    "best_arousal_sensitivity": best_sensitivity,
                    "baseline_gm": baseline_metrics["gm"],
                    "expressive_gm": expressive_metrics["gm"],
                    "gm_delta": expressive_metrics["gm"] - baseline_metrics["gm"],
                    "baseline_violations": baseline_metrics["violations"],
                    "expressive_violations": expressive_metrics["violations"],
                    "baseline_hard_violations": baseline_metrics["hard_violations"],
                    "expressive_hard_violations": expressive_metrics["hard_violations"],
                    "samples": expressive_metrics["samples"],
                }
            )

    if summary_rows:
        results_df = pd.DataFrame(summary_rows)
        results_path = save_csv_safe(
            results_df, os.path.join(OUTPUT_DIR, "expressive_vs_baseline.csv")
        )
        print(f"\n結果已存檔: {results_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 執行腳本，確認能跑完並產出 CSV**

Run: `AI_fingering/.venv/Scripts/python.exe AI_fingering/bilstm_expressive_decode.py`（在 repo 根目錄執行；腳本內部用 `os.getcwd()` 組 checkpoint/輸出路徑，若從別的目錄執行需先 `cd AI_fingering`）

Expected:
- 終端機印出 RH/LH 各自的驗證集 arousal_sensitivity 掃描結果，以及 6 個 hand×composer 組合的 baseline vs expressive GM 比較。
- `AI_fingering/outputs_bilstm_expressive/rh_arousal_sweep.csv`、`lh_arousal_sweep.csv`、`expressive_vs_baseline.csv` 三個檔案被建立。
- 不會出現任何 `ValueError`（若跳出 arousal 長度不一致的錯誤，回頭檢查 Task 1 的 `compute_local_arousal_for_piece` 篩選邏輯是否跟 `pig_pipeline.build_piece_sequence` 一致）。

- [ ] **Step 3: Commit**

```bash
git add AI_fingering/bilstm_expressive_decode.py AI_fingering/outputs_bilstm_expressive/
git commit -m "Add baseline-vs-expressive decode comparison script

Loads the existing checkpoints_bilstm_hybrid_only/ models (no retraining)
and compares standard hybrid decoding against arousal-conditioned decoding
on the same val/test split, grid-searching arousal sensitivity on
validation only, consistent with the existing decode-config tuning
methodology."
```

---

### Task 4: `expressive_decode_report.md` — 整合三條研究線的敘事報告，並收尾 commit

**Files:**
- Create: `AI_fingering/expressive_decode_report.md`
- Commit（收尾，不修改內容）: `AI_fingering/vgmidi_benchmark.py`、`AI_fingering/midi_expression_features.py`、`AI_fingering/vgmidi_data/`、`AI_fingering/vgmidi_benchmark_results.csv`（既存、目前未追蹤）

**Interfaces:**
- Consumes: Task 3 產出的 `outputs_bilstm_expressive/{rh,lh}_arousal_sweep.csv` 與 `expressive_vs_baseline.csv`（本任務需要讀取這些真實數字填入報告，不可留空）

- [ ] **Step 1: 讀取 Task 3 的實際輸出數字**

打開 `AI_fingering/outputs_bilstm_expressive/expressive_vs_baseline.csv` 與兩個 `*_arousal_sweep.csv`，記下每個 hand×composer 的 `baseline_gm`、`expressive_gm`、`gm_delta`、違規數，以及每隻手最終選中的 `best_arousal_sensitivity`。這些數字會直接用在下一步的報告表格裡（用實際跑出來的數字取代，不要留佔位符）。

- [ ] **Step 2: 撰寫報告**

Create `AI_fingering/expressive_decode_report.md`，內容結構如下（表格數字依 Step 1 讀到的實際 CSV 內容填入）：

```markdown
# 表情感知指法解碼：研究敘事整合報告

## 1. Viterbi DP 工程貢獻

`pianoplayer/hand.py` 的 `Hand.optimize_seq()` 在 `preserve_posture_memory=False`
時，把原本指數複雜度的 DFS backtracking 改寫成 O(depth×25) 的 Viterbi 動態規劃
（`_optimize_seq_viterbi`），並修正了尾端音符不足 9 音時「重複最後一音」湊滿
lookahead 窗口的正確性問題（改用 `_fill_lookahead_window` 回傳真實的較短窗口）。
`tests/test_hand_regression.py` 的 `test_viterbi_matches_dfs_without_posture_memory`
證明兩種搜尋方式在同樣輸入下輸出完全一致（誤差 < 1e-9），確認這是一個行為不變的
效能／正確性改進。

## 2. Arousal-conditioned 解碼實驗

### 2.1 動機與方法

`expression_analysis.py` 的 valence/arousal 公式是為「有小節/調性/速度標記的
MusicXML」設計的，但 PIG 指法資料集（訓練/測試 BiLSTM 用的 Bach/Mozart/Chopin
曲目）只有逐音的 onset/offset/velocity/音高，沒有這些標記。`expressive_pipeline.py`
的 `compute_local_arousal` 改成從這些逐音原始資料直接估計局部 arousal（速度、力度、
音程跳進、圓滑/斷奏比例四個成分，方向性沿用 VGMIDI 驗證過的權重），刻意不含
valence（見第 3 節，已證明無效）與小節密度（PIG 無小節結構）。

`viterbi_hybrid_decode_expressive` 讓每個音的 SOFT 規則懲罰強度依該音的局部
arousal 動態縮放，HARD 規則不受影響。不重新訓練模型，只在既有
`checkpoints_bilstm_hybrid_only/` checkpoint 上比較解碼策略。

### 2.2 結果

驗證集網格搜尋出的最佳 arousal_sensitivity：

| Hand | 最佳 arousal_sensitivity | 驗證集 GM |
|---|---|---|
| RH | [由 rh_arousal_sweep.csv 填入] | [由 rh_arousal_sweep.csv 填入] |
| LH | [由 lh_arousal_sweep.csv 填入] | [由 lh_arousal_sweep.csv 填入] |

測試集 baseline vs expressive 解碼比較：

| Hand | Composer | Baseline GM | Expressive GM | Δ | Baseline 違規 | Expressive 違規 |
|---|---|---|---|---|---|---|
| RH | Bach | [填入] | [填入] | [填入] | [填入] | [填入] |
| RH | Mozart | [填入] | [填入] | [填入] | [填入] | [填入] |
| RH | Chopin | [填入] | [填入] | [填入] | [填入] | [填入] |
| LH | Bach | [填入] | [填入] | [填入] | [填入] | [填入] |
| LH | Mozart | [填入] | [填入] | [填入] | [填入] | [填入] |
| LH | Chopin | [填入] | [填入] | [填入] | [填入] | [填入] |

### 2.3 討論

[依實際數字誠實討論：若 GM 上升，說明局部 arousal 訊號確實對解碼決策有幫助；
若持平或下降，說明可能原因（例如局部 arousal 代理本身未經獨立驗證、PIG 資料的
音符級 arousal 估計比 VGMIDI 的小節級估計雜訊更大），兩種結果都是有效的研究發現，
不需要為了好看的數字重新調整方法論。]

## 3. VGMIDI 驗證與限制討論

用 VGMIDI（200 首遊戲配樂、每首約 30 位受試者標註逐小節 valence/arousal）驗證
`expression_analysis.py` 規則式輸出的可信度：

| 切法 | n | valence r（平均／中位數） | arousal r（平均／中位數） |
|---|---|---|---|
| 全體 | 200 | −0.038 / −0.049 | +0.198 / +0.183 |
| 已知調性標記 | 141 | −0.051 / −0.068 | +0.211 / — |
| 無調性標記（退回大調預設） | 59 | −0.009 / −0.015 | +0.169 / — |

**arousal 有真實但偏弱的正相關**（74% 曲子方向正確），符合音樂心理學文獻裡
「arousal 較容易從速度/力度等外顯特徵預測」的一般結論。

**valence 幾乎無相關**，且即使限定「已知調性」的子集，相關係數依然是負的——
證明「大調=正向/小調=負向」這個核心假設在 VGMIDI 語料上不成立，不是資料缺失
造成的假象。這與 MER（音樂情緒辨識）文獻裡「valence 比 arousal 更難從樂理特徵
預測」的已知問題一致，不代表方法論設計特別失敗。

**限制**：VGMIDI 是電玩配樂，跟目標曲目（Bach/Mozart/Chopin）風格不同，這些
相關係數只能當作「規則式方法論在其設計語境下大致可行」的佐證，不是系統在目標
曲目上有效的直接證據。

**定位**：本節與第 2 節的表情分析工作，是指法研究之外的加分探索，不是論文的
核心貢獻——核心貢獻仍是 `AI_fingering/experiment_report.md` 記錄的多標註者一致率
分析（現有 baseline 模型 GM 達到人類標註者一致率上限的 89.3%）。
```

- [ ] **Step 3: 用 Step 1 讀到的實際數字取代報告裡所有 `[填入]`／`[由 ... 填入]`／`[依實際數字...]` 標記**

打開剛建立的 `AI_fingering/expressive_decode_report.md`，逐一比對 `outputs_bilstm_expressive/` 底下三個 CSV 的實際內容，把所有方括號佔位文字換成真實數字與依數字寫成的討論文字。完成後檔案裡不應再有任何方括號標記。

- [ ] **Step 4: Commit 報告與先前未追蹤的 VGMIDI 驗證基礎設施**

`midi_expression_features.py` was already committed in Task 1 (it's a direct
import dependency of `expressive_pipeline.py`). This step commits the
remaining untracked VGMIDI validation evidence — `vgmidi_benchmark.py`,
`vgmidi_data/`, `vgmidi_benchmark_results.csv` — which the report cites but
no code imports:

```bash
git add AI_fingering/expressive_decode_report.md AI_fingering/vgmidi_benchmark.py AI_fingering/vgmidi_data AI_fingering/vgmidi_benchmark_results.csv
git commit -m "Add integrated research narrative report; commit VGMIDI validation infra

Combines three previously-siloed findings into one narrative: the Viterbi
DP engineering improvement in pianoplayer/hand.py, the new arousal-
conditioned decode experiment, and the VGMIDI validation results (arousal
signal real, valence signal absent even with known key). Also commits the
remaining VGMIDI benchmark infrastructure that was previously sitting
untracked, so the arousal/valence findings are reproducible and
version-controlled."
```

---

## Self-Review Notes

- **Spec 涵蓋度**：第 3.1 節（局部 arousal）→ Task 1；第 3.1 節（表情感知解碼）→ Task 2；第 3.2 節（比較腳本）→ Task 3；第 3.3 節（整合報告）與第 4 節（commit 既有未追蹤檔案）→ Task 4；第 1 節 Viterbi DP 敘事 → Task 4 Step 2 的報告第 1 節。全部覆蓋。
- **型別一致性**：`compute_local_arousal_for_piece`（Task 1）與 `_arousal_arrays`（Task 3）的呼叫方式一致（`file_path: str, hand_channel: int` → `np.ndarray`）；`viterbi_hybrid_decode_expressive`（Task 2）的簽名在 Task 3 的 `decode_fn`/`expressive_decode` 呼叫處完全對齊（`emission_probs, events, local_arousal, *, hand_side, decode_config, arousal_sensitivity, transition_log_prior`）。
- **未修改既有檔案**：四個任務都只 `git add` 新檔案；`pianoplayer/hand.py`、`tests/test_hand_regression.py` 現有的未 commit 異動不在本計畫的 commit 範圍內，留給使用者自行決定是否另外處理。

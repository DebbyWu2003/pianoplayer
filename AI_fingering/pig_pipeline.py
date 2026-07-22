"""PIG 指法資料管線：特徵工程、PianoPlayer 約束、Viterbi 混合解碼與評估指標。"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

# pianoplayer 套件位於本檔案的上一層目錄（repo 根目錄），不是透過 pip 安裝，
# 需要手動把它加進 sys.path 才能 import（見 run_pianoplayer_reference_fingering）。
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# PianoPlayer 手掌大小預設（與 pianoplayer.hand.Hand 一致）
HAND_SIZE_FACTORS: dict[str, float] = {
    "XXS": 0.33,
    "XS": 0.46,
    "S": 0.64,
    "M": 0.82,
    "L": 1.0,
    "XL": 1.1,
    "XXL": 1.2,
}

# PIG 檔案的 duration 為秒；PianoPlayer skip() 閾值以較大單位設計，需縮放
PIG_DURATION_SCALE = 8.0

NUM_FEATURES = 10
FEATURE_NAMES = (
    "pitch_norm",
    "interval",
    "ioi_log",
    "is_black",
    "duration_log",
    "key_x_norm",
    "is_chord",
    "chord_nr_norm",
    "n_in_chord_norm",
    "onset_vel_norm",
)

# 輔助特徵版本：在 NUM_FEATURES 之外，外加 PianoPlayer 自己算出的建議指法
# （5 維 one-hot）與移動/施力成本（1 維，log1p 正規化）。見
# build_note_features_with_pp_aux / run_pianoplayer_reference_fingering。
NUM_FEATURES_PP_AUX = NUM_FEATURES + 6
FEATURE_NAMES_PP_AUX = FEATURE_NAMES + (
    "pp_finger_1",
    "pp_finger_2",
    "pp_finger_3",
    "pp_finger_4",
    "pp_finger_5",
    "pp_cost_log",
)

CHORD_STRETCH_THRESHOLDS: dict[tuple[int, int], int] = {
    (3, 4): 5,
    (4, 5): 5,
    (2, 3): 6,
    (2, 4): 7,
    (3, 5): 8,
    (2, 5): 11,
    (1, 2): 12,
    (1, 3): 14,
    (1, 4): 16,
}

NEG_INF = -1.0e15

# 指法轉移先驗的移動方向分桶數（見 direction_bucket）
N_DIRECTION_BUCKETS = 4


class RuleSeverity(IntEnum):
    """轉移規則嚴重度：NONE < SOFT < HARD。"""

    NONE = 0
    SOFT = 1
    HARD = 2


@dataclass(frozen=True)
class HybridDecodeConfig:
    """混合 Viterbi 解碼設定。

    tiered（預設）：
      - HARD 規則：完全禁止（log 分數 = −∞）
      - SOFT 規則：施加 soft_log_penalty（預設 -2.5，比舊版 -8 溫和）

  legacy_soft：所有違規規則皆施加 soft_log_penalty（舊版行為）
    legacy_hard：所有違規規則皆完全禁止

    transition_weight：疊加資料驅動指法轉移先驗（見 build_transition_prior）的權重，
    0 表示不使用。先驗學習訓練資料裡真實的指法轉移統計，用來補足純物理規則抓不到、
    但標註者實際會用的指法選擇模式。
    """

    hand_size: str = "M"
    soft_log_penalty: float = -2.5
    constraint_mode: Literal["tiered", "legacy_soft", "legacy_hard"] = "tiered"
    apply_soft_rules: bool = True
    transition_weight: float = 0.0

    def resolve_penalty(self, severity: RuleSeverity) -> float:
        if severity == RuleSeverity.NONE:
            return 0.0
        if self.constraint_mode == "legacy_hard":
            return NEG_INF
        if self.constraint_mode == "legacy_soft":
            return self.soft_log_penalty
        # tiered
        if severity == RuleSeverity.HARD:
            return NEG_INF
        if severity == RuleSeverity.SOFT:
            return self.soft_log_penalty if self.apply_soft_rules else 0.0
        return 0.0


@dataclass(frozen=True)
class NoteEvent:
    """單音事件（供 Viterbi 轉移約束使用）。"""

    midi: int
    onset: float
    duration: float
    is_black: bool
    key_x: float
    is_chord: bool
    chord_id: int
    chord_nr: int
    n_in_chord: int


@dataclass
class PieceData:
    """單首曲、單手的訓練／評估資料。"""

    file_path: str
    piece_id: int
    X: np.ndarray
    y: np.ndarray
    events: list[NoteEvent]


def is_black_key(midi_note: int | float) -> int:
    return 1 if (int(midi_note) % 12) in (1, 3, 6, 8, 10) else 0


def note_to_midi(note_str: str) -> int:
    if pd.isna(note_str):
        return 0
    pitch_map = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    match = re.match(r"([A-G])([#b]*)(-?\d+)", str(note_str))
    if not match:
        return 0
    note_name, accidentals, octave = match.groups()
    midi = pitch_map[note_name] + accidentals.count("#") - accidentals.count("b")
    midi += (int(octave) + 1) * 12
    return midi


def keypos_midi(midi: int) -> float:
    """鍵盤水平位置（cm），與 pianoplayer.models.keypos_midi 相同。"""
    keybsize = 16.5
    k = keybsize / 7.0
    step = (midi % 12) * k
    return keybsize * (midi // 12) + step


def hand_size_factor(size: str) -> float:
    return HAND_SIZE_FACTORS.get(size.upper(), HAND_SIZE_FACTORS["M"])


def pig_duration_for_rules(duration_sec: float) -> float:
    """將 PIG 秒數映射到 PianoPlayer skip() 預期的 duration 尺度。"""
    return max(0.0, duration_sec) * PIG_DURATION_SCALE


def parse_pig_txt(file_path: str) -> pd.DataFrame | None:
    column_names = [
        "note_id",
        "onset_time",
        "offset_time",
        "spelled_pitch",
        "onset_vel",
        "offset_vel",
        "channel",
        "finger_number",
    ]
    try:
        df = pd.read_csv(
            file_path,
            sep=r"\s+",
            names=column_names,
            comment="//",
            engine="python",
        )
        df["finger_number"] = df["finger_number"].astype(str).apply(lambda x: x.split("_")[0])
        df = df[df["finger_number"].apply(lambda x: x.lstrip("-").isdigit())]
        df["finger_number"] = df["finger_number"].astype(int)
        df["temp_midi"] = df["spelled_pitch"].apply(note_to_midi)
        df = df.sort_values(by=["onset_time", "temp_midi"]).reset_index(drop=True)
        return df
    except Exception as exc:
        print(f"解析錯誤 {file_path}: {exc}")
        return None


def piece_id_from_path(file_path: str) -> int:
    import os

    name = os.path.basename(file_path)
    return int(name.split("-")[0])


def _annotate_chords(df_hand: pd.DataFrame) -> pd.DataFrame:
    df = df_hand.copy()
    df["duration"] = (df["offset_time"] - df["onset_time"]).clip(lower=0.0)
    df["is_black"] = df["temp_midi"].apply(is_black_key)
    df["key_x"] = df["temp_midi"].apply(keypos_midi)

    chord_id = 0
    chord_ids: list[int] = []
    chord_nrs: list[int] = []
    n_in_chords: list[int] = []
    is_chords: list[int] = []

    onset_groups = df.groupby("onset_time", sort=False)
    for _onset, group in onset_groups:
        size = len(group)
        if size == 1:
            chord_ids.append(-1)
            chord_nrs.append(0)
            n_in_chords.append(1)
            is_chords.append(0)
        else:
            for k in range(size):
                chord_ids.append(chord_id)
                chord_nrs.append(k)
                n_in_chords.append(size)
                is_chords.append(1)
            chord_id += 1

    df["chord_id"] = chord_ids
    df["chord_nr"] = chord_nrs
    df["n_in_chord"] = n_in_chords
    df["is_chord"] = is_chords
    return df


def _row_to_event(row: pd.Series) -> NoteEvent:
    return NoteEvent(
        midi=int(row["temp_midi"]),
        onset=float(row["onset_time"]),
        duration=float(row["duration"]),
        is_black=bool(row["is_black"]),
        key_x=float(row["key_x"]),
        is_chord=bool(row["is_chord"]),
        chord_id=int(row["chord_id"]),
        chord_nr=int(row["chord_nr"]),
        n_in_chord=int(row["n_in_chord"]),
    )


def transition_rule_severity(
    fa: int,
    fb: int,
    na: NoteEvent,
    nb: NoteEvent,
    hf: float,
    hand_side: Literal["right", "left"],
) -> RuleSeverity:
    """回傳轉移違規嚴重度。

    HARD（物理上極不合理，Viterbi 預設直接禁止）：
      - 非拇指交叉且違反旋律方向
      - 和弦內兩音使用同一指

    SOFT（鋼琴演奏中偶爾出現，PIG 標註常與之衝突，僅扣分）：
      - 短音同指換鍵
      - 拇指上行按黑鍵
      - 黑鍵快速拇指出鍵
      - 和弦內手指順序與手別慣例不符
      - 和弦內手指跨度超過手掌伸展閾值
    """
    xba = nb.key_x - na.key_x
    dur_a = pig_duration_for_rules(na.duration)

    if not na.is_chord and not nb.is_chord:
        if fa > 1 and fb > 1 and (fb - fa) * xba < 0:
            return RuleSeverity.HARD
        if fa == fb and xba and dur_a < 4:
            return RuleSeverity.SOFT
        if fa > 1 and fb == 1 and nb.is_black and xba > 0:
            return RuleSeverity.SOFT
        if fa == 1 and na.is_black and xba < 0 and fb > 1 and dur_a < 2:
            return RuleSeverity.SOFT
        return RuleSeverity.NONE

    if na.is_chord and nb.is_chord and na.chord_id == nb.chord_id:
        if fa == fb:
            return RuleSeverity.HARD

        axba = abs(xba) * hf / 0.8
        if fa < fb and hand_side == "left":
            return RuleSeverity.SOFT
        if fa > fb and hand_side == "right":
            return RuleSeverity.SOFT

        pair = (min(fa, fb), max(fa, fb))
        threshold = CHORD_STRETCH_THRESHOLDS.get(pair)
        if threshold is not None and axba > threshold:
            return RuleSeverity.SOFT

    return RuleSeverity.NONE


def transition_skip(
    fa: int,
    fb: int,
    na: NoteEvent,
    nb: NoteEvent,
    hf: float,
    hand_side: Literal["right", "left"],
) -> bool:
    """任一層級違規即回傳 True（向後相容）。"""
    return transition_rule_severity(fa, fb, na, nb, hf, hand_side) != RuleSeverity.NONE


def direction_bucket(na: NoteEvent, nb: NoteEvent) -> int:
    """將相鄰音的移動方向分桶：0=同和弦、1=鍵盤左移、2=同位置、3=鍵盤右移。"""
    if na.is_chord and nb.is_chord and na.chord_id == nb.chord_id:
        return 0
    xba = nb.key_x - na.key_x
    if xba > 0:
        return 3
    if xba < 0:
        return 1
    return 2


def build_transition_prior(pieces: list[PieceData], *, laplace: float = 1.0) -> np.ndarray:
    """從標註資料估計 P(下一指 | 上一指, 移動方向) 的 log 機率表，形狀 (4, 5, 5)。

    這是「資料驅動」的指法轉移先驗，直接反映訓練曲目裡標註者實際怎麼換指，
    可與 transition_rule_severity 的物理規則互補：物理規則負責否決明顯不合理的
    轉移，此先驗負責在物理上都合理的候選中，把機率推向標註者慣用的選擇。
    """
    counts = np.full((N_DIRECTION_BUCKETS, 5, 5), laplace, dtype=np.float64)
    for piece in pieces:
        events = piece.events
        labels = piece.y
        for t in range(1, len(events)):
            bucket = direction_bucket(events[t - 1], events[t])
            counts[bucket, int(labels[t - 1]), int(labels[t])] += 1.0
    probs = counts / counts.sum(axis=2, keepdims=True)
    return np.log(probs)


def build_note_features(df_hand: pd.DataFrame) -> np.ndarray:
    """為每個音建立 NUM_FEATURES 維特徵。"""
    midis = df_hand["temp_midi"].values.astype(np.float32)
    pitches = (midis - 60.0) / 12.0
    intervals = np.diff(midis, prepend=midis[0]) / 12.0

    onsets = df_hand["onset_time"].values.astype(np.float32)
    ioi = np.log1p(np.diff(onsets, prepend=onsets[0]))

    black_keys = df_hand["is_black"].values.astype(np.float32)
    duration_log = np.log1p(df_hand["duration"].values.astype(np.float32))
    key_x_norm = df_hand["key_x"].values.astype(np.float32) / 200.0
    is_chord = df_hand["is_chord"].values.astype(np.float32)
    chord_nr_norm = np.where(
        df_hand["n_in_chord"].values > 1,
        df_hand["chord_nr"].values / np.maximum(df_hand["n_in_chord"].values - 1, 1),
        0.0,
    ).astype(np.float32)
    n_in_chord_norm = df_hand["n_in_chord"].values.astype(np.float32) / 5.0
    onset_vel_norm = df_hand["onset_vel"].values.astype(np.float32) / 127.0

    return np.stack(
        [
            pitches,
            intervals,
            ioi,
            black_keys,
            duration_log,
            key_x_norm,
            is_chord,
            chord_nr_norm,
            n_in_chord_norm,
            onset_vel_norm,
        ],
        axis=1,
    ).astype(np.float32)


def run_pianoplayer_reference_fingering(
    df_hand: pd.DataFrame, hand_side: str, hand_size: str = "M"
) -> pd.DataFrame:
    """對一手的音符 df（需已先跑過 _annotate_chords）執行 PianoPlayer 原始演算法。

    回傳附加 pp_finger（1-5，PianoPlayer 自己算出的指法）與 pp_cost（float，
    PianoPlayer 估計的移動/施力成本）兩欄的新 df。

    fingering 固定從 0 開始建構，PianoPlayer 完全靠自己的搜尋演算法決定，不會讀到
    任何既有標註：Hand.generate()（hand.py 的 preset_finger）判斷是否沿用既有指法，
    只看 INote.fingering 本身是否已經是 1-5，跟 is_anchor 欄位無關，所以這裡從頭
    建一份全新的 INote，不能從任何帶指法的來源複製再清欄位。
    """
    from pianoplayer.hand import Hand
    from pianoplayer.models import INote

    df = df_hand.reset_index(drop=True)
    noteseq = [
        INote(
            pitch=int(row.temp_midi),
            time=float(row.onset_time),
            duration=float(row.duration),
            isBlack=bool(row.is_black),
            x=float(row.key_x),
            isChord=bool(row.is_chord),
            chordID=int(row.chord_id),
            chordnr=int(row.chord_nr),
            NinChord=int(row.n_in_chord),
            fingering=0,
            is_anchor=False,
        )
        for row in df.itertuples()
    ]

    if len(noteseq) >= 2:
        hand = Hand(noteseq, side=hand_side, size=hand_size)
        hand.generate()

    df = df.copy()
    df["pp_finger"] = [int(n.fingering) for n in noteseq]
    df["pp_cost"] = [float(n.cost) for n in noteseq]
    return df


def _pp_aux_columns_to_features(df_aux: pd.DataFrame) -> np.ndarray:
    """把 pp_finger/pp_cost 兩欄轉成 6 維特徵（5 維 one-hot + 1 維 log 成本）。"""
    pp_finger = df_aux["pp_finger"].values.astype(np.int64)
    finger_onehot = np.zeros((len(df_aux), 5), dtype=np.float32)
    valid = (pp_finger >= 1) & (pp_finger <= 5)
    finger_onehot[np.where(valid)[0], pp_finger[valid] - 1] = 1.0

    pp_cost_log = np.log1p(np.maximum(df_aux["pp_cost"].values.astype(np.float32), 0.0)).astype(np.float32)

    return np.hstack([finger_onehot, pp_cost_log.reshape(-1, 1)]).astype(np.float32)


def build_note_features_with_pp_aux(
    df_hand: pd.DataFrame, hand_side: str, hand_size: str = "M"
) -> np.ndarray:
    """在 NUM_FEATURES 維特徵之外，外加 PianoPlayer 建議指法/成本，共 NUM_FEATURES_PP_AUX 維。"""
    base = build_note_features(df_hand)
    df_aux = run_pianoplayer_reference_fingering(df_hand, hand_side, hand_size)
    return np.hstack([base, _pp_aux_columns_to_features(df_aux)]).astype(np.float32)


_PP_AUX_CACHE_DIR = os.path.join(_REPO_ROOT, "AI_fingering", "pp_aux_cache")


def _cached_pianoplayer_reference_fingering(
    df_hand: pd.DataFrame, piece_id: int, hand_channel: int, hand_side: str, hand_size: str = "M"
) -> pd.DataFrame:
    """跟 run_pianoplayer_reference_fingering 相同，但用磁碟快取（key: piece_id+hand_channel）
    避免每次重跑訓練腳本（調參、除錯）都要重新等 PianoPlayer 算一次全部曲子。"""
    cache_path = os.path.join(_PP_AUX_CACHE_DIR, f"{piece_id}_{hand_channel}.npz")
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        if len(cached["pp_finger"]) == len(df_hand):
            df = df_hand.copy()
            df["pp_finger"] = cached["pp_finger"]
            df["pp_cost"] = cached["pp_cost"]
            return df

    df_aux = run_pianoplayer_reference_fingering(df_hand, hand_side, hand_size)
    os.makedirs(_PP_AUX_CACHE_DIR, exist_ok=True)
    np.savez(
        cache_path,
        pp_finger=df_aux["pp_finger"].values.astype(np.int64),
        pp_cost=df_aux["pp_cost"].values.astype(np.float32),
    )
    return df_aux


def build_piece_data(
    file_path: str,
    hand_channel: int,
    window_radius: int = 7,
) -> PieceData | None:
    df = parse_pig_txt(file_path)
    if df is None:
        return None

    df_hand = df[df["channel"] == hand_channel].copy()
    if len(df_hand) <= window_radius * 2:
        return None

    df_hand = _annotate_chords(df_hand)
    features = build_note_features(df_hand)
    labels = df_hand["finger_number"].abs().values - 1
    valid_mask = (labels >= 0) & (labels <= 4)
    if not valid_mask.all():
        features = features[valid_mask]
        df_hand = df_hand.loc[valid_mask].reset_index(drop=True)
        labels = labels[valid_mask]

    events = [_row_to_event(row) for _, row in df_hand.iterrows()]

    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    pred_events: list[NoteEvent] = []

    for i in range(window_radius, len(features) - window_radius):
        window = features[i - window_radius : i + window_radius + 1]
        all_x.append(window)
        all_y.append(int(labels[i]))
        pred_events.append(events[i])

    if not all_x:
        return None

    return PieceData(
        file_path=file_path,
        piece_id=piece_id_from_path(file_path),
        X=np.array(all_x, dtype=np.float32),
        y=np.array(all_y, dtype=np.int64),
        events=pred_events,
    )


def collect_pieces(
    file_list: list[str],
    hand_channel: int,
    window_radius: int = 7,
) -> list[PieceData]:
    pieces: list[PieceData] = []
    for file_path in file_list:
        piece = build_piece_data(file_path, hand_channel, window_radius=window_radius)
        if piece is not None:
            pieces.append(piece)
    return pieces


def stack_pieces(pieces: list[PieceData]) -> tuple[np.ndarray, np.ndarray]:
    if not pieces:
        return np.empty((0, 0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return (
        np.concatenate([p.X for p in pieces], axis=0),
        np.concatenate([p.y for p in pieces], axis=0),
    )


def build_piece_sequence(
    file_path: str, hand_channel: int, include_pp_aux: bool = False
) -> PieceData | None:
    """建立單首曲、單手的『全曲序列』資料（不做滑動視窗）。

    與 build_piece_data 不同：X 形狀為 (T, NUM_FEATURES)，T 為該手全曲音符數，
    供全序列 BiLSTM（可變長度輸入 + Masking）使用，讓模型看得到整首曲子的上下文，
    而非固定窗口。也因此不會像窗口式做法丟掉每首曲子開頭/結尾各 window_radius 個音符。

    include_pp_aux=True 時額外附加 PianoPlayer 自己算出的建議指法/成本
    （見 build_note_features_with_pp_aux），X 形狀變成 (T, NUM_FEATURES_PP_AUX)，
    並用磁碟快取（pp_aux_cache/）避免每次重跑都要重新呼叫 PianoPlayer 的組合搜尋。
    預設 False，行為對既有呼叫端完全不變。
    """
    df = parse_pig_txt(file_path)
    if df is None:
        return None

    df_hand = df[df["channel"] == hand_channel].copy()
    if len(df_hand) < 2:
        return None

    df_hand = _annotate_chords(df_hand)
    if include_pp_aux:
        hand_side = "right" if hand_channel == 0 else "left"
        piece_id = piece_id_from_path(file_path)
        df_aux = _cached_pianoplayer_reference_fingering(df_hand, piece_id, hand_channel, hand_side)
        features = np.hstack(
            [build_note_features(df_hand), _pp_aux_columns_to_features(df_aux)]
        ).astype(np.float32)
    else:
        features = build_note_features(df_hand)
    labels = df_hand["finger_number"].abs().values - 1
    valid_mask = (labels >= 0) & (labels <= 4)
    if not valid_mask.all():
        features = features[valid_mask]
        df_hand = df_hand.loc[valid_mask].reset_index(drop=True)
        labels = labels[valid_mask]

    if len(features) < 2:
        return None

    events = [_row_to_event(row) for _, row in df_hand.iterrows()]

    return PieceData(
        file_path=file_path,
        piece_id=piece_id_from_path(file_path),
        X=features.astype(np.float32),
        y=labels.astype(np.int64),
        events=events,
    )


def collect_piece_sequences(
    file_list: list[str], hand_channel: int, include_pp_aux: bool = False
) -> list[PieceData]:
    pieces: list[PieceData] = []
    for file_path in file_list:
        piece = build_piece_sequence(file_path, hand_channel, include_pp_aux=include_pp_aux)
        if piece is not None:
            pieces.append(piece)
    return pieces


def split_train_val_by_piece(
    file_list: list[str],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """依曲目 ID 切分 train/val，避免同一首曲子洩漏。"""
    piece_to_files: dict[int, list[str]] = {}
    for file_path in file_list:
        piece_id = piece_id_from_path(file_path)
        piece_to_files.setdefault(piece_id, []).append(file_path)

    piece_ids = sorted(piece_to_files)
    rng = np.random.default_rng(seed)
    rng.shuffle(piece_ids)

    n_val = max(1, int(round(len(piece_ids) * val_ratio)))
    val_ids = set(piece_ids[:n_val])

    train_files: list[str] = []
    val_files: list[str] = []
    for piece_id, paths in piece_to_files.items():
        if piece_id in val_ids:
            val_files.extend(paths)
        else:
            train_files.extend(paths)
    return train_files, val_files


def _build_decode_config(
    *,
    hand_size: str = "M",
    constraint_mode: Literal["tiered", "legacy_soft", "legacy_hard", "soft", "hard"] = "tiered",
    rule_log_penalty: float | None = None,
    soft_log_penalty: float | None = None,
    apply_soft_rules: bool = True,
    decode_config: HybridDecodeConfig | None = None,
) -> HybridDecodeConfig:
    """合併新舊 API 參數為 HybridDecodeConfig。"""
    if decode_config is not None:
        return decode_config

    # 向後相容 bilstm_new.py 的 constraint_mode="soft"/"hard"
    mode = constraint_mode
    if mode == "soft":
        mode = "legacy_soft"
    elif mode == "hard":
        mode = "legacy_hard"

    penalty = -2.5 if soft_log_penalty is None else soft_log_penalty
    if rule_log_penalty is not None:
        penalty = rule_log_penalty

    return HybridDecodeConfig(
        hand_size=hand_size,
        soft_log_penalty=penalty,
        constraint_mode=mode,  # type: ignore[arg-type]
        apply_soft_rules=apply_soft_rules,
    )


def viterbi_hybrid_decode(
    emission_probs: np.ndarray,
    events: list[NoteEvent],
    *,
    hand_side: Literal["right", "left"],
    hand_size: str = "M",
    constraint_mode: Literal["tiered", "legacy_soft", "legacy_hard", "soft", "hard"] = "tiered",
    rule_log_penalty: float | None = None,
    soft_log_penalty: float | None = None,
    apply_soft_rules: bool = True,
    decode_config: HybridDecodeConfig | None = None,
    transition_log_prior: np.ndarray | None = None,
) -> np.ndarray:
    """BiLSTM 機率 + PianoPlayer 轉移約束（+ 可選的資料驅動轉移先驗）的 Viterbi 解碼。

    emission_probs: (T, 5) softmax 機率
    回傳: (T,) 指法標籤 0..4

    預設使用 tiered 模式：僅 HARD 規則完全禁止，SOFT 規則施加 soft_log_penalty（-2.5）。
    若提供 transition_log_prior（見 build_transition_prior）且 decode_config.transition_weight
    不為 0，會依該權重疊加資料驅動的指法轉移 log 機率；HARD 規則仍優先完全禁止，不受先驗影響。
    """
    if len(events) == 0:
        return np.empty((0,), dtype=np.int64)
    if len(events) == 1:
        return np.array([int(np.argmax(emission_probs[0]))], dtype=np.int64)

    config = _build_decode_config(
        hand_size=hand_size,
        constraint_mode=constraint_mode,
        rule_log_penalty=rule_log_penalty,
        soft_log_penalty=soft_log_penalty,
        apply_soft_rules=apply_soft_rules,
        decode_config=decode_config,
    )
    hf = hand_size_factor(config.hand_size)
    log_emit = np.log(np.clip(emission_probs, 1e-9, 1.0))
    n_states = 5
    use_prior = transition_log_prior is not None and config.transition_weight != 0.0

    dp = log_emit[0].copy()
    back = np.zeros((len(events), n_states), dtype=np.int64)

    for t in range(1, len(events)):
        new_dp = np.full(n_states, NEG_INF, dtype=np.float64)
        na = events[t - 1]
        nb = events[t]
        bucket = direction_bucket(na, nb) if use_prior else 0
        for fb in range(n_states):
            best_score = NEG_INF
            best_fa = 0
            for fa in range(n_states):
                severity = transition_rule_severity(fa + 1, fb + 1, na, nb, hf, hand_side)
                penalty = config.resolve_penalty(severity)
                if penalty <= NEG_INF / 2:
                    score = NEG_INF
                else:
                    score = dp[fa] + penalty + log_emit[t, fb]
                    if use_prior:
                        score += config.transition_weight * transition_log_prior[bucket, fa, fb]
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


def count_constraint_violations(
    fingering: np.ndarray,
    events: list[NoteEvent],
    *,
    hand_side: Literal["right", "left"],
    hand_size: str = "M",
    severity: Literal["any", "hard", "soft"] = "any",
) -> int:
    if len(fingering) < 2:
        return 0
    hf = hand_size_factor(hand_size)
    violations = 0
    for t in range(1, len(fingering)):
        fa = int(fingering[t - 1]) + 1
        fb = int(fingering[t]) + 1
        sev = transition_rule_severity(fa, fb, events[t - 1], events[t], hf, hand_side)
        if severity == "any" and sev != RuleSeverity.NONE:
            violations += 1
        elif severity == "hard" and sev == RuleSeverity.HARD:
            violations += 1
        elif severity == "soft" and sev == RuleSeverity.SOFT:
            violations += 1
    return violations


def general_match_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """PIG General Match（單一標註者時等同逐音準確率）。"""
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def tolerance_match_rate(y_true: np.ndarray, y_pred: np.ndarray, tolerance: int = 1) -> float:
    """允許 ±tolerance 指的寬鬆吻合率。"""
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.abs(y_true - y_pred) <= tolerance))


def highest_match_rate(y_true_variants: list[np.ndarray], y_pred: np.ndarray) -> float:
    """多個標註者版本中，跟預測最接近的那個的 GM（PIG 文獻稱 highest-M）。

    GM 只跟單一標註者比對，但指法選擇本身有多種合理解法；當同一首曲子有多個人工
    標註版本時，跟「最接近的那一個」比對更能反映模型是否選到一個合理答案，而不是
    被單一標註者的個人習慣懲罰。y_true_variants 裡每條陣列都必須跟 y_pred 等長、
    位置對齊（見 collect_multi_annotator_pieces）。
    """
    if not y_true_variants or len(y_pred) == 0:
        return 0.0
    return max(general_match_rate(y_true, y_pred) for y_true in y_true_variants)


def inter_annotator_agreement(y_true_variants: list[np.ndarray]) -> float:
    """同一首曲子所有標註者兩兩之間的 GM，取平均，當作人類彼此的一致率上限參考。

    只有 1 個標註者版本時回傳 NaN（無法計算兩兩一致率）。
    """
    if len(y_true_variants) < 2:
        return float("nan")
    scores = [
        general_match_rate(y_true_variants[i], y_true_variants[j])
        for i in range(len(y_true_variants))
        for j in range(i + 1, len(y_true_variants))
    ]
    return float(np.mean(scores))


def collect_multi_annotator_pieces(
    piece_files: list[str], hand_channel: int
) -> tuple[PieceData, list[np.ndarray]] | None:
    """給同一首曲子的多個標註者檔案路徑，回傳 (canonical PieceData, 各標註者的 y 陣列 list)。

    canonical PieceData 的 X/events 固定用檔名排序最前面（通常是標註者編號最小）的檔案，
    維持「一首曲子一個預測」的標準評估設定，不會因為每個標註者各自的 MIDI 演奏擷取
    （onset_vel/duration 略有差異）而讓同一首曲子產生多個略微不同的預測。

    只保留「所有標註者版本都有效」（finger_number 對應到 1-5）的音符位置，確保跨標註者
    的 y 陣列長度、順序完全對齊。若音高序列彼此不一致（理論上不應該，因為同一首曲子的
    不同標註者標的是同一份樂譜），跳過該曲子並印警告，回傳 None。
    """
    if not piece_files:
        return None

    sorted_files = sorted(piece_files)
    dfs: list[pd.DataFrame] = []
    for file_path in sorted_files:
        df = parse_pig_txt(file_path)
        if df is None:
            continue
        df_hand = df[df["channel"] == hand_channel].reset_index(drop=True)
        if len(df_hand) < 2:
            continue
        dfs.append(_annotate_chords(df_hand))

    if len(dfs) < 1:
        return None

    pitch_seqs = [tuple(df["temp_midi"].tolist()) for df in dfs]
    if len(set(pitch_seqs)) != 1:
        print(f"警告: {sorted_files} 的音高序列不一致，跳過此曲的多標註者評估。")
        return None

    n_notes = len(dfs[0])
    valid_masks = [
        ((df["finger_number"].abs().values - 1 >= 0) & (df["finger_number"].abs().values - 1 <= 4))
        for df in dfs
    ]
    common_mask = np.ones(n_notes, dtype=bool)
    for mask in valid_masks:
        common_mask &= mask

    if common_mask.sum() < 2:
        return None

    canonical_df = dfs[0].loc[common_mask].reset_index(drop=True)
    features = build_note_features(canonical_df)
    events = [_row_to_event(row) for _, row in canonical_df.iterrows()]

    canonical_piece = PieceData(
        file_path=sorted_files[0],
        piece_id=piece_id_from_path(sorted_files[0]),
        X=features.astype(np.float32),
        y=(canonical_df["finger_number"].abs().values - 1).astype(np.int64),
        events=events,
    )

    y_variants = [
        (df.loc[common_mask, "finger_number"].abs().values - 1).astype(np.int64) for df in dfs
    ]

    return canonical_piece, y_variants


def recommend_decode_config(
    model,
    pieces: list[PieceData],
    *,
    hand_side: Literal["right", "left"],
    hand_size: str = "M",
    transition_log_prior: np.ndarray | None = None,
    soft_penalties: tuple[float, ...] = (0.0, -1.0, -1.5, -2.0, -2.5, -3.0, -4.0),
    transition_weights: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
    batch_size: int = 256,
    predict_fn: Callable[[Any, PieceData], np.ndarray] | None = None,
) -> tuple[HybridDecodeConfig, pd.DataFrame]:
    """在驗證集上聯合搜尋 soft_log_penalty 與 transition_weight。

    以驗證集 GM 最大化為主要準則（違規數僅作平手時的次要準則），取代人工依作曲家
    寫死解碼策略的做法：策略完全由驗證集資料決定，不看任何測試集/作曲家資訊。

    為避免對每個 (soft_log_penalty, transition_weight) 組合重複呼叫模型，會先對每首
    驗證曲做一次前向推論並快取機率，之後每個組合只做純 numpy 的 Viterbi 解碼評分。

    predict_fn(model, piece) -> (T, 5) 機率陣列，預設假設 piece.X 已是模型可直接吃的批次
    （沿用窗口式模型的慣例）；全序列模型（單一序列、需自行補 batch 維度）應傳入自訂版本。
    """
    empty_config = HybridDecodeConfig(hand_size=hand_size, soft_log_penalty=-2.5)
    if not pieces:
        return empty_config, pd.DataFrame()

    if predict_fn is None:
        predict_fn = lambda m, p: m.predict(p.X, verbose=0, batch_size=batch_size)  # noqa: E731

    cached = [(predict_fn(model, p), p.events, p.y) for p in pieces]

    rows: list[dict[str, float | int]] = []
    best_row: dict[str, float | int] | None = None

    for sp in soft_penalties:
        for tw in transition_weights:
            config = HybridDecodeConfig(
                hand_size=hand_size,
                soft_log_penalty=sp,
                constraint_mode="tiered",
                apply_soft_rules=(sp != 0.0),
                transition_weight=tw,
            )
            prior = transition_log_prior if tw != 0.0 else None

            all_y: list[np.ndarray] = []
            all_pred: list[np.ndarray] = []
            violations = hard_violations = soft_violations = 0
            for probs, events, y in cached:
                pred = viterbi_hybrid_decode(
                    probs, events, hand_side=hand_side, decode_config=config, transition_log_prior=prior
                )
                all_y.append(y)
                all_pred.append(pred)
                violations += count_constraint_violations(pred, events, hand_side=hand_side, hand_size=hand_size)
                hard_violations += count_constraint_violations(
                    pred, events, hand_side=hand_side, hand_size=hand_size, severity="hard"
                )
                soft_violations += count_constraint_violations(
                    pred, events, hand_side=hand_side, hand_size=hand_size, severity="soft"
                )

            gm = general_match_rate(np.concatenate(all_y), np.concatenate(all_pred))
            row: dict[str, float | int] = {
                "soft_log_penalty": sp,
                "transition_weight": tw,
                "hybrid_gm": gm,
                "hybrid_violations": violations,
                "hybrid_hard_violations": hard_violations,
                "hybrid_soft_violations": soft_violations,
            }
            rows.append(row)
            if (
                best_row is None
                or gm > best_row["hybrid_gm"] + 1e-9
                or (gm > best_row["hybrid_gm"] - 1e-9 and violations < best_row["hybrid_violations"])
            ):
                best_row = row

    df = pd.DataFrame(rows)
    df["recommended"] = False
    assert best_row is not None
    idx = df[
        (df["soft_log_penalty"] == best_row["soft_log_penalty"])
        & (df["transition_weight"] == best_row["transition_weight"])
    ].index
    df.loc[idx, "recommended"] = True

    best_config = HybridDecodeConfig(
        hand_size=hand_size,
        soft_log_penalty=float(best_row["soft_log_penalty"]),
        constraint_mode="tiered",
        apply_soft_rules=(best_row["soft_log_penalty"] != 0.0),
        transition_weight=float(best_row["transition_weight"]),
    )
    return best_config, df


def recommend_penalty(
    model,
    pieces: list[PieceData],
    *,
    hand_side: Literal["right", "left"],
    hand_size: str = "M",
    constraint_mode: Literal["tiered", "legacy_soft"] = "tiered",
    penalties: tuple[float, ...] = (-1.0, -1.5, -2.0, -2.5, -3.0, -4.0, -5.0, -6.0, -8.0),
    min_gm_delta: float = -0.005,
    batch_size: int = 256,
) -> tuple[float, pd.DataFrame]:
    """向後相容包裝：僅搜尋 soft_log_penalty（transition_weight 固定為 0，不使用轉移先驗）。

    供舊版呼叫端（如 bilstm_to_transformer.py）使用；新程式請改用 recommend_decode_config。
    """
    del constraint_mode, min_gm_delta  # 舊參數已由 recommend_decode_config 的 GM 最大化準則取代
    config, df = recommend_decode_config(
        model,
        pieces,
        hand_side=hand_side,
        hand_size=hand_size,
        transition_log_prior=None,
        soft_penalties=penalties,
        transition_weights=(0.0,),
        batch_size=batch_size,
    )
    if df.empty:
        return -2.5, df
    return config.soft_log_penalty, df

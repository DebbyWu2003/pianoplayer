"""用訓練好的 BiLSTM + hybrid Viterbi 模型，為任意樂譜產生指法標註。

使用方式:
    python infer_fingering.py --input 我的樂譜.musicxml
    python infer_fingering.py --input 我的樂譜.mid --output 我的樂譜_指法.txt

輸入支援 pianoplayer 既有讀取器涵蓋的格式：.musicxml/.xml/.mxl/.mscz/.mscx/.mid/.midi/.txt（PIG）。
輸出預設為 MusicXML（樂譜輸入時）或 PIG .txt（MIDI/PIG 輸入時），可用 --output 指定。

若 checkpoints_bilstm_hybrid_only/ 底下還沒有 <hand>_decode_policy.json 與
<hand>_transition_prior.npy（例如你是用舊版 bilstm_hybrid_only.py 訓練、尚未存這兩個檔案），
本腳本會自動用已訓練好的模型對驗證集重新搜尋一次解碼參數（純推論，不需要重新訓練 BiLSTM），
並把結果存檔供下次直接載入。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pandas as pd
import tensorflow as tf

# pianoplayer 套件位於本檔案的上一層目錄（repo 根目錄），不是透過 pip 安裝，
# 需要手動把它加進 sys.path 才能 import。
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pianoplayer.core import load_note_sequences, write_annotated_output
from pianoplayer.models import AnnotateOptions, INote

from pig_pipeline import (
    HybridDecodeConfig,
    NoteEvent,
    PieceData,
    build_note_features,
    build_transition_prior,
    collect_piece_sequences,
    piece_id_from_path,
    recommend_decode_config,
    split_train_val_by_piece,
    viterbi_hybrid_decode,
)

CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints_bilstm_hybrid_only")
# 必須和 bilstm_hybrid_only.py 訓練時用的常數一致，否則重建的 train/val 切分會跟
# 訓練當下不同，重新搜尋出來的解碼參數也就不對應這個模型。
DATASET_FOLDER = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
TRAIN_IDS = set(range(31, 151))
HAND_SIZE = "M"
VAL_RATIO = 0.15
VAL_SEED = 42
# 真實樂譜通常沒有逐音力度資訊，訓練時用的是 PIG 資料集標註的實際力度；
# 這裡用固定值頂替，代表這一維特徵在推論時是常數，對其餘特徵沒有影響。
DEFAULT_ONSET_VEL = 64.0

HAND_MAP = {
    "RH": {"channel": 0, "side": "right"},
    "LH": {"channel": 1, "side": "left"},
}


@dataclass(frozen=True)
class DecodePolicy:
    soft_log_penalty: float
    apply_soft_rules: bool
    constraint_mode: Literal["tiered", "legacy_soft", "legacy_hard"]
    transition_weight: float

    def to_config(self) -> HybridDecodeConfig:
        return HybridDecodeConfig(
            hand_size=HAND_SIZE,
            soft_log_penalty=self.soft_log_penalty,
            constraint_mode=self.constraint_mode,
            apply_soft_rules=self.apply_soft_rules,
            transition_weight=self.transition_weight,
        )

    def label(self) -> str:
        parts = [f"p={self.soft_log_penalty}" if self.apply_soft_rules else "hard_only"]
        if self.transition_weight:
            parts.append(f"tw={self.transition_weight}")
        return f"hybrid({','.join(parts)})"


def _policy_path(hand_name: str) -> str:
    return os.path.join(CHECKPOINT_DIR, f"{hand_name.lower()}_decode_policy.json")


def _prior_path(hand_name: str) -> str:
    return os.path.join(CHECKPOINT_DIR, f"{hand_name.lower()}_transition_prior.npy")


def _model_path(hand_name: str) -> str:
    return os.path.join(CHECKPOINT_DIR, f"{hand_name.lower()}_bilstm_full.keras")


def _predict_piece_probs(model, piece: PieceData) -> np.ndarray:
    probs = model.predict(piece.X[np.newaxis, ...], verbose=0)[0]
    return probs[: len(piece.y)]


def save_decode_artifacts(hand_name: str, policy: DecodePolicy, transition_prior: np.ndarray) -> None:
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    with open(_policy_path(hand_name), "w", encoding="utf-8") as f:
        json.dump(
            {
                "soft_log_penalty": policy.soft_log_penalty,
                "apply_soft_rules": policy.apply_soft_rules,
                "constraint_mode": policy.constraint_mode,
                "transition_weight": policy.transition_weight,
            },
            f,
            indent=2,
        )
    np.save(_prior_path(hand_name), transition_prior)


def load_decode_policy(hand_name: str) -> DecodePolicy:
    with open(_policy_path(hand_name), "r", encoding="utf-8") as f:
        data = json.load(f)
    return DecodePolicy(
        soft_log_penalty=data["soft_log_penalty"],
        apply_soft_rules=data["apply_soft_rules"],
        constraint_mode=data["constraint_mode"],
        transition_weight=data["transition_weight"],
    )


def load_transition_prior(hand_name: str) -> np.ndarray:
    return np.load(_prior_path(hand_name))


def ensure_decode_artifacts(hand_name: str, hand_channel: int, model) -> None:
    """若尚未有解碼參數快取，用已訓練好的模型對驗證集重新搜尋一次（不重新訓練）並存檔。"""
    if os.path.exists(_policy_path(hand_name)) and os.path.exists(_prior_path(hand_name)):
        return

    print(f"[{hand_name}] 尚未有解碼參數快取，重建訓練/驗證切分並重新搜尋（不重新訓練模型）...")
    all_files = glob.glob(os.path.join(DATASET_FOLDER, "*_fingering.txt"))
    train_files_all = [fp for fp in all_files if piece_id_from_path(fp) in TRAIN_IDS]
    train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=VAL_SEED)

    train_pieces = collect_piece_sequences(train_files, hand_channel)
    val_pieces = collect_piece_sequences(val_files, hand_channel)

    hand_side = HAND_MAP[hand_name]["side"]
    transition_prior = build_transition_prior(train_pieces)
    best_config, _ = recommend_decode_config(
        model,
        val_pieces,
        hand_side=hand_side,
        hand_size=HAND_SIZE,
        transition_log_prior=transition_prior,
        predict_fn=_predict_piece_probs,
    )

    policy = DecodePolicy(
        soft_log_penalty=best_config.soft_log_penalty,
        apply_soft_rules=best_config.apply_soft_rules,
        constraint_mode=best_config.constraint_mode,
        transition_weight=best_config.transition_weight,
    )
    save_decode_artifacts(hand_name, policy, transition_prior)
    print(f"[{hand_name}] 已重建並存檔解碼參數: {policy.label()}")


def build_piece_from_noteseq(noteseq: list[INote]) -> tuple[PieceData, list[INote]] | tuple[None, None]:
    """把 pianoplayer 的 INote 序列轉成模型可推論的 PieceData（無標籤，y 為佔位用）。

    INote 的欄位定義跟訓練用的 pig_pipeline 特徵幾乎一一對應（pitch=midi、x=key_x、
    isBlack/isChord/chordID/chordnr/NinChord），沿用 build_note_features 保證正規化
    方式與訓練時完全一致，只有 onset_vel 用固定預設值頂替（見模組開頭說明）。
    """
    if len(noteseq) < 2:
        return None, None

    ordered = sorted(noteseq, key=lambda n: (n.time, n.pitch))

    df = pd.DataFrame(
        {
            "temp_midi": [float(n.pitch) for n in ordered],
            "onset_time": [float(n.time) for n in ordered],
            "duration": [max(0.0, float(n.duration)) for n in ordered],
            "is_black": [int(bool(n.isBlack)) for n in ordered],
            "key_x": [float(n.x) for n in ordered],
            "is_chord": [int(bool(n.isChord)) for n in ordered],
            "chord_id": [int(n.chordID) for n in ordered],
            "chord_nr": [int(n.chordnr) for n in ordered],
            "n_in_chord": [int(n.NinChord) if n.isChord else 1 for n in ordered],
            "onset_vel": [DEFAULT_ONSET_VEL for _ in ordered],
        }
    )

    features = build_note_features(df)
    events = [
        NoteEvent(
            midi=int(row.temp_midi),
            onset=float(row.onset_time),
            duration=float(row.duration),
            is_black=bool(row.is_black),
            key_x=float(row.key_x),
            is_chord=bool(row.is_chord),
            chord_id=int(row.chord_id),
            chord_nr=int(row.chord_nr),
            n_in_chord=int(row.n_in_chord),
        )
        for row in df.itertuples()
    ]

    piece = PieceData(
        file_path="<inference>",
        piece_id=-1,
        X=features.astype(np.float32),
        y=np.zeros(len(ordered), dtype=np.int64),
        events=events,
    )
    return piece, ordered


def annotate_hand_with_model(
    noteseq: list[INote],
    hand_side: str,
    model,
    policy: DecodePolicy,
    transition_prior: np.ndarray,
) -> int:
    """對一手的 note 序列跑推論 + hybrid 解碼，把結果直接寫回每個 INote.fingering。"""
    piece, ordered = build_piece_from_noteseq(noteseq)
    if piece is None:
        return 0

    probs = _predict_piece_probs(model, piece)
    pred = viterbi_hybrid_decode(
        probs,
        piece.events,
        hand_side=hand_side,
        decode_config=policy.to_config(),
        transition_log_prior=transition_prior,
    )

    for note, finger in zip(ordered, pred):
        note.fingering = int(finger) + 1

    return len(ordered)


def _default_output_path(input_path: str, has_score_info: bool) -> str:
    base = os.path.splitext(input_path)[0]
    return f"{base}_fingered.xml" if has_score_info else f"{base}_fingered.txt"


def run_inference(
    input_path: str,
    output_path: str | None,
    *,
    left_only: bool = False,
    right_only: bool = False,
    rpart: int = 0,
    lpart: int = 1,
    return_noteseqs: bool = False,
) -> str | tuple[str, list, list]:
    options = AnnotateOptions(
        filename=input_path,
        outputfile=output_path or "output.xml",
        rpart=rpart,
        lpart=lpart,
        left_only=left_only,
        right_only=right_only,
        quiet=True,
    )
    ns = options.to_namespace()
    ns._show_progress = False

    xmlfn, score_info, rh_noteseq, lh_noteseq = load_note_sequences(ns)
    resolved_output = output_path or _default_output_path(input_path, score_info is not None)
    ns.outputfile = resolved_output

    rh_wrapper = None
    lh_wrapper = None

    if not left_only and rh_noteseq:
        model = tf.keras.models.load_model(_model_path("RH"))
        ensure_decode_artifacts("RH", HAND_MAP["RH"]["channel"], model)
        policy = load_decode_policy("RH")
        prior = load_transition_prior("RH")
        n = annotate_hand_with_model(rh_noteseq, "right", model, policy, prior)
        print(f"右手：已產生 {n} 個音符的指法（策略：{policy.label()}）")
        rh_wrapper = SimpleNamespace(noteseq=rh_noteseq, lyrics=False)

    if not right_only and lh_noteseq:
        model = tf.keras.models.load_model(_model_path("LH"))
        ensure_decode_artifacts("LH", HAND_MAP["LH"]["channel"], model)
        policy = load_decode_policy("LH")
        prior = load_transition_prior("LH")
        n = annotate_hand_with_model(lh_noteseq, "left", model, policy, prior)
        print(f"左手：已產生 {n} 個音符的指法（策略：{policy.label()}）")
        lh_wrapper = SimpleNamespace(noteseq=lh_noteseq, lyrics=False)

    write_annotated_output(ns, score_info, rh_wrapper, lh_wrapper)
    if return_noteseqs:
        # 給需要「拿到跟寫進檔案裡完全一樣的指法」的呼叫端用（例如
        # transcribe_notes.py 要把這份指法存成固定的比對基準）——直接回傳
        # 寫檔前用的同一份 noteseq，保證跟輸出檔案內容一致，不用再重新
        # 解析輸出檔案一次。純加參數、預設 False，不影響既有呼叫端
        # （CLI 的 main() 跟這裡一樣只拿字串路徑）。
        return resolved_output, rh_noteseq, lh_noteseq
    return resolved_output


def main() -> None:
    parser = argparse.ArgumentParser(description="用訓練好的 BiLSTM + hybrid 模型為樂譜產生指法。")
    parser.add_argument("--input", required=True, help="輸入樂譜（.musicxml/.xml/.mxl/.mscz/.mid/.midi/.txt）")
    parser.add_argument("--output", default=None, help="輸出檔名，預設 <input>_fingered.xml（或 .txt）")
    parser.add_argument("--left-only", action="store_true", help="只標左手")
    parser.add_argument("--right-only", action="store_true", help="只標右手")
    parser.add_argument("--rpart", type=int, default=0, help="右手聲部 index（多聲部樂譜用）")
    parser.add_argument("--lpart", type=int, default=1, help="左手聲部 index（多聲部樂譜用）")
    args = parser.parse_args()

    output_path = run_inference(
        args.input,
        args.output,
        left_only=args.left_only,
        right_only=args.right_only,
        rpart=args.rpart,
        lpart=args.lpart,
    )
    print(f"完成，已輸出：{output_path}")


if __name__ == "__main__":
    main()

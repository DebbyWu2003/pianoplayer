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

FOLDER_PATH = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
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
AROUSAL_SENSITIVITIES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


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

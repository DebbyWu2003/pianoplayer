"""bilstm_new.py / bilstm_hybrid_only.py / bilstm_pp_aux.py 共用的模型、資料產生器、
解碼與評估工具。

三支訓練腳本原本各自複製一份幾乎相同的程式碼（模型結構、批次產生器、hybrid Viterbi
解碼、GM/違規評估、繪圖與存檔），這裡抽成單一模組，行為與搬移前逐行相同，純粹是
定義位置改變，不改變任何訓練/評估邏輯。各腳本仍保留自己專屬的部分（例如
print_policy_table 的文字、save_decode_artifacts 是否需要）。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Input, LayerNormalization, LSTM, Masking
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import Sequence

from pig_pipeline import (
    HybridDecodeConfig,
    PieceData,
    count_constraint_violations,
    general_match_rate,
    recommend_decode_config,
    tolerance_match_rate,
    viterbi_hybrid_decode,
)

DEFAULT_SOFT_LOG_PENALTY = -2.5


@dataclass(frozen=True)
class DecodePolicy:
    """單一手（RH/LH）的解碼策略。

    use_hybrid=True 時，soft_log_penalty 與 transition_weight 由驗證集聯合搜尋決定；
    是否要求 hybrid 明顯優於 raw 才採用、或固定採用 hybrid，由呼叫端腳本自己的主流程
    決定（見 bilstm_new.py 的 MIN_HYBRID_GM_MARGIN 比較邏輯 / bilstm_hybrid_only.py
    的固定採用邏輯），這裡只負責描述一組已經決定好的策略參數。
    """

    use_hybrid: bool = True
    soft_log_penalty: float = DEFAULT_SOFT_LOG_PENALTY
    apply_soft_rules: bool = True
    constraint_mode: Literal["tiered", "legacy_soft", "legacy_hard"] = "tiered"
    transition_weight: float = 0.0

    def label(self) -> str:
        if not self.use_hybrid:
            return "raw"
        parts = [f"p={self.soft_log_penalty}" if self.apply_soft_rules else "hard_only"]
        if self.transition_weight:
            parts.append(f"tw={self.transition_weight}")
        return f"hybrid({','.join(parts)})"


def build_full_sequence_bilstm(num_features: int) -> Sequential:
    """全序列 BiLSTM：可變長度輸入（整首曲子），取代固定窗口分類。

    窗口式模型每次預測只看得到窗口內的音符，指法之間的長距依賴（樂句規劃、
    換手位置等）完全看不到。這裡改成 Input(shape=(None, features)) + Masking，
    每個時間步都輸出該音的指法機率，讓網路能利用全曲上下文。
    BatchNormalization 會把 padding 的 0 向量也算進批次統計、汙染正規化統計量，
    這裡改用逐時間步獨立正規化的 LayerNormalization，對 padding 天然安全。
    """
    model = Sequential(
        [
            Input(shape=(None, num_features)),
            Masking(mask_value=0.0),
            Bidirectional(LSTM(128, return_sequences=True)),
            LayerNormalization(),
            Dropout(0.4),
            Bidirectional(LSTM(64, return_sequences=True)),
            LayerNormalization(),
            Dropout(0.4),
            Dense(128, activation="relu"),
            LayerNormalization(),
            Dropout(0.3),
            Dense(5, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class PieceBatchGenerator(Sequence):
    """依長度分桶、動態 padding 的曲目批次產生器。

    每批次曲子的長度差距小，padding 浪費少；label 與 sample_weight 皆補 0，
    padding 時間步的 sample_weight=0，訓練時不計入 loss/梯度（並與 Masking 雙重保險）。
    """

    def __init__(
        self,
        pieces: list[PieceData],
        batch_size: int,
        class_weight_map: dict[int, float],
        shuffle: bool = True,
    ) -> None:
        super().__init__()
        self.class_weight_map = class_weight_map
        self.shuffle = shuffle
        ordered = sorted(pieces, key=lambda p: len(p.y))
        self.batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
        self.order = list(range(len(self.batches)))
        if self.shuffle:
            import random

            random.shuffle(self.order)

    def __len__(self) -> int:
        return len(self.batches)

    def on_epoch_end(self) -> None:
        if self.shuffle:
            import random

            random.shuffle(self.order)

    def __getitem__(self, idx: int):
        batch = self.batches[self.order[idx]]
        max_len = max(len(p.y) for p in batch)
        num_features = batch[0].X.shape[-1]

        X = np.zeros((len(batch), max_len, num_features), dtype=np.float32)
        y = np.zeros((len(batch), max_len), dtype=np.int64)
        sample_weight = np.zeros((len(batch), max_len), dtype=np.float32)

        for i, piece in enumerate(batch):
            t = len(piece.y)
            X[i, :t] = piece.X
            y[i, :t] = piece.y
            sample_weight[i, :t] = [self.class_weight_map.get(int(label), 1.0) for label in piece.y]

        return X, y, sample_weight


def predict_piece_probs(model, piece: PieceData) -> np.ndarray:
    """對單一曲子做全序列推論，回傳 (T, 5) 機率（自動補/去掉 batch 維度）。"""
    probs = model.predict(piece.X[np.newaxis, ...], verbose=0)[0]
    return probs[: len(piece.y)]


def policy_to_config(policy: DecodePolicy, hand_size: str = "M") -> HybridDecodeConfig:
    return HybridDecodeConfig(
        hand_size=hand_size,
        soft_log_penalty=policy.soft_log_penalty,
        constraint_mode=policy.constraint_mode,
        apply_soft_rules=policy.apply_soft_rules,
        transition_weight=policy.transition_weight,
    )


def _decode_piece(
    probs,
    piece,
    hand_side: str,
    policy: DecodePolicy,
    transition_log_prior: np.ndarray | None = None,
    hand_size: str = "M",
) -> np.ndarray:
    if policy.use_hybrid:
        return viterbi_hybrid_decode(
            probs,
            piece.events,
            hand_side=hand_side,
            decode_config=policy_to_config(policy, hand_size=hand_size),
            transition_log_prior=transition_log_prior,
        )
    return np.argmax(probs, axis=1)


def tune_hand_decode_config(
    model, val_pieces, hand_side: str, transition_log_prior: np.ndarray | None, hand_size: str = "M"
):
    """在驗證集上聯合搜尋該手的 soft_log_penalty 與 transition_weight。"""
    if not val_pieces:
        return HybridDecodeConfig(hand_size=hand_size, soft_log_penalty=DEFAULT_SOFT_LOG_PENALTY), pd.DataFrame()
    return recommend_decode_config(
        model,
        val_pieces,
        hand_side=hand_side,
        hand_size=hand_size,
        transition_log_prior=transition_log_prior,
        predict_fn=predict_piece_probs,
    )


def predict_with_policy(
    model,
    pieces,
    hand_side: str,
    policy: DecodePolicy,
    transition_log_prior: np.ndarray | None = None,
    hand_size: str = "M",
) -> tuple[np.ndarray, np.ndarray]:
    """依策略解碼，回傳 (y_true, y_pred)。"""
    all_y: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    for piece in pieces:
        probs = predict_piece_probs(model, piece)
        all_y.append(piece.y)
        all_pred.append(_decode_piece(probs, piece, hand_side, policy, transition_log_prior, hand_size))

    if not all_y:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(all_y), np.concatenate(all_pred)


def evaluate_with_policy(
    model,
    pieces,
    hand_side: str,
    policy: DecodePolicy,
    transition_log_prior: np.ndarray | None = None,
    hand_size: str = "M",
) -> dict[str, float | int | str]:
    """評估單一策略的 GM、違規與 ±1 容忍率。"""
    if not pieces:
        return {
            "gm": 0.0,
            "tol1": 0.0,
            "violations": 0,
            "hard_violations": 0,
            "soft_violations": 0,
            "samples": 0,
            "strategy": policy.label(),
        }

    all_y: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    violations = hard_violations = soft_violations = 0

    for piece in pieces:
        probs = predict_piece_probs(model, piece)
        pred = _decode_piece(probs, piece, hand_side, policy, transition_log_prior, hand_size)
        all_y.append(piece.y)
        all_pred.append(pred)
        violations += count_constraint_violations(
            pred, piece.events, hand_side=hand_side, hand_size=hand_size
        )
        hard_violations += count_constraint_violations(
            pred, piece.events, hand_side=hand_side, hand_size=hand_size, severity="hard"
        )
        soft_violations += count_constraint_violations(
            pred, piece.events, hand_side=hand_side, hand_size=hand_size, severity="soft"
        )

    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_pred)

    return {
        "gm": general_match_rate(y_true, y_pred),
        "tol1": tolerance_match_rate(y_true, y_pred, tolerance=1),
        "violations": violations,
        "hard_violations": hard_violations,
        "soft_violations": soft_violations,
        "samples": int(len(y_true)),
        "strategy": policy.label(),
    }


def save_csv_safe(df: pd.DataFrame, path: str) -> str:
    """寫入 CSV；若檔案被占用（如 Excel 開啟中）則改存時間戳備份檔。"""
    import os

    try:
        df.to_csv(path, index=False)
        return path
    except PermissionError:
        base, ext = os.path.splitext(path)
        fallback = f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
        df.to_csv(fallback, index=False)
        print(f"警告: 無法寫入 {path}（可能被其他程式占用），已改存 {fallback}")
        return fallback


def save_and_analyze_results(y_true, y_pred, hand_name, composer, output_path, decode_mode: str):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=[1, 2, 3, 4, 5],
        yticklabels=[1, 2, 3, 4, 5],
    )
    plt.title(f"{hand_name} - {composer} ({decode_mode}) Confusion Matrix")
    plt.xlabel("Predicted Finger")
    plt.ylabel("Actual Finger")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"\n===== {hand_name} - {composer} [{decode_mode}] 分類報告 =====")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["F1", "F2", "F3", "F4", "F5"],
            zero_division=0,
        )
    )

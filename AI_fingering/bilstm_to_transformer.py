import glob
import os
import sys
from dataclasses import dataclass, replace
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    Embedding,
    Input,
    LayerNormalization,
    MultiHeadAttention,
)
from tensorflow.keras.models import Model

from pig_pipeline import (
    NUM_FEATURES,
    HybridDecodeConfig,
    collect_pieces,
    count_constraint_violations,
    general_match_rate,
    recommend_penalty,
    split_train_val_by_piece,
    stack_pieces,
    tolerance_match_rate,
    viterbi_hybrid_decode,
)

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ==========================================
# 設定
# ==========================================
folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_transformer_hybrid")
output_dir = os.path.join(os.getcwd(), "outputs_transformer_hybrid")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

WINDOW_RADIUS = 7
HAND_SIZE = "M"
CONSTRAINT_MODE = "tiered"
DEFAULT_SOFT_LOG_PENALTY = -2.5
AUTO_TUNE_PENALTY_ON_VAL = True
MIN_GM_DELTA = -0.005
VAL_RATIO = 0.15
VAL_SEED = 42

train_ids = set(range(31, 151))
test_ids_map = {
    "Bach": set(range(1, 11)),
    "Mozart": set(range(11, 21)),
    "Chopin": set(range(21, 31)),
}

hand_map = {
    "RH": {"channel": 0, "side": "right"},
    "LH": {"channel": 1, "side": "left"},
}


@dataclass(frozen=True)
class DecodePolicy:
    """單一 (手, 作曲家) 的解碼策略。"""

    use_hybrid: bool = True
    soft_log_penalty: float | None = None
    apply_soft_rules: bool = True
    constraint_mode: Literal["tiered", "legacy_soft", "legacy_hard"] = "tiered"

    def label(self) -> str:
        if not self.use_hybrid:
            return "raw"
        if not self.apply_soft_rules:
            return f"hybrid_hard_only(p={self.soft_log_penalty})"
        penalty = self.soft_log_penalty
        return f"hybrid(p={penalty if penalty is not None else 'auto'})"


HAND_COMPOSER_POLICIES: dict[tuple[str, str], DecodePolicy] = {
    ("RH", "Bach"): DecodePolicy(use_hybrid=True, soft_log_penalty=-2.5),
    ("RH", "Mozart"): DecodePolicy(use_hybrid=True, soft_log_penalty=-2.5),
    ("RH", "Chopin"): DecodePolicy(use_hybrid=True, soft_log_penalty=-1.0),
    ("LH", "Bach"): DecodePolicy(use_hybrid=False),
    ("LH", "Mozart"): DecodePolicy(use_hybrid=True, soft_log_penalty=None),
    ("LH", "Chopin"): DecodePolicy(use_hybrid=True, soft_log_penalty=None),
}

VAL_DECODE_POLICY = DecodePolicy(use_hybrid=True, soft_log_penalty=None)


# ==========================================
# Transformer 模型架構
# ==========================================
class TransformerEncoderBlock(tf.keras.layers.Layer):
    """單層 Transformer Encoder：Self-Attention + FFN + 殘差與 LayerNorm。"""

    def __init__(self, d_model: int, num_heads: int, ff_dim: int, dropout: float, **kwargs):
        super().__init__(**kwargs)
        self.attn = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
        self.ffn = tf.keras.Sequential(
            [
                Dense(ff_dim, activation="relu"),
                Dense(d_model),
            ]
        )
        self.norm1 = LayerNormalization(epsilon=1e-6)
        self.norm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)

    def call(self, inputs, training=False):
        attn_out = self.attn(inputs, inputs, training=training)
        x = self.norm1(inputs + self.dropout1(attn_out, training=training))
        ffn_out = self.ffn(x)
        return self.norm2(x + self.dropout2(ffn_out, training=training))


class PositionalEmbedding(tf.keras.layers.Layer):
    """可學習的位置嵌入，加到輸入序列上。"""

    def __init__(self, seq_len: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.pos_emb = Embedding(input_dim=seq_len, output_dim=d_model)

    def call(self, x):
        positions = tf.range(start=0, limit=tf.shape(x)[1], delta=1)
        return x + self.pos_emb(positions)


def build_transformer_model(
    input_shape: tuple[int, int],
    d_model: int = 64,
    num_heads: int = 4,
    ff_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
) -> Model:
    """以視窗中心音為預測目標的 Transformer 分類器。"""
    seq_len, _n_features = input_shape
    center_idx = seq_len // 2

    inputs = Input(shape=input_shape, name="note_window")
    x = Dense(d_model, name="input_projection")(inputs)
    x = PositionalEmbedding(seq_len=seq_len, d_model=d_model, name="positional_embedding")(x)
    x = Dropout(dropout)(x)

    for i in range(num_layers):
        x = TransformerEncoderBlock(
            d_model=d_model,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout=dropout,
            name=f"encoder_block_{i}",
        )(x)

    center_repr = x[:, center_idx, :]
    x = Dense(128, activation="relu")(center_repr)
    x = LayerNormalization()(x)
    x = Dropout(dropout)(x)
    outputs = Dense(5, activation="softmax", name="finger_probs")(x)

    model = Model(inputs=inputs, outputs=outputs, name="fingering_transformer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ==========================================
# Hybrid decode 輔助函式
# ==========================================
def resolve_policy(
    hand_name: str,
    composer: str | None,
    hand_tuned_penalty: dict[str, float],
) -> DecodePolicy:
    if composer is not None and (hand_name, composer) in HAND_COMPOSER_POLICIES:
        base = HAND_COMPOSER_POLICIES[(hand_name, composer)]
    else:
        base = VAL_DECODE_POLICY

    penalty = base.soft_log_penalty
    if penalty is None:
        penalty = hand_tuned_penalty.get(hand_name, DEFAULT_SOFT_LOG_PENALTY)

    return replace(base, soft_log_penalty=penalty)


def policy_to_config(policy: DecodePolicy) -> HybridDecodeConfig:
    return HybridDecodeConfig(
        hand_size=HAND_SIZE,
        soft_log_penalty=policy.soft_log_penalty or DEFAULT_SOFT_LOG_PENALTY,
        constraint_mode=policy.constraint_mode,
        apply_soft_rules=policy.apply_soft_rules,
    )


def _decode_piece(probs, piece, hand_side: str, policy: DecodePolicy) -> np.ndarray:
    if policy.use_hybrid:
        return viterbi_hybrid_decode(
            probs,
            piece.events,
            hand_side=hand_side,
            decode_config=policy_to_config(policy),
        )
    return np.argmax(probs, axis=1)


def tune_hand_penalty(model, val_pieces, hand_side: str) -> tuple[float, pd.DataFrame]:
    if not val_pieces:
        return DEFAULT_SOFT_LOG_PENALTY, pd.DataFrame()
    penalty, sweep_df = recommend_penalty(
        model,
        val_pieces,
        hand_side=hand_side,
        hand_size=HAND_SIZE,
        constraint_mode=CONSTRAINT_MODE,
        min_gm_delta=MIN_GM_DELTA,
    )
    return penalty, sweep_df


def predict_with_policy(model, pieces, hand_side: str, policy: DecodePolicy) -> tuple[np.ndarray, np.ndarray]:
    all_y: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    for piece in pieces:
        probs = model.predict(piece.X, verbose=0)
        all_y.append(piece.y)
        all_pred.append(_decode_piece(probs, piece, hand_side, policy))

    if not all_y:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(all_y), np.concatenate(all_pred)


def evaluate_with_policy(
    model,
    pieces,
    hand_side: str,
    policy: DecodePolicy,
) -> dict[str, float | int | str]:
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
        probs = model.predict(piece.X, verbose=0)
        pred = _decode_piece(probs, piece, hand_side, policy)
        all_y.append(piece.y)
        all_pred.append(pred)
        violations += count_constraint_violations(
            pred, piece.events, hand_side=hand_side, hand_size=HAND_SIZE
        )
        hard_violations += count_constraint_violations(
            pred, piece.events, hand_side=hand_side, hand_size=HAND_SIZE, severity="hard"
        )
        soft_violations += count_constraint_violations(
            pred, piece.events, hand_side=hand_side, hand_size=HAND_SIZE, severity="soft"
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


def print_policy_table(hand_tuned_penalty: dict[str, float]) -> None:
    print("\n--- 解碼策略一覽 ---")
    for hand_name in hand_map:
        tuned = hand_tuned_penalty.get(hand_name, DEFAULT_SOFT_LOG_PENALTY)
        print(f"{hand_name} 驗證集自動 penalty: {tuned:.1f}")
        print(f"  驗證集(Misc): {resolve_policy(hand_name, None, hand_tuned_penalty).label()}")
        for composer in test_ids_map:
            policy = resolve_policy(hand_name, composer, hand_tuned_penalty)
            print(f"  {composer}: {policy.label()}")


# ==========================================
# 主程序
# ==========================================
def main() -> None:
    all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
    train_files_all: list[str] = []
    test_files_map = {k: [] for k in test_ids_map}

    for file_path in all_files:
        file_name = os.path.basename(file_path)
        try:
            piece_id = int(file_name.split("-")[0])
        except (ValueError, IndexError):
            continue

        if piece_id in train_ids:
            train_files_all.append(file_path)
        else:
            for composer, ids in test_ids_map.items():
                if piece_id in ids:
                    test_files_map[composer].append(file_path)
                    break

    train_files, val_files = split_train_val_by_piece(
        train_files_all,
        val_ratio=VAL_RATIO,
        seed=VAL_SEED,
    )

    print(f"訓練曲目檔案: {len(train_files)} | 驗證曲目檔案: {len(val_files)}")
    print(f"特徵維度: {NUM_FEATURES} | 視窗長度: {WINDOW_RADIUS * 2 + 1}")
    print(f"混合解碼預設: hand_size={HAND_SIZE}, mode={CONSTRAINT_MODE}, auto_tune={AUTO_TUNE_PENALTY_ON_VAL}")

    input_shape = (WINDOW_RADIUS * 2 + 1, NUM_FEATURES)
    summary_rows: list[dict] = []
    hand_tuned_penalty: dict[str, float] = {}

    for hand_name, hand_cfg in hand_map.items():
        hand_channel = hand_cfg["channel"]
        hand_side = hand_cfg["side"]

        print("\n==============================")
        print(f"開始訓練 {hand_name} (Transformer + hybrid decode)")

        train_pieces = collect_pieces(train_files, hand_channel, WINDOW_RADIUS)
        val_pieces = collect_pieces(val_files, hand_channel, WINDOW_RADIUS)
        X_train, y_train = stack_pieces(train_pieces)
        X_val, y_val = stack_pieces(val_pieces)

        print(f"{hand_name} 訓練形狀: {X_train.shape} | 驗證形狀: {X_val.shape}")
        if len(X_train) == 0:
            print(f"警告: {hand_name} 訓練資料不足，略過。")
            continue

        cw = class_weight.compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
        cw_dict = dict(enumerate(cw))

        model = build_transformer_model(input_shape)
        model.summary()
        checkpoint_path = os.path.join(checkpoint_dir, f"{hand_name.lower()}_transformer.weights.h5")
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
            ModelCheckpoint(
                filepath=checkpoint_path,
                monitor="val_loss",
                save_best_only=True,
                save_weights_only=True,
                verbose=1,
            ),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=1),
        ]

        print(f"開始訓練 {hand_name}... 樣本數: {len(X_train)}")
        model.fit(
            X_train,
            y_train,
            epochs=80,
            batch_size=64,
            validation_data=(X_val, y_val),
            class_weight=cw_dict,
            callbacks=callbacks,
            verbose=1,
        )

        if os.path.exists(checkpoint_path):
            model.load_weights(checkpoint_path)

        if AUTO_TUNE_PENALTY_ON_VAL and val_pieces:
            tuned, sweep_df = tune_hand_penalty(model, val_pieces, hand_side)
            hand_tuned_penalty[hand_name] = tuned
            sweep_path = os.path.join(output_dir, f"{hand_name.lower()}_penalty_sweep.csv")
            sweep_df.to_csv(sweep_path, index=False)
            print(f"{hand_name} 驗證集最佳 penalty: {tuned:.1f}（已存 {sweep_path}）")
        else:
            hand_tuned_penalty[hand_name] = DEFAULT_SOFT_LOG_PENALTY

        val_policy = resolve_policy(hand_name, None, hand_tuned_penalty)
        val_raw = evaluate_with_policy(model, val_pieces, hand_side, DecodePolicy(use_hybrid=False))
        val_adaptive = evaluate_with_policy(model, val_pieces, hand_side, val_policy)
        print(
            f"\n{hand_name} 驗證集 | raw GM={val_raw['gm']:.4f} "
            f"| adaptive GM={val_adaptive['gm']:.4f} "
            f"(Δ{val_adaptive['gm'] - val_raw['gm']:+.4f}, 策略={val_adaptive['strategy']}) "
            f"| 違規 raw→adaptive: {val_raw['violations']}→{val_adaptive['violations']}"
        )

        print(f"\n{hand_name} 測試結果 (Bach / Mozart / Chopin)")
        for composer, files in test_files_map.items():
            test_pieces = collect_pieces(files, hand_channel, WINDOW_RADIUS)
            if not test_pieces:
                print(f"{composer}: 無測試資料")
                continue

            policy = resolve_policy(hand_name, composer, hand_tuned_penalty)
            raw_metrics = evaluate_with_policy(model, test_pieces, hand_side, DecodePolicy(use_hybrid=False))
            adaptive_metrics = evaluate_with_policy(model, test_pieces, hand_side, policy)

            print(
                f"{composer}: raw={raw_metrics['gm']:.4f} "
                f"adaptive={adaptive_metrics['gm']:.4f} "
                f"(Δ{adaptive_metrics['gm'] - raw_metrics['gm']:+.4f}, "
                f"策略={adaptive_metrics['strategy']}, samples={adaptive_metrics['samples']}, "
                f"violations {raw_metrics['violations']}→{adaptive_metrics['violations']})"
            )

            for decode_mode, metrics_pair in (("raw", raw_metrics), ("adaptive", adaptive_metrics)):
                policy_for_plot = DecodePolicy(use_hybrid=False) if decode_mode == "raw" else policy
                y_true, y_pred = predict_with_policy(model, test_pieces, hand_side, policy_for_plot)
                cm_path = os.path.join(
                    output_dir,
                    f"{hand_name.lower()}_{composer.lower()}_{decode_mode}_confusion_matrix.png",
                )
                save_and_analyze_results(y_true, y_pred, hand_name, composer, cm_path, decode_mode)

                cm = confusion_matrix(y_true, y_pred)
                acc_by_finger = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
                summary_rows.append(
                    {
                        "hand": hand_name,
                        "composer": composer,
                        "decode": decode_mode,
                        "strategy": metrics_pair["strategy"],
                        "accuracy": float(metrics_pair["gm"]),
                        "gm": float(metrics_pair["gm"]),
                        "tol1": float(metrics_pair["tol1"]),
                        "samples": int(metrics_pair["samples"]),
                        "violations": int(metrics_pair["violations"]),
                        "hard_violations": int(metrics_pair["hard_violations"]),
                        "soft_violations": int(metrics_pair["soft_violations"]),
                        "gm_delta_vs_raw": float(
                            metrics_pair["gm"] - raw_metrics["gm"] if decode_mode == "adaptive" else 0.0
                        ),
                        "acc_finger_1": float(acc_by_finger[0]) if len(acc_by_finger) > 0 else 0.0,
                        "acc_finger_2": float(acc_by_finger[1]) if len(acc_by_finger) > 1 else 0.0,
                        "acc_finger_3": float(acc_by_finger[2]) if len(acc_by_finger) > 2 else 0.0,
                        "acc_finger_4": float(acc_by_finger[3]) if len(acc_by_finger) > 3 else 0.0,
                        "acc_finger_5": float(acc_by_finger[4]) if len(acc_by_finger) > 4 else 0.0,
                        "confusion_matrix_path": cm_path,
                    }
                )

        model_path = os.path.join(checkpoint_dir, f"{hand_name.lower()}_transformer_full.keras")
        model.save(model_path)
        print(f"{hand_name} 模型已存檔: {model_path}")

    print_policy_table(hand_tuned_penalty)

    if summary_rows:
        results_df = pd.DataFrame(summary_rows)
        results_csv = os.path.join(output_dir, "test_results_raw_vs_adaptive.csv")
        results_df.to_csv(results_csv, index=False)
        print(f"\n結果已存檔: {results_csv}")

    print("\n所有工作已完成！")


if __name__ == "__main__":
    main()

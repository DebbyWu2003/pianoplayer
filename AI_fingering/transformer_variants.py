"""消融實驗補充（2026-08-28）：把 BiLSTM 分類器換成多種 Transformer 架構。

既有 `bilstm_to_transformer.py` 是『固定窗口取中心音分類』的 Transformer，看不到
整首曲子的長距上下文（model_comparison_2026-07-31.md：raw GM 65.75%，略低於
全曲 BiLSTM 66.44%）。本腳本改成與 `bilstm_new.py` 完全相同的協定：
可變長度整首序列 + Masking + 每個時間步輸出指法機率 + 同一套 PieceBatchGenerator、
同一套『驗證集聯合搜尋 soft_log_penalty x transition_weight，再逐手決定是否採用
hybrid』的解碼策略。唯一變數是分類器架構本身。

Variants（用命令列參數選，預設全跑）：
  T1_transformer  : 全曲 Transformer encoder（d_model=128, heads=4, layers=3, pre-LN, 可學習位置嵌入）
  T2_transformer_deep : 更深更寬（d_model=192, heads=6, layers=4）
  T3_conformer    : Conformer block（MHSA + depthwise-conv + FFN），local+global 兼顧
  T4_bilstm_attn  : 2 層 BiLSTM 後接 2 層 self-attention（RNN 的順序歸納偏置 + attention 的全域視野）

用法：
  python transformer_variants.py                 # 全跑
  python transformer_variants.py T1_transformer T4_bilstm_attn
"""

import glob
import os
import random
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils import class_weight
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from bilstm_common import (
    DecodePolicy,
    PieceBatchGenerator,
    evaluate_with_policy,
    predict_with_policy,
    save_and_analyze_results,
    save_csv_safe,
    tune_hand_decode_config,
)
from pig_pipeline import NUM_FEATURES, build_transition_prior, collect_piece_sequences, split_train_val_by_piece

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_transformer_variants")
output_dir = os.path.join(os.getcwd(), "outputs_transformer_variants")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, VAL_SEED, MIN_HYBRID_GM_MARGIN = 0.15, 42, 0.002
PIECE_BATCH_SIZE = 8
random.seed(VAL_SEED)
np.random.seed(VAL_SEED)
tf.random.set_seed(VAL_SEED)

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}


# ==========================================================================
# 架構
# ==========================================================================
def _pad_mask(x):
    return tf.reduce_any(tf.not_equal(x, 0.0), axis=-1)  # (B, T) bool


class LearnedPositionalEncoding(layers.Layer):
    def __init__(self, d_model, max_len=4096, **kw):
        super().__init__(**kw)
        self.emb = layers.Embedding(max_len, d_model)

    def call(self, x):
        pos = tf.range(tf.shape(x)[1])
        return x + self.emb(pos)[tf.newaxis, ...]


class TransformerBlock(layers.Layer):
    """Pre-LN Transformer encoder block。"""

    def __init__(self, d_model, num_heads, ff_dim, dropout, **kw):
        super().__init__(**kw)
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout)
        self.ffn = tf.keras.Sequential([layers.Dense(ff_dim, activation="gelu"), layers.Dense(d_model)])
        self.n1, self.n2 = layers.LayerNormalization(epsilon=1e-6), layers.LayerNormalization(epsilon=1e-6)
        self.d1, self.d2 = layers.Dropout(dropout), layers.Dropout(dropout)

    def call(self, x, mask=None, training=False):
        am = mask[:, tf.newaxis, tf.newaxis, :] if mask is not None else None
        h = self.n1(x)
        x = x + self.d1(self.attn(h, h, attention_mask=am, training=training), training=training)
        h = self.n2(x)
        return x + self.d2(self.ffn(h), training=training)


class ConformerBlock(layers.Layer):
    """Conformer：½FFN -> MHSA -> depthwise conv -> ½FFN -> LN。"""

    def __init__(self, d_model, num_heads, ff_dim, conv_kernel, dropout, **kw):
        super().__init__(**kw)
        self.ff1 = tf.keras.Sequential([layers.LayerNormalization(epsilon=1e-6),
                                        layers.Dense(ff_dim, activation="swish"),
                                        layers.Dropout(dropout), layers.Dense(d_model), layers.Dropout(dropout)])
        self.ln_attn = layers.LayerNormalization(epsilon=1e-6)
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout)
        self.ln_conv = layers.LayerNormalization(epsilon=1e-6)
        self.dw = layers.DepthwiseConv1D(conv_kernel, padding="same", activation="swish")
        self.pw = layers.Conv1D(d_model, 1)
        self.ff2 = tf.keras.Sequential([layers.LayerNormalization(epsilon=1e-6),
                                        layers.Dense(ff_dim, activation="swish"),
                                        layers.Dropout(dropout), layers.Dense(d_model), layers.Dropout(dropout)])
        self.ln_out = layers.LayerNormalization(epsilon=1e-6)
        self.drop = layers.Dropout(dropout)

    def call(self, x, mask=None, training=False):
        am = mask[:, tf.newaxis, tf.newaxis, :] if mask is not None else None
        x = x + 0.5 * self.ff1(x, training=training)
        h = self.ln_attn(x)
        x = x + self.drop(self.attn(h, h, attention_mask=am, training=training), training=training)
        h = self.ln_conv(x)
        if mask is not None:
            h = h * tf.cast(mask[..., tf.newaxis], h.dtype)
        x = x + self.pw(self.dw(h))
        x = x + 0.5 * self.ff2(x, training=training)
        return self.ln_out(x)


def _head(x, dropout):
    x = layers.Dense(128, activation="gelu")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(dropout)(x)
    return layers.Dense(5, activation="softmax")(x)


def build_model(variant: str, num_features: int) -> tf.keras.Model:
    inp = layers.Input(shape=(None, num_features))
    mask = layers.Lambda(_pad_mask, name="pad_mask")(inp)
    drop = 0.3

    if variant == "T1_transformer":
        d, heads, ff, nl = 96, 4, 192, 2
        x = layers.Dense(d)(inp)
        x = LearnedPositionalEncoding(d)(x)
        x = layers.Dropout(drop)(x)
        for i in range(nl):
            x = TransformerBlock(d, heads, ff, drop, name=f"tb{i}")(x, mask=mask)
        x = layers.LayerNormalization(epsilon=1e-6)(x)
    elif variant == "T2_transformer_deep":
        d, heads, ff, nl = 192, 6, 384, 4
        x = layers.Dense(d)(inp)
        x = LearnedPositionalEncoding(d)(x)
        x = layers.Dropout(drop)(x)
        for i in range(nl):
            x = TransformerBlock(d, heads, ff, drop, name=f"tb{i}")(x, mask=mask)
        x = layers.LayerNormalization(epsilon=1e-6)(x)
    elif variant == "T3_conformer":
        d, heads, ff, nl = 128, 4, 256, 3
        x = layers.Dense(d)(inp)
        x = LearnedPositionalEncoding(d)(x)
        x = layers.Dropout(drop)(x)
        for i in range(nl):
            x = ConformerBlock(d, heads, ff, 9, drop, name=f"cf{i}")(x, mask=mask)
    elif variant == "T4_bilstm_attn":
        d, heads, ff = 128, 4, 256
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(inp)
        x = layers.LayerNormalization()(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
        x = layers.LayerNormalization()(x)
        x = layers.Dense(d)(x)
        for i in range(2):
            x = TransformerBlock(d, heads, ff, drop, name=f"tb{i}")(x, mask=mask)
        x = layers.LayerNormalization(epsilon=1e-6)(x)
    else:
        raise ValueError(variant)

    out = _head(x, drop)
    model = tf.keras.Model(inp, out, name=variant)
    lr = 3e-4 if variant != "T4_bilstm_attn" else 8e-4
    try:
        opt = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)
    except Exception:
        opt = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"], weighted_metrics=["accuracy"])
    return model


# ==========================================================================
# 主流程
# ==========================================================================
VARIANTS = ["T1_transformer", "T2_transformer_deep", "T3_conformer", "T4_bilstm_attn"]
selected = [v for v in sys.argv[1:] if v in VARIANTS] or VARIANTS
print(f"將訓練：{selected}")

all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
train_files_all, test_files_map = [], {k: [] for k in test_ids_map}
for fp in all_files:
    try:
        pid = int(os.path.basename(fp).split("-")[0])
    except (ValueError, IndexError):
        continue
    if pid in train_ids:
        train_files_all.append(fp)
    else:
        for comp, ids in test_ids_map.items():
            if pid in ids:
                test_files_map[comp].append(fp)
                break

train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=VAL_SEED)
summary_rows = []

for variant in selected:
    for hand_name, cfg in hand_map.items():
        side, channel = cfg["side"], cfg["channel"]
        print(f"\n===== {variant} / {hand_name} =====")
        train_pieces = collect_piece_sequences(train_files, channel)
        val_pieces = collect_piece_sequences(val_files, channel)
        if not train_pieces:
            continue
        labels = np.concatenate([p.y for p in train_pieces])
        cw = class_weight.compute_class_weight("balanced", classes=np.unique(labels), y=labels)
        cw_map = {int(c): float(w) for c, w in zip(np.unique(labels), cw)}

        model = build_model(variant, NUM_FEATURES)
        train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
        val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False)
        ckpt = os.path.join(checkpoint_dir, f"{variant}_{hand_name.lower()}.weights.h5")
        # val_loss（含 class weight）在這個任務上訊號很弱，改用 val_weighted_accuracy
        # （平衡逐音準確率）當早停/存檔/降 LR 依據；transformer 收斂慢，patience 放大。
        mon = "val_weighted_accuracy"
        model.fit(train_gen, epochs=200, validation_data=val_gen, verbose=2, callbacks=[
            EarlyStopping(monitor=mon, mode="max", patience=30, restore_best_weights=True, verbose=1),
            ModelCheckpoint(ckpt, monitor=mon, mode="max", save_best_only=True, save_weights_only=True),
            ReduceLROnPlateau(monitor=mon, mode="max", factor=0.5, patience=12, min_lr=1e-5, verbose=1),
        ])
        if os.path.exists(ckpt):
            model.load_weights(ckpt)

        prior = build_transition_prior(train_pieces)
        best_config, sweep_df = tune_hand_decode_config(model, val_pieces, side, prior)
        save_csv_safe(sweep_df, os.path.join(output_dir, f"{variant}_{hand_name.lower()}_sweep.csv"))
        hybrid = DecodePolicy(use_hybrid=True, soft_log_penalty=best_config.soft_log_penalty,
                              apply_soft_rules=best_config.apply_soft_rules,
                              transition_weight=best_config.transition_weight)
        raw = DecodePolicy(use_hybrid=False)
        v_raw = evaluate_with_policy(model, val_pieces, side, raw)
        v_hyb = evaluate_with_policy(model, val_pieces, side, hybrid, prior)
        policy = hybrid if v_hyb["gm"] >= v_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw
        print(f"{hand_name} val raw={v_raw['gm']:.4f} hybrid={v_hyb['gm']:.4f} -> {policy.label()}")

        for comp, files in test_files_map.items():
            tp = collect_piece_sequences(files, channel)
            if not tp:
                continue
            for mode, pol, pr in (("raw", raw, None), ("adaptive", policy, prior if policy.use_hybrid else None)):
                m = evaluate_with_policy(model, tp, side, pol, pr)
                y_true, y_pred = predict_with_policy(model, tp, side, pol, pr)
                cm_path = os.path.join(output_dir, f"{variant}_{hand_name.lower()}_{comp.lower()}_{mode}_cm.png")
                save_and_analyze_results(y_true, y_pred, hand_name, comp, cm_path, f"{variant}-{mode}")
                summary_rows.append({"variant": variant, "hand": hand_name, "composer": comp, "decode": mode,
                                     "gm": float(m["gm"]), "tol1": float(m["tol1"]), "samples": int(m["samples"]),
                                     "hard_violations": int(m["hard_violations"]),
                                     "soft_violations": int(m["soft_violations"]), "strategy": m["strategy"]})
        model.save(os.path.join(checkpoint_dir, f"{variant}_{hand_name.lower()}_full.keras"))

    df = pd.DataFrame(summary_rows)
    save_csv_safe(df, os.path.join(output_dir, "transformer_variants_results.csv"))
    print("\n=== 目前各 variant x decode 加權平均 GM ===")
    for (v, mode), sub in df.groupby(["variant", "decode"]):
        wgm = float((sub["gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"  {v:>22s} [{mode:>8s}]: {wgm:.4%}")

print("\n完成。")

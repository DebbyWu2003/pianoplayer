"""消融實驗補充（2026-08-28）：LSTM / BiLSTM / Transformer 以外的其他候選架構。

目前只試過 lstm.py（單向 LSTM）、bilstm_new.py（全曲 BiLSTM）、
bilstm_to_transformer.py / transformer_variants.py（Transformer）。本腳本補上兩個
在序列標註文獻中常見、且與『指法可彈性』特別相關的架構：

  TCN        : Temporal Convolutional Network（膨脹因果卷積堆疊；比 RNN 快、
               對局部指法轉移 pattern 特別敏感）。
  BiLSTM_CRF : BiLSTM 之上接一層線性鏈 CRF。CRF 的『轉移矩陣』是從資料學出來的
               指法轉移相容度 —— 概念上等於把 hybrid 解碼那層人工規則換成
               可訓練的 5x5 轉移分數，直接對比『學到的轉移 vs 手寫規則』。

其餘候選（HMM 3rd-order、ArGNN 圖神經網路、預訓練符號音樂 Transformer、
diffusion / RL）在 0828 報告中以文獻回顧與建議處理，不在此重跑。

用法： python other_models.py            # 兩個都跑
       python other_models.py TCN        # 只跑 TCN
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
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from bilstm_common import (
    DecodePolicy,
    PieceBatchGenerator,
    evaluate_with_policy,
    predict_piece_probs,
    predict_with_policy,
    save_and_analyze_results,
    save_csv_safe,
    tune_hand_decode_config,
)
from pig_pipeline import (
    NUM_FEATURES,
    build_transition_prior,
    collect_piece_sequences,
    general_match_rate,
    split_train_val_by_piece,
    tolerance_match_rate,
)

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
checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_other_models")
output_dir = os.path.join(os.getcwd(), "outputs_other_models")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, VAL_SEED, MIN_HYBRID_GM_MARGIN, PIECE_BATCH_SIZE = 0.15, 42, 0.002, 8
random.seed(VAL_SEED)
np.random.seed(VAL_SEED)
tf.random.set_seed(VAL_SEED)

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}


# ==========================================================================
# TCN
# ==========================================================================
def build_tcn(num_features: int) -> tf.keras.Model:
    inp = layers.Input(shape=(None, num_features))
    x = layers.Masking(mask_value=0.0)(inp)
    x = layers.Dense(128)(x)
    for d in (1, 2, 4, 8, 16, 32):
        prev = x
        h = layers.Conv1D(128, 5, padding="same", dilation_rate=d, activation="relu")(x)
        h = layers.LayerNormalization()(h)
        h = layers.Dropout(0.2)(h)
        h = layers.Conv1D(128, 5, padding="same", dilation_rate=d, activation="relu")(h)
        h = layers.LayerNormalization()(h)
        h = layers.Dropout(0.2)(h)
        x = layers.add([prev, h])
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(5, activation="softmax")(x)
    m = tf.keras.Model(inp, out, name="TCN")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
              metrics=["accuracy"], weighted_metrics=["accuracy"])
    return m


# ==========================================================================
# BiLSTM-CRF（線性鏈 CRF：自寫 log-likelihood 與 Viterbi）
# ==========================================================================
def crf_log_likelihood(unary, tags, mask, transitions):
    """unary: (B,T,K) tags: (B,T) int  mask: (B,T) float  -> scalar mean NLL。"""
    b = tf.shape(unary)[0]
    t = tf.shape(unary)[1]
    k = tf.shape(unary)[2]
    tags = tf.cast(tags, tf.int32)
    mask = tf.cast(mask, unary.dtype)

    # --- 序列分數 ---
    idx = tf.stack([tf.repeat(tf.range(b), t),
                    tf.tile(tf.range(t), [b]),
                    tf.reshape(tags, [-1])], axis=1)
    unary_score = tf.reshape(tf.gather_nd(unary, idx), [b, t]) * mask
    unary_score = tf.reduce_sum(unary_score, axis=1)

    prev, curr = tags[:, :-1], tags[:, 1:]
    tr_idx = tf.stack([tf.reshape(prev, [-1]), tf.reshape(curr, [-1])], axis=1)
    tr_score = tf.reshape(tf.gather_nd(transitions, tr_idx), [b, t - 1])
    tr_mask = mask[:, 1:] * mask[:, :-1]
    tr_score = tf.reduce_sum(tr_score * tr_mask, axis=1)
    seq_score = unary_score + tr_score

    # --- 配分函數（forward，用 tf.scan 沿時間軸，graph-safe 且快）---
    unary_tm = tf.transpose(unary, [1, 0, 2])   # (T,B,K)
    mask_tm = tf.transpose(mask, [1, 0])         # (T,B)
    tr = transitions[tf.newaxis, :, :]           # (1,K,K)

    def step(alphas, elems):
        emit_i, m_i = elems                                       # (B,K), (B,)
        scores = alphas[:, :, tf.newaxis] + tr + emit_i[:, tf.newaxis, :]
        new_alphas = tf.reduce_logsumexp(scores, axis=1)          # (B,K)
        m_i = m_i[:, tf.newaxis]
        return m_i * new_alphas + (1.0 - m_i) * alphas

    alphas = tf.scan(step, (unary_tm[1:], mask_tm[1:]), initializer=unary_tm[0])
    final_alphas = alphas[-1]
    log_z = tf.reduce_logsumexp(final_alphas, axis=1)
    return tf.reduce_mean(log_z - seq_score)


def crf_viterbi(unary, transitions):
    """unary: (T,K) numpy -> (T,) 最佳標籤序列。"""
    t, k = unary.shape
    dp = unary[0].copy()
    back = np.zeros((t, k), dtype=np.int64)
    for i in range(1, t):
        scores = dp[:, None] + transitions + unary[i][None, :]
        back[i] = np.argmax(scores, axis=0)
        dp = np.max(scores, axis=0)
    path = np.zeros(t, dtype=np.int64)
    path[-1] = int(np.argmax(dp))
    for i in range(t - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


class BiLSTMCRF(tf.keras.Model):
    def __init__(self, num_features, n_tags=5, **kw):
        super().__init__(**kw)
        self.mask = layers.Masking(mask_value=0.0)
        self.bi1 = layers.Bidirectional(layers.LSTM(128, return_sequences=True))
        self.ln1 = layers.LayerNormalization()
        self.dp1 = layers.Dropout(0.4)
        self.bi2 = layers.Bidirectional(layers.LSTM(64, return_sequences=True))
        self.ln2 = layers.LayerNormalization()
        self.dp2 = layers.Dropout(0.4)
        self.dense = layers.Dense(64, activation="relu")
        self.unary = layers.Dense(n_tags)
        self.n_tags = n_tags
        self.transitions = self.add_weight(
            name="crf_transitions", shape=(n_tags, n_tags),
            initializer="glorot_uniform", trainable=True)

    def call(self, x, training=False):
        m = self.mask(x)
        h = self.dp1(self.ln1(self.bi1(m)), training=training)
        h = self.dp2(self.ln2(self.bi2(h)), training=training)
        h = self.dense(h)
        return self.unary(h)  # (B,T,K) logits

    def train_step(self, data):
        x, y, sw = data if len(data) == 3 else (*data, None)
        seq_mask = tf.reduce_any(tf.not_equal(x, 0.0), axis=-1)
        seq_mask = tf.cast(seq_mask, tf.float32)
        with tf.GradientTape() as tape:
            unary = self(x, training=True)
            loss = crf_log_likelihood(unary, y, seq_mask, self.transitions)
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return {"loss": loss}

    def test_step(self, data):
        x, y, sw = data if len(data) == 3 else (*data, None)
        seq_mask = tf.cast(tf.reduce_any(tf.not_equal(x, 0.0), axis=-1), tf.float32)
        unary = self(x, training=False)
        loss = crf_log_likelihood(unary, y, seq_mask, self.transitions)
        return {"loss": loss}


def eval_crf(model, pieces, side):
    tr = model.transitions.numpy()
    y_all, p_all = [], []
    for pc in pieces:
        unary = model(pc.X[np.newaxis, ...], training=False).numpy()[0][: len(pc.y)]
        y_all.append(pc.y)
        p_all.append(crf_viterbi(unary, tr))
    y, p = np.concatenate(y_all), np.concatenate(p_all)
    return general_match_rate(y, p), tolerance_match_rate(y, p, 1), int(len(y))


# ==========================================================================
# 主流程
# ==========================================================================
MODELS = ["TCN", "BiLSTM_CRF"]
selected = [m for m in sys.argv[1:] if m in MODELS] or MODELS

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
rows = []

for name in selected:
    for hand_name, cfg in hand_map.items():
        side, channel = cfg["side"], cfg["channel"]
        print(f"\n===== {name} / {hand_name} =====")
        train_pieces = collect_piece_sequences(train_files, channel)
        val_pieces = collect_piece_sequences(val_files, channel)
        labels = np.concatenate([p.y for p in train_pieces])
        cw = class_weight.compute_class_weight("balanced", classes=np.unique(labels), y=labels)
        cw_map = {int(c): float(w) for c, w in zip(np.unique(labels), cw)}
        train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
        val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False)

        if name == "TCN":
            model = build_tcn(NUM_FEATURES)
            model.fit(train_gen, epochs=80, validation_data=val_gen, verbose=2, callbacks=[
                EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5)])
            prior = build_transition_prior(train_pieces)
            best_config, sweep_df = tune_hand_decode_config(model, val_pieces, side, prior)
            save_csv_safe(sweep_df, os.path.join(output_dir, f"{name}_{hand_name.lower()}_sweep.csv"))
            hybrid = DecodePolicy(use_hybrid=True, soft_log_penalty=best_config.soft_log_penalty,
                                  apply_soft_rules=best_config.apply_soft_rules,
                                  transition_weight=best_config.transition_weight)
            raw = DecodePolicy(use_hybrid=False)
            v_raw = evaluate_with_policy(model, val_pieces, side, raw)
            v_hyb = evaluate_with_policy(model, val_pieces, side, hybrid, prior)
            policy = hybrid if v_hyb["gm"] >= v_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw
            for comp, files in test_files_map.items():
                tp = collect_piece_sequences(files, channel)
                if not tp:
                    continue
                for mode, pol, pr in (("raw", raw, None),
                                      ("adaptive", policy, prior if policy.use_hybrid else None)):
                    m = evaluate_with_policy(model, tp, side, pol, pr)
                    y_true, y_pred = predict_with_policy(model, tp, side, pol, pr)
                    save_and_analyze_results(y_true, y_pred, hand_name, comp,
                                             os.path.join(output_dir, f"{name}_{hand_name.lower()}_{comp.lower()}_{mode}_cm.png"),
                                             f"{name}-{mode}")
                    rows.append({"model": name, "hand": hand_name, "composer": comp, "decode": mode,
                                 "gm": float(m["gm"]), "tol1": float(m["tol1"]), "samples": int(m["samples"]),
                                 "hard_violations": int(m["hard_violations"]),
                                 "soft_violations": int(m["soft_violations"]), "strategy": m["strategy"]})
            model.save(os.path.join(checkpoint_dir, f"{name}_{hand_name.lower()}_full.keras"))

        else:  # BiLSTM_CRF
            model = BiLSTMCRF(NUM_FEATURES)
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
            model.fit(train_gen, epochs=80, validation_data=val_gen, verbose=2, callbacks=[
                EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5)])
            v_gm, _, _ = eval_crf(model, val_pieces, side)
            print(f"{hand_name} val CRF-viterbi GM={v_gm:.4f}")
            for comp, files in test_files_map.items():
                tp = collect_piece_sequences(files, channel)
                if not tp:
                    continue
                gm, tol1, n = eval_crf(model, tp, side)
                rows.append({"model": name, "hand": hand_name, "composer": comp, "decode": "crf_viterbi",
                             "gm": gm, "tol1": tol1, "samples": n,
                             "hard_violations": -1, "soft_violations": -1, "strategy": "crf_viterbi"})
                print(f"  {comp}: CRF-viterbi GM={gm:.4f} (n={n})")
            try:
                np.save(os.path.join(checkpoint_dir, f"{name}_{hand_name.lower()}_transitions.npy"),
                        model.transitions.numpy())
            except Exception as e:
                print("save transitions failed:", e)

    df = pd.DataFrame(rows)
    save_csv_safe(df, os.path.join(output_dir, "other_models_results.csv"))
    print("\n=== 目前加權平均 GM ===")
    for (mdl, mode), sub in df.groupby(["model", "decode"]):
        wgm = float((sub["gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"  {mdl:>12s} [{mode:>11s}]: {wgm:.4%}")

print("\n完成。")

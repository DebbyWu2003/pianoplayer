"""補充消融實驗（2026-09-15）：真正對照組——「只換輸入表示法」的 raw-pitch baseline。

動機
----
`docs/pitch_difference_model_analysis_2026-09-10.md` §6 把 pitch-difference 輸入
（`pitch_difference.py` 的 PdF 變體）拿去跟 `bilstm_new.py` 的 **10 維特徵**全曲
BiLSTM（66.44%）比，結果打平（64.08~65.30%）。但論文 §4.3.1 自己報的
`Mgen` +11~13pt，量的是「BiLSTM 骨幹不變，只把輸入從**原始音高**換成
pitch-difference」——論文的「換之前」只有 1 個原始 MIDI 音高特徵，不是本專案
已經疊了 10 個特徵的優化版 baseline。所以本專案先前的重現實驗其實同時改了兩件
事（10 維特徵 → 1 維 token embedding，*和* 絕對音高 → 相對音高差），沒辦法回答
「單獨換成 pitch-difference 到底有沒有論文說的那麼大增益」。

這支腳本補上真正對照組：跟 `pitch_difference.py` 的 PdF 變體**完全相同的
架構**（Embedding→BiLSTM(128→64)→Dense(5)）、**完全相同的訓練/解碼/評測方法學**
（PieceBatchGenerator、10 類別權重、驗證集決定 raw vs IFR hybrid），唯一差異是
詞表來源：這裡用**原始 MIDI 音高**（`event.midi`，論文公式 1 之前的 x(t)）建詞表，
而不是 pitch-difference d(t)。兩者一比較，就能把「輸入表示法本身的效果」跟
「10 維手工特徵 vs 1 維 token」這兩件事分開看。

用法
----
  python raw_pitch_baseline.py

不修改任何既有檔案。輸出 `outputs_raw_pitch_baseline/`、checkpoint
`checkpoints_raw_pitch_baseline/`，皆已被 `.gitignore` 的 `outputs_*` / `checkpoints_*`
規則涵蓋。
"""

from __future__ import annotations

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

from bilstm_common import DecodePolicy, PieceBatchGenerator, policy_to_config, save_and_analyze_results, save_csv_safe
from ifr_rules import compute_ifr_for_pieces, ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import (
    PieceData,
    build_transition_prior,
    collect_piece_sequences,
    split_train_val_by_piece,
)

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles",
    ),
)

checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_raw_pitch_baseline")
output_dir = os.path.join(os.getcwd(), "outputs_raw_pitch_baseline")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, VAL_SEED, MIN_HYBRID_GM_MARGIN, PIECE_BATCH_SIZE = 0.15, 42, 0.002, 8
EMB_DIM, EPOCHS, ES_PATIENCE = 32, 120, 15
random.seed(VAL_SEED)
np.random.seed(VAL_SEED)
tf.random.set_seed(VAL_SEED)

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}

PAD_ID, UNK_ID = 0, 1


# ==========================================================================
# 「換之前」的輸入：原始 MIDI 音高（論文公式 1 的 x(t)，尚未做差分）
# ==========================================================================
def raw_pitch_sequence(events) -> np.ndarray:
    """回傳長度 == len(events) 的原始 MIDI 音高序列（int64）。

    對照 `pitch_difference.py` 的 `pitch_difference_sequence`：那支把 x(t) 換成
    d(t) = x(t) - x(t-1)（或跳進時只留方向）；這裡刻意保留換之前的 x(t) 本身，
    當作單一變數對照組。和弦內部排序、事件展開方式沿用 `collect_piece_sequences`
    既有的處理，跟 pitch-difference 版一致，只是不做差分。
    """
    return np.array([int(e.midi) for e in events], dtype=np.int64)


def build_pitch_vocab(seqs) -> dict[int, int]:
    """從訓練集的 MIDI 音高值建詞表：0=PAD、1=UNK，其餘由小到大 2..V+1。"""
    vals = sorted({int(v) for seq in seqs for v in seq})
    return {v: i + 2 for i, v in enumerate(vals)}


def _encode(seq: np.ndarray, vocab: dict[int, int]) -> np.ndarray:
    return np.array([vocab.get(int(v), UNK_ID) for v in seq], dtype=np.float32)


def to_pitch_pieces(pieces: list[PieceData], vocab: dict[int, int]) -> list[PieceData]:
    out: list[PieceData] = []
    for p in pieces:
        toks = _encode(raw_pitch_sequence(p.events), vocab)[:, None]  # (T,1)
        out.append(PieceData(file_path=p.file_path, piece_id=p.piece_id, X=toks.astype(np.float32),
                              y=p.y, events=p.events))
    return out


# ==========================================================================
# 模型：與 pitch_difference.py 的 build_pdf_bilstm 逐層相同，只是詞表不同來源
# ==========================================================================
def _squeeze_tokens(z):
    return tf.cast(tf.squeeze(z, axis=-1), tf.int32)


def build_rawpitch_bilstm(vocab_size: int) -> tf.keras.Model:
    inp = layers.Input(shape=(None, 1))
    x = layers.Lambda(_squeeze_tokens, name="tokens")(inp)
    x = layers.Embedding(vocab_size, EMB_DIM, mask_zero=True)(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(5, activation="softmax")(x)
    m = tf.keras.Model(inp, out, name="RawPitch")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
              metrics=["accuracy"], weighted_metrics=["accuracy"])
    return m


# ==========================================================================
# 解碼 / 評估（與 pitch_difference.py 的 ifr_eval 系列相同邏輯）
# ==========================================================================
def _probs(model, piece: PieceData) -> np.ndarray:
    return model.predict(piece.X[np.newaxis, ...], verbose=0)[0][: len(piece.y)]


def _decode(probs, piece, side, policy: DecodePolicy, prior):
    if policy.use_hybrid:
        return ifr_viterbi_hybrid_decode(
            probs, piece.events, hand_side=side,
            decode_config=policy_to_config(policy), transition_log_prior=prior,
        )
    return np.argmax(probs, axis=1)


def _per_piece_preds(model, pieces, side, policy, prior=None):
    return [_decode(_probs(model, pc), pc, side, policy, prior) for pc in pieces]


def ifr_eval(model, pieces, side, policy, prior=None) -> dict:
    from pig_pipeline import general_match_rate, tolerance_match_rate
    from ifr_rules import ifr_count_constraint_violations

    if not pieces:
        return {"gm": 0.0, "tol1": 0.0, "hard_violations": 0, "soft_violations": 0, "samples": 0}
    ys, ps, hv, sv = [], [], 0, 0
    for pc in pieces:
        pred = _decode(_probs(model, pc), pc, side, policy, prior)
        ys.append(pc.y)
        ps.append(pred)
        hv += ifr_count_constraint_violations(pred, pc.events, hand_side=side, severity="hard")
        sv += ifr_count_constraint_violations(pred, pc.events, hand_side=side, severity="soft")
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {"gm": general_match_rate(y, p), "tol1": tolerance_match_rate(y, p, 1),
            "hard_violations": hv, "soft_violations": sv, "samples": int(len(y))}


def ifr_tune(model, val_pieces, side, prior):
    from pig_pipeline import HybridDecodeConfig

    if not val_pieces:
        return HybridDecodeConfig(soft_log_penalty=-2.5), pd.DataFrame()
    return ifr_recommend_decode_config(
        model, val_pieces, hand_side=side, transition_log_prior=prior, predict_fn=_probs,
    )


# ==========================================================================
# 主流程
# ==========================================================================
all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
if not all_files:
    raise SystemExit(f"找不到資料集：{folder_path}（可設環境變數 PIANO_FINGERING_DATASET_DIR）")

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
print(f"訓練曲檔 {len(train_files)} | 驗證曲檔 {len(val_files)}")
print("對照組：pitch_difference.py 的 PdF（同架構，pitch-difference 輸入）raw=64.08% / +IFR=65.30%")
print("        bilstm_new.py 10 維特徵 baseline：raw=66.44%（見 docs/model_comparison_2026-07-31.md）")

rows: list[dict] = []
ifr_rows: list[dict] = []

for hand_name, cfg in hand_map.items():
    side, channel = cfg["side"], cfg["channel"]
    print(f"\n===== RawPitch / {hand_name} =====")

    base_train = collect_piece_sequences(train_files, channel)
    base_val = collect_piece_sequences(val_files, channel)
    base_test = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

    vocab = build_pitch_vocab([raw_pitch_sequence(p.events) for p in base_train])
    vocab_size = len(vocab) + 2
    print(f"  raw-pitch 詞表大小：{len(vocab)}（+PAD/UNK = {vocab_size}）")

    train_pieces = to_pitch_pieces(base_train, vocab)
    val_pieces = to_pitch_pieces(base_val, vocab)
    test_pieces = {c: to_pitch_pieces(v, vocab) for c, v in base_test.items()}

    labels = np.concatenate([p.y for p in train_pieces])
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(labels), cw)}
    train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
    val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=ES_PATIENCE, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5),
    ]

    model = build_rawpitch_bilstm(vocab_size)
    model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, verbose=2, callbacks=callbacks)

    prior = build_transition_prior(train_pieces)
    best_cfg, sweep_df = ifr_tune(model, val_pieces, side, prior)
    save_csv_safe(sweep_df, os.path.join(output_dir, f"rawpitch_{hand_name.lower()}_decode_sweep.csv"))
    hybrid = DecodePolicy(use_hybrid=True, soft_log_penalty=best_cfg.soft_log_penalty,
                          apply_soft_rules=best_cfg.apply_soft_rules,
                          transition_weight=best_cfg.transition_weight)
    raw = DecodePolicy(use_hybrid=False)
    v_raw = ifr_eval(model, val_pieces, side, raw)
    v_hyb = ifr_eval(model, val_pieces, side, hybrid, prior)
    policy = hybrid if v_hyb["gm"] >= v_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw
    print(f"  驗證集 GM  raw={v_raw['gm']:.4f}  hybrid={v_hyb['gm']:.4f}  -> 採用 {policy.label()}")

    for comp, tp in test_pieces.items():
        if not tp:
            continue
        for mode, pol, pr in (("raw", raw, None), ("adaptive", policy, prior if policy.use_hybrid else None)):
            m = ifr_eval(model, tp, side, pol, pr)
            preds = _per_piece_preds(model, tp, side, pol, pr)
            y_true = np.concatenate([pc.y for pc in tp])
            y_pred = np.concatenate(preds)
            save_and_analyze_results(
                y_true, y_pred, hand_name, comp,
                os.path.join(output_dir, f"rawpitch_{hand_name.lower()}_{comp.lower()}_{mode}_cm.png"),
                f"RawPitch-{mode}",
            )
            ifr = compute_ifr_for_pieces(tp, side, fingering_override=preds)
            rows.append({"model": "RawPitch", "hand": hand_name, "composer": comp, "decode": mode,
                         "gm": float(m["gm"]), "tol1": float(m["tol1"]), "samples": int(m["samples"]),
                         "hard_violations": int(m["hard_violations"]),
                         "soft_violations": int(m["soft_violations"]),
                         "strategy": policy.label() if mode == "adaptive" else "raw"})
            ifr_rows.append({"model": "RawPitch", "hand": hand_name, "composer": comp, "decode": mode,
                             "ifr": float(ifr["ifr"]), "incapable": int(ifr["incapable"]),
                             "transitions": int(ifr["transitions"])})
    model.save(os.path.join(checkpoint_dir, f"rawpitch_{hand_name.lower()}_full.keras"))

    df = pd.DataFrame(rows)
    save_csv_safe(df, os.path.join(output_dir, "raw_pitch_baseline_results.csv"))
    save_csv_safe(pd.DataFrame(ifr_rows), os.path.join(output_dir, "raw_pitch_baseline_ifr.csv"))
    print("\n=== 目前加權平均 GM（依樣本數） ===")
    for (mdl, dec), sub in df.groupby(["model", "decode"]):
        wgm = float((sub["gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"  {mdl:>9s} [{dec:>8s}] : {wgm:.4%}  (n={int(sub['samples'].sum())})")

print("\n完成。結果 CSV 見 outputs_raw_pitch_baseline/。")
print("比較方式：這裡的 RawPitch 分數 vs pitch_difference.py 的 PdF 分數（同架構、同方法學），")
print("兩者之差才是「單獨換成 pitch-difference 輸入」的乾淨效應，不含 10 維特徵→1 維 token 的混淆。")

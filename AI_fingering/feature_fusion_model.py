"""下一步 Step 2：把 pitch-difference 當成「疊加的第 11 維特徵」，不是拿去取代
現有的 10 維特徵。

背景
----
`docs/followup_ablation_2026-09-16.md` 證實：(a) pitch-difference 用類別型
embedding 編碼時，帶來 +20pt 級的巨大增益（同架構下 PdF 64.08% vs RawPitch
43.95%）；(b) 但不管哪種編碼，pitch-difference 單獨作為輸入都還沒贏過本專案
10 維工程特徵 baseline（66.44%）。這代表兩者手上的訊號不是完全互斥——與其
讓它們互相取代、搶同一個輸入槽，不如讓模型同時看到兩者，截長補短。

架構
----
雙輸入：
  cont_in (T, 10)  既有 10 維工程特徵（pig_pipeline.build_note_features，
                   跟 bilstm_new.py 完全相同），走 Masking(mask_value=0.0)。
  tok_in  (T, 1)   pitch-difference token（論文公式 1，跟 pitch_difference.py
                   的 PdF 完全相同的建法/詞表，訓練集詞表），走
                   Embedding(mask_zero=True)。
兩分支在時間軸每一步 concat 成 (10+EMB_DIM) 維，接上跟 bilstm_new.py /
pitch_difference.py 相同的 BiLSTM(128→64) 骨幹 → Dense(5) softmax。

解碼沿用本專案既有方法學：驗證集在 raw／PianoPlayer hybrid／IFR hybrid 三者
間選最佳（須明顯優於 raw），跟 `bilstm_new.py`（66.44%）、`pitch_difference.py`
的 PdF（64.08~65.30%）放在同一個固定切分下直接比較。

用法：python feature_fusion_model.py
輸出：outputs_feature_fusion/、checkpoints_feature_fusion/
"""

from __future__ import annotations

import glob
import os
import random
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.utils import class_weight
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from bilstm_common import (
    DecodePolicy,
    PieceBatchGenerator,
    evaluate_with_policy,
    policy_to_config,
    predict_piece_probs,
    save_and_analyze_results,
    save_csv_safe,
    tune_hand_decode_config,
)
from ifr_rules import ifr_count_constraint_violations, ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import (
    HybridDecodeConfig,
    NUM_FEATURES,
    PieceData,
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
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles",
    ),
)
checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_feature_fusion")
output_dir = os.path.join(os.getcwd(), "outputs_feature_fusion")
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
# pitch-difference token（論文公式 1，與 pitch_difference.py 逐行相同的重製，
# 不 import 該檔避免觸發它的訓練主流程）
# ==========================================================================
def pitch_difference_sequence(events) -> np.ndarray:
    n = len(events)
    d = np.zeros(n, dtype=np.int64)
    for t, e in enumerate(events):
        poly = e.n_in_chord if e.is_chord else 0
        if t == 0:
            d[t] = poly * 100
            continue
        diff = int(e.midi) - int(events[t - 1].midi)
        if abs(diff) >= 12:
            d[t] = 80 * (1 if diff > 0 else -1)
        else:
            d[t] = diff + poly * 100
    return d


def build_pdf_vocab(pdf_seqs) -> dict[int, int]:
    vals = sorted({int(v) for seq in pdf_seqs for v in seq})
    return {v: i + 2 for i, v in enumerate(vals)}


def _encode(seq: np.ndarray, vocab: dict[int, int]) -> np.ndarray:
    return np.array([vocab.get(int(v), UNK_ID) for v in seq], dtype=np.float32)


def to_fusion_pieces(pieces: list[PieceData], vocab: dict[int, int]) -> list[PieceData]:
    """X 從 (T,10) 擴成 (T,11)：前 10 欄不變（既有工程特徵），第 11 欄是
    pitch-difference token id。padding 時第 11 欄也會是 0，跟前 10 欄的
    padding 慣例一致；token id 只從 2 開始（0=PAD、1=UNK），所以真實時間步
    第 11 欄必為 >=1，跟前 10 欄「全零才算 padding」的判斷不衝突，反而讓
    Masking 判斷更可靠（前 10 欄剛好全零的罕見真實音符，發生機率極低，
    現有 10 維 baseline 早就承擔同樣風險，這裡沒有讓它變得更糟）。
    """
    out: list[PieceData] = []
    for p in pieces:
        toks = _encode(pitch_difference_sequence(p.events), vocab)[:, None]  # (T,1)
        X = np.concatenate([p.X, toks], axis=1).astype(np.float32)  # (T,11)
        out.append(PieceData(file_path=p.file_path, piece_id=p.piece_id, X=X, y=p.y, events=p.events))
    return out


class FusionBatchGenerator(PieceBatchGenerator):
    """跟 PieceBatchGenerator 共用同一套排序/分桶/padding 邏輯，只在最後把
    合併的 (B,T,11) 陣列拆成雙輸入 [cont(B,T,10), tok(B,T,1)]。
    """

    def __getitem__(self, idx: int):
        X, y, sample_weight = super().__getitem__(idx)
        # Keras 3 的 PyDataset->tf.data 轉換對 list 形式的多輸入 x 會丟
        # "output_signature must contain tf.TypeSpec" 錯誤，須回傳 tuple。
        return (X[..., :NUM_FEATURES], X[..., NUM_FEATURES:]), y, sample_weight


# ==========================================================================
# 模型：雙輸入，10 維連續特徵 + pitch-difference embedding，concat 後接
# 跟 bilstm_new.py / pitch_difference.py 相同的 BiLSTM(128→64) 骨幹
# ==========================================================================
def _squeeze_tokens(z):
    return tf.cast(tf.squeeze(z, axis=-1), tf.int32)


def build_fusion_model(vocab_size: int) -> tf.keras.Model:
    cont_in = layers.Input(shape=(None, NUM_FEATURES), name="cont")
    tok_in = layers.Input(shape=(None, 1), name="tok")

    cont = layers.Masking(mask_value=0.0)(cont_in)
    tok = layers.Lambda(_squeeze_tokens, name="tok_ids")(tok_in)
    emb = layers.Embedding(vocab_size, EMB_DIM, mask_zero=True)(tok)

    x = layers.Concatenate()([cont, emb])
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

    m = tf.keras.Model([cont_in, tok_in], out, name="FeatureFusion")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
    return m


# ==========================================================================
# 解碼：raw／PianoPlayer hybrid／IFR hybrid 三選一（跟 baseline_kfold35_ifr.py
# 相同的選策略邏輯），因為這個模型同時具備兩種特徵，不預設哪種解碼比較搭。
# 兩支 predict_piece_probs / tune_hand_decode_config 系列函式吃 (model, piece)
# -> model.predict(piece.X[None,...])，雙輸入模型改吃 [piece.Xa[None,...],
# piece.Xb[None,...]]，所以這裡自帶一份 predict 包裝，不直接重用 bilstm_common
# 的版本。
# ==========================================================================
def _predict_probs(model, piece: PieceData) -> np.ndarray:
    cont = piece.X[np.newaxis, :, :NUM_FEATURES]
    tok = piece.X[np.newaxis, :, NUM_FEATURES:]
    return model.predict([cont, tok], verbose=0)[0][: len(piece.y)]


def _decode(probs, piece, side, policy: DecodePolicy, prior, use_ifr: bool):
    if not policy.use_hybrid:
        return np.argmax(probs, axis=1)
    if use_ifr:
        return ifr_viterbi_hybrid_decode(probs, piece.events, hand_side=side,
                                         decode_config=policy_to_config(policy), transition_log_prior=prior)
    from pig_pipeline import viterbi_hybrid_decode
    return viterbi_hybrid_decode(probs, piece.events, hand_side=side,
                                 decode_config=policy_to_config(policy), transition_log_prior=prior)


def _eval(model, pieces, side, policy, prior, use_ifr) -> dict:
    if not pieces:
        return {"gm": 0.0, "tol1": 0.0, "hard_violations": 0, "soft_violations": 0, "samples": 0}
    ys, ps, hv, sv = [], [], 0, 0
    for pc in pieces:
        pred = _decode(_predict_probs(model, pc), pc, side, policy, prior, use_ifr)
        ys.append(pc.y)
        ps.append(pred)
        hv += ifr_count_constraint_violations(pred, pc.events, hand_side=side, severity="hard")
        sv += ifr_count_constraint_violations(pred, pc.events, hand_side=side, severity="soft")
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {"gm": general_match_rate(y, p), "tol1": tolerance_match_rate(y, p, 1),
            "hard_violations": hv, "soft_violations": sv, "samples": int(len(y))}


def _tune_pp(model, val_pieces, side, prior):
    if not val_pieces:
        return HybridDecodeConfig(soft_log_penalty=-2.5), pd.DataFrame()
    return tune_hand_decode_config(_FusionModelAdapter(model), val_pieces, side, prior)


def _tune_ifr(model, val_pieces, side, prior):
    if not val_pieces:
        return HybridDecodeConfig(soft_log_penalty=-2.5), pd.DataFrame()
    return ifr_recommend_decode_config(model, val_pieces, hand_side=side, transition_log_prior=prior,
                                       predict_fn=_predict_probs)


class _FusionModelAdapter:
    """`bilstm_common.tune_hand_decode_config` / `evaluate_with_policy` 內部呼叫
    `predict_piece_probs(model, piece)`，簽章是單輸入 `model.predict(piece.X[None,...])`。
    包一層讓雙輸入模型也能被這兩支既有工具函式呼叫，不用另外重寫一份搜尋邏輯。
    """

    def __init__(self, model):
        self._model = model

    def predict(self, x, verbose=0):
        cont, tok = x[..., :NUM_FEATURES], x[..., NUM_FEATURES:]
        return self._model.predict([cont, tok], verbose=verbose)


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
print("對照：bilstm_new.py 10 維特徵 baseline raw=66.44%；pitch_difference.py PdF raw=64.08%/+IFR=65.30%")

rows: list[dict] = []

for hand_name, cfg in hand_map.items():
    side, channel = cfg["side"], cfg["channel"]
    print(f"\n===== FeatureFusion / {hand_name} =====")

    base_train = collect_piece_sequences(train_files, channel)
    base_val = collect_piece_sequences(val_files, channel)
    base_test = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

    vocab = build_pdf_vocab([pitch_difference_sequence(p.events) for p in base_train])
    vocab_size = len(vocab) + 2
    print(f"  pitch-difference 詞表大小：{len(vocab)}（+PAD/UNK = {vocab_size}）")

    train_pieces = to_fusion_pieces(base_train, vocab)
    val_pieces = to_fusion_pieces(base_val, vocab)
    test_pieces = {c: to_fusion_pieces(v, vocab) for c, v in base_test.items()}

    labels = np.concatenate([p.y for p in train_pieces])
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(labels), cw)}
    train_gen = FusionBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
    val_gen = FusionBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=ES_PATIENCE, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5),
    ]

    model = build_fusion_model(vocab_size)
    model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, verbose=2, callbacks=callbacks)

    prior = build_transition_prior(train_pieces)
    raw = DecodePolicy(use_hybrid=False)
    val_raw = _eval(model, val_pieces, side, raw, prior, use_ifr=False)

    pp_cfg, pp_sweep = _tune_pp(model, val_pieces, side, prior)
    pp_hybrid = DecodePolicy(use_hybrid=True, soft_log_penalty=pp_cfg.soft_log_penalty,
                             apply_soft_rules=pp_cfg.apply_soft_rules, transition_weight=pp_cfg.transition_weight)
    val_pp = _eval(model, val_pieces, side, pp_hybrid, prior, use_ifr=False)

    ifr_cfg, ifr_sweep = _tune_ifr(model, val_pieces, side, prior)
    ifr_hybrid = DecodePolicy(use_hybrid=True, soft_log_penalty=ifr_cfg.soft_log_penalty,
                              apply_soft_rules=ifr_cfg.apply_soft_rules, transition_weight=ifr_cfg.transition_weight)
    val_ifr = _eval(model, val_pieces, side, ifr_hybrid, prior, use_ifr=True)

    save_csv_safe(pp_sweep, os.path.join(output_dir, f"fusion_{hand_name.lower()}_pp_sweep.csv"))
    save_csv_safe(ifr_sweep, os.path.join(output_dir, f"fusion_{hand_name.lower()}_ifr_sweep.csv"))

    candidates = [("raw", raw, val_raw["gm"], False)]
    if val_pp["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN:
        candidates.append(("pp_hybrid", pp_hybrid, val_pp["gm"], False))
    if val_ifr["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN:
        candidates.append(("ifr_hybrid", ifr_hybrid, val_ifr["gm"], True))
    chosen_name, chosen_policy, chosen_val_gm, chosen_is_ifr = max(candidates, key=lambda c: c[2])
    print(f"  驗證集 GM  raw={val_raw['gm']:.4f}  pp_hybrid={val_pp['gm']:.4f}  ifr_hybrid={val_ifr['gm']:.4f}"
          f"  -> 採用 {chosen_name}")

    for comp, tp in test_pieces.items():
        if not tp:
            continue
        m_raw = _eval(model, tp, side, raw, None, use_ifr=False)
        m_chosen = _eval(model, tp, side, chosen_policy, prior if chosen_policy.use_hybrid else None, chosen_is_ifr)
        print(f"  {comp}: raw={m_raw['gm']:.4f}  {chosen_name}={m_chosen['gm']:.4f}  (n={m_chosen['samples']})")

        for mode, m, pol, use_ifr in (("raw", m_raw, raw, False), ("adaptive", m_chosen, chosen_policy, chosen_is_ifr)):
            ys, ps = [], []
            for pc in tp:
                pred = _decode(_predict_probs(model, pc), pc, side, pol,
                               prior if (mode == "adaptive" and pol.use_hybrid) else None, use_ifr)
                ys.append(pc.y); ps.append(pred)
            y_true, y_pred = np.concatenate(ys), np.concatenate(ps)
            save_and_analyze_results(
                y_true, y_pred, hand_name, comp,
                os.path.join(output_dir, f"fusion_{hand_name.lower()}_{comp.lower()}_{mode}_cm.png"),
                f"FeatureFusion-{mode}",
            )
            rows.append({"model": "FeatureFusion", "hand": hand_name, "composer": comp, "decode": mode,
                         "gm": float(m["gm"]), "tol1": float(m["tol1"]), "samples": int(m["samples"]),
                         "hard_violations": int(m["hard_violations"]), "soft_violations": int(m["soft_violations"]),
                         "strategy": chosen_name if mode == "adaptive" else "raw"})

    model.save(os.path.join(checkpoint_dir, f"fusion_{hand_name.lower()}_full.keras"))

    df = pd.DataFrame(rows)
    save_csv_safe(df, os.path.join(output_dir, "feature_fusion_results.csv"))
    print("\n=== 目前加權平均 GM（依樣本數） ===")
    for (mdl, dec), sub in df.groupby(["model", "decode"]):
        wgm = float((sub["gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"  {mdl:>13s} [{dec:>8s}] : {wgm:.4%}  (n={int(sub['samples'].sum())})")

print("\n完成。結果 CSV 見 outputs_feature_fusion/。")

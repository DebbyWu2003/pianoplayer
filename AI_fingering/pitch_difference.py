"""消融實驗補充（2026-09-10）：pitch-difference 輸入表示法重現實驗。

回應 `docs/pitch_difference_model_analysis_2026-09-10.md` §5.4.5 的建議 1、2：
把 Guan & Zhao (2022, *Estimation of Playable Piano Fingering by Pitch-difference
Fingering Matching Model*, EURASIP JASMP / arXiv:2108.09058) 的兩個關鍵設計搬進
本專案的全曲 BiLSTM pipeline。其餘一切（train/val/test 切分、10 類別權重、
PieceBatchGenerator、「驗證集聯合搜尋解碼策略 → 明顯優於 raw 才採用」的方法學、
GM / 違規 / 論文 IFR 指標）都與 `bilstm_new.py` / `other_models.py` 完全一致，
唯一變數是**分類器的輸入表示法**與（變體 B）**輸出端的手指轉移層**。

變體
----
PdF     論文公式 (1) 的 pitch-difference token 序列 → Embedding → 全曲 BiLSTM
        （128→64，與 bilstm_common.build_full_sequence_bilstm 同骨幹）→ 逐音 softmax。
        對應 §5.4.5 建議 1 —— 論文自報最大單一因素（Mgen +11~13pt）。輸入空間
        會從數百種音符組合塌縮成約 100 種 pitch-difference token（見論文 §4.3.1）。

PdF_WT  同上輸入，但 BiLSTM 之上接一個「方向相依的可學習手指轉移層」：4 個
        5×5 轉移矩陣，依 `pig_pipeline.direction_bucket`（0=和弦 1=左移 2=同位 3=右移）
        選用，以線性鏈 CRF 的 log-likelihood 訓練、direction-split Viterbi 解碼。
        對應 §5.4.5 建議 2（論文 +5pt）。論文 §4.3.3 指出方向拆分的轉移層優於
        「不分方向」的 CRF —— 本變體正是那個對照的可訓練實作。

解碼
----
raw       PdF 為純 argmax；PdF_WT 為 direction-split Viterbi。
adaptive  疊論文 IFR / Table 1 規則的 hybrid Viterbi（`ifr_rules`），在驗證集上
          聯合搜尋 soft penalty / transition_weight，只有明顯優於 raw（+0.2pt）
          才採用，否則退回 raw —— 與 `bilstm_new.py` 相同。PdF_WT 另外用驗證集
          決定要不要在 Viterbi 疊 IFR HARD 遮罩（保證可彈性，論文 IFR→0 的做法）。

規則式資料擴增（2026-09-14 補）
------------------------------
加 "aug" 參數時，在 base_train（vocab 建立前）併入 `augment_data.py` 合成的
音階／琶音／和弦練習曲（PianoPlayer 規則引擎標註指法），對應
`pitch_difference_model_analysis_2026-09-10.md` §7 建議 1／論文差異點 3 的
擴增集部分。val/test 集不變，仍只用真實 PIG 資料，避免評測失真。輸出目錄另存
`outputs_pitch_difference_aug/`，不覆蓋既有（無擴增）結果。**結果是負的
（GM 掉 0.4~1.3pt），懷疑是 PianoPlayer 標籤品質不佳所致，見下方 aug_markov。**

論文式資料擴增（2026-09-23 補，忠實重現版）
------------------------------------------
加 "aug_markov" 參數時，改用 `augment_data_markov.py`——直接從 PIG **訓練集**
統計指法轉移頻率分佈（依論文附錄描述：分上行/下行/和弦，頻率>5%才保留），
建轉移機率表後取樣生成 50 段合成序列，是論文方法的忠實重現（"aug" 用的是
本專案自己設計、跟論文不同的音階/琶音生成法）。輸出目錄另存
`outputs_pitch_difference_aug_markov/`。"aug" 跟 "aug_markov" 互斥，不要同時給。

論文公式 (1) 的重建
-------------------
    d(1) = n·100
    d(t) = (x(t) − x(t−1)) + n·100      若 |x(t) − x(t−1)| < 12（一個八度內）
    d(t) = 80·sgn(x(t) − x(t−1))        若 |x(t) − x(t−1)| ≥ 12（跳進，只留方向）
  x(t) = 第 t 個音的 MIDI（音符依 (onset, 音高) 展開，和弦內由低到高，
         沿用 pig_pipeline 既有排序）；n = 與該音同 onset 的音數（單音為 0，
         論文用 n·100 分隔不同大小的和弦）。序列長度補到與指法等長（t=1 補位）。

用法
----
  python pitch_difference.py                # 兩個變體都跑
  python pitch_difference.py PdF             # 只跑 PdF
  python pitch_difference.py PdF_WT
  python pitch_difference.py PdF_WT aug      # 加規則式資料擴增（本專案自製版，訓練集才加）
  python pitch_difference.py PdF aug_markov  # 加論文式資料擴增（忠實重現版，訓練集才加）

不修改任何既有檔案。`checkpoints_pitch_difference/` 與 `outputs_pitch_difference/`
已被 `.gitignore` 的 `checkpoints_*` / `outputs_*` 規則涵蓋。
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
from ifr_rules import (
    compute_ifr_for_pieces,
    ifr_count_constraint_violations,
    ifr_recommend_decode_config,
    ifr_transition_rule_severity,
    ifr_viterbi_hybrid_decode,
)
from pig_pipeline import (
    HybridDecodeConfig,
    RuleSeverity,
    build_transition_prior,
    collect_piece_sequences,
    direction_bucket,
    general_match_rate,
    hand_size_factor,
    PieceData,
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
AUGMENT = "aug" in sys.argv[1:]
AUGMENT_MARKOV = "aug_markov" in sys.argv[1:]
AUGMENT_MARKOV_NOFILTER = "aug_markov_nofilter" in sys.argv[1:]  # 2026-09-23：關閉論文的「頻率>5%」篩選
_aug_suffix = ("_aug" if AUGMENT else
               ("_aug_markov_nofilter" if AUGMENT_MARKOV_NOFILTER else
                ("_aug_markov" if AUGMENT_MARKOV else "")))

checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_pitch_difference" + _aug_suffix)
output_dir = os.path.join(os.getcwd(), "outputs_pitch_difference" + _aug_suffix)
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
N_BUCKETS = 4  # direction_bucket: 0=chord, 1=left, 2=same, 3=right


# ==========================================================================
# 論文公式 (1)：pitch-difference 序列
# ==========================================================================
def pitch_difference_sequence(events) -> np.ndarray:
    """把 NoteEvent 序列轉成論文 Table/Formula (1) 的整數 pitch-difference 序列。

    回傳長度 == len(events) 的 int64 陣列（t=1 依論文補位）。
    """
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
    """從訓練集的 pitch-difference 值建詞表：0=PAD、1=UNK、其餘由小到大 2..V+1。"""
    vals = sorted({int(v) for seq in pdf_seqs for v in seq})
    return {v: i + 2 for i, v in enumerate(vals)}


def _encode(seq: np.ndarray, vocab: dict[int, int]) -> np.ndarray:
    return np.array([vocab.get(int(v), UNK_ID) for v in seq], dtype=np.float32)


def to_pdf_pieces(pieces: list[PieceData], vocab: dict[int, int], with_bucket: bool) -> list[PieceData]:
    """把每首曲的 X 換成 pitch-difference token（PdF：(T,1)；PdF_WT：(T,2) = [token, bucket+1]）。

    y / events / piece_id / file_path 原封不動 —— 解碼與評估仍走 events，與 baseline 一致。
    """
    out: list[PieceData] = []
    for p in pieces:
        toks = _encode(pitch_difference_sequence(p.events), vocab)  # (T,)
        if with_bucket:
            buckets = np.zeros(len(p.events), dtype=np.float32)
            for t in range(1, len(p.events)):
                buckets[t] = direction_bucket(p.events[t - 1], p.events[t]) + 1  # 1..4；0 保留給 padding
            X = np.stack([toks, buckets], axis=1)
        else:
            X = toks[:, None]
        out.append(PieceData(file_path=p.file_path, piece_id=p.piece_id, X=X.astype(np.float32), y=p.y, events=p.events))
    return out


def piece_buckets(events) -> np.ndarray:
    b = np.zeros(len(events), dtype=np.int64)
    for t in range(1, len(events)):
        b[t] = direction_bucket(events[t - 1], events[t])
    return b


def ifr_hard_mask(events, hand_side: str) -> np.ndarray:
    """(T,5,5) 布林：mask[t,fa,fb]=True 表示 fa→fb 在 t 這步被論文 Table 1 判為 HARD。"""
    hf = hand_size_factor("M")
    m = np.zeros((len(events), 5, 5), dtype=bool)
    for t in range(1, len(events)):
        for fa in range(5):
            for fb in range(5):
                if ifr_transition_rule_severity(fa + 1, fb + 1, events[t - 1], events[t], hf, hand_side) == RuleSeverity.HARD:
                    m[t, fa, fb] = True
    return m


# ==========================================================================
# 變體 A：pitch-difference 輸入 + 全曲 BiLSTM
# ==========================================================================
def _squeeze_tokens(z):
    """(B,T,1) float -> (B,T) int32，供 Embedding 使用（比照 transformer_variants._pad_mask 的 Lambda 用法）。"""
    return tf.cast(tf.squeeze(z, axis=-1), tf.int32)


def build_pdf_bilstm(vocab_size: int) -> tf.keras.Model:
    inp = layers.Input(shape=(None, 1))
    x = layers.Lambda(_squeeze_tokens, name="tokens")(inp)   # (B,T,1) -> (B,T) int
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
    m = tf.keras.Model(inp, out, name="PdF")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
              metrics=["accuracy"], weighted_metrics=["accuracy"])
    return m


# ==========================================================================
# 變體 B：方向相依的可學習手指轉移層（線性鏈 CRF，per-step 轉移矩陣）
# ==========================================================================
def dir_crf_nll(unary, tags, mask, buckets, transitions):
    """unary (B,T,K) / tags (B,T) / mask (B,T) / buckets (B,T) in 0..Nb-1 / transitions (Nb,K,K)。"""
    b = tf.shape(unary)[0]
    t = tf.shape(unary)[1]
    tags = tf.cast(tags, tf.int32)
    mask = tf.cast(mask, unary.dtype)

    ii = tf.stack([tf.repeat(tf.range(b), t), tf.tile(tf.range(t), [b]), tf.reshape(tags, [-1])], axis=1)
    unary_score = tf.reduce_sum(tf.reshape(tf.gather_nd(unary, ii), [b, t]) * mask, axis=1)

    prev, curr = tags[:, :-1], tags[:, 1:]
    bk = buckets[:, 1:]
    tr_idx = tf.stack([tf.reshape(bk, [-1]), tf.reshape(prev, [-1]), tf.reshape(curr, [-1])], axis=1)
    tr_score = tf.reshape(tf.gather_nd(transitions, tr_idx), [b, t - 1])
    tr_mask = mask[:, 1:] * mask[:, :-1]
    tr_score = tf.reduce_sum(tr_score * tr_mask, axis=1)
    seq_score = unary_score + tr_score

    unary_tm = tf.transpose(unary, [1, 0, 2])                       # (T,B,K)
    mask_tm = tf.transpose(mask, [1, 0])                            # (T,B)
    tr_tm = tf.transpose(tf.gather(transitions, buckets), [1, 0, 2, 3])  # (T,B,K,K)

    def step(alphas, elems):
        emit_i, m_i, tr_i = elems
        scores = alphas[:, :, tf.newaxis] + tr_i + emit_i[:, tf.newaxis, :]
        new_alphas = tf.reduce_logsumexp(scores, axis=1)
        m_i = m_i[:, tf.newaxis]
        return m_i * new_alphas + (1.0 - m_i) * alphas

    alphas = tf.scan(step, (unary_tm[1:], mask_tm[1:], tr_tm[1:]), initializer=unary_tm[0])
    log_z = tf.reduce_logsumexp(alphas[-1], axis=1)
    return tf.reduce_mean(log_z - seq_score)


def dir_crf_viterbi(unary: np.ndarray, buckets: np.ndarray, transitions: np.ndarray,
                    hard_mask: np.ndarray | None = None) -> np.ndarray:
    t_len, k = unary.shape
    if t_len == 1:
        return np.array([int(np.argmax(unary[0]))], dtype=np.int64)
    dp = unary[0].copy()
    back = np.zeros((t_len, k), dtype=np.int64)
    for i in range(1, t_len):
        tr = transitions[int(buckets[i])].astype(np.float64).copy()
        if hard_mask is not None:
            tr[hard_mask[i]] = -1e15
        scores = dp[:, None] + tr + unary[i][None, :]
        back[i] = np.argmax(scores, axis=0)
        dp = np.max(scores, axis=0)
    path = np.zeros(t_len, dtype=np.int64)
    path[-1] = int(np.argmax(dp))
    for i in range(t_len - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


class PdfBiLSTMDirCRF(tf.keras.Model):
    """BiLSTM 主幹 + 4×(5×5) 方向相依轉移矩陣，以線性鏈 CRF log-likelihood 訓練。

    比照 other_models.BiLSTMCRF：CRF 為序列層級目標，逐音 class weight 不套用
    （generator 仍會傳 sample_weight，train_step 直接忽略）。
    """

    def __init__(self, vocab_size: int, n_tags: int = 5, **kw):
        super().__init__(**kw)
        self.emb = layers.Embedding(vocab_size, EMB_DIM, mask_zero=True)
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
            name="dir_transitions", shape=(N_BUCKETS, n_tags, n_tags),
            initializer="glorot_uniform", trainable=True,
        )
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")

    @property
    def metrics(self):
        # Keras 3 需要透過 self.metrics 公開自訂的 loss tracker，否則 fit()
        # 回報的 loss/val_loss 會固定顯示 0（EarlyStopping 因此在第 1 epoch
        # 就誤判「已是最佳」並提前停止、回復到幾乎未訓練的權重）。
        return [self.loss_tracker]

    def call(self, x, training=False):
        tok = tf.cast(x[..., 0], tf.int32)
        h = self.emb(tok)
        h = self.dp1(self.ln1(self.bi1(h)), training=training)
        h = self.dp2(self.ln2(self.bi2(h)), training=training)
        h = self.dense(h)
        return self.unary(h)  # (B,T,K) logits

    def _unpack(self, data):
        x, y = data[0], data[1]
        tok = x[..., 0]
        buckets = tf.cast(x[..., 1], tf.int32)
        buckets = tf.clip_by_value(buckets - 1, 0, N_BUCKETS - 1)      # (B,T) 1..4 -> 0..3
        mask = tf.cast(tf.not_equal(tok, 0.0), tf.float32)
        return x, y, mask, buckets

    def train_step(self, data):
        x, y, mask, buckets = self._unpack(data)
        with tf.GradientTape() as tape:
            unary = self(x, training=True)
            loss = dir_crf_nll(unary, y, mask, buckets, self.transitions)
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    def test_step(self, data):
        x, y, mask, buckets = self._unpack(data)
        unary = self(x, training=False)
        loss = dir_crf_nll(unary, y, mask, buckets, self.transitions)
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}


# ==========================================================================
# 解碼 / 評估工具（IFR 規則版，predict_fn 走全序列單曲推論）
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
    if not val_pieces:
        return HybridDecodeConfig(soft_log_penalty=-2.5), pd.DataFrame()
    return ifr_recommend_decode_config(
        model, val_pieces, hand_side=side, transition_log_prior=prior, predict_fn=_probs,
    )


def eval_dir_crf(model, pieces, side, apply_ifr_hard: bool):
    """回傳 (y_true, y_pred, per_piece_preds)。"""
    tr = model.transitions.numpy()
    ys, ps, preds = [], [], []
    for pc in pieces:
        unary = model(pc.X[np.newaxis, ...], training=False).numpy()[0][: len(pc.y)]
        hm = ifr_hard_mask(pc.events, side) if apply_ifr_hard else None
        pred = dir_crf_viterbi(unary, piece_buckets(pc.events), tr, hm)
        ys.append(pc.y)
        ps.append(pred)
        preds.append(pred)
    if not ys:
        return np.empty(0, np.int64), np.empty(0, np.int64), []
    return np.concatenate(ys), np.concatenate(ps), preds


# ==========================================================================
# 主流程
# ==========================================================================
MODELS = ["PdF", "PdF_WT"]
selected = [m for m in sys.argv[1:] if m in MODELS] or MODELS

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
_aug_label = ("規則式(自製)" if AUGMENT else
              ("論文式(忠實重現,無篩選)" if AUGMENT_MARKOV_NOFILTER else
               ("論文式(忠實重現)" if AUGMENT_MARKOV else "無")))
print(f"訓練曲檔 {len(train_files)} | 驗證曲檔 {len(val_files)} | 變體 {selected} | 資料擴增 {_aug_label}")
print("基準線（bilstm_new.py 全曲 BiLSTM，10 維特徵）：加權平均 GM 約 65.6~66.4%（見 docs/model_comparison_2026-07-31.md）")

rows: list[dict] = []
ifr_rows: list[dict] = []

for name in selected:
    with_bucket = name == "PdF_WT"
    for hand_name, cfg in hand_map.items():
        side, channel = cfg["side"], cfg["channel"]
        print(f"\n===== {name} / {hand_name} =====")

        base_train = collect_piece_sequences(train_files, channel)
        base_val = collect_piece_sequences(val_files, channel)
        base_test = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

        if AUGMENT:
            import augment_data
            aug_pieces = augment_data.build_augmentation_pieces(side)
            print(f"  + 規則式資料擴增：{len(aug_pieces)} 首合成曲目"
                  f"（音階/琶音/和弦，PianoPlayer 規則標註，只加進訓練集）")
            base_train = base_train + aug_pieces
        elif AUGMENT_MARKOV or AUGMENT_MARKOV_NOFILTER:
            import augment_data_markov
            min_freq = 0.0 if AUGMENT_MARKOV_NOFILTER else augment_data_markov.MIN_COND_FREQ
            aug_pieces = augment_data_markov.build_augmentation_pieces(side, base_train, min_freq=min_freq)
            filt_desc = "關閉頻率篩選，保留完整轉移分布" if AUGMENT_MARKOV_NOFILTER else "頻率>5%才保留"
            print(f"  + 論文式資料擴增（忠實重現 Guan & Zhao 2022 附錄的馬可夫鏈統計取樣，{filt_desc}）："
                  f"{len(aug_pieces)} 首合成曲目，從真實 PIG 訓練集統計指法轉移頻率分佈後生成，"
                  f"只加進訓練集")
            base_train = base_train + aug_pieces

        vocab = build_pdf_vocab([pitch_difference_sequence(p.events) for p in base_train])
        vocab_size = len(vocab) + 2
        print(f"  pitch-difference 詞表大小：{len(vocab)}（+PAD/UNK = {vocab_size}）")

        train_pieces = to_pdf_pieces(base_train, vocab, with_bucket)
        val_pieces = to_pdf_pieces(base_val, vocab, with_bucket)
        test_pieces = {c: to_pdf_pieces(v, vocab, with_bucket) for c, v in base_test.items()}

        labels = np.concatenate([p.y for p in train_pieces])
        cw = class_weight.compute_class_weight("balanced", classes=np.unique(labels), y=labels)
        cw_map = {int(c): float(w) for c, w in zip(np.unique(labels), cw)}
        train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
        val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False)
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=ES_PATIENCE, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5),
        ]

        if name == "PdF":
            model = build_pdf_bilstm(vocab_size)
            model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, verbose=2, callbacks=callbacks)

            prior = build_transition_prior(train_pieces)
            best_cfg, sweep_df = ifr_tune(model, val_pieces, side, prior)
            save_csv_safe(sweep_df, os.path.join(output_dir, f"{name}_{hand_name.lower()}_decode_sweep.csv"))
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
                for mode, pol, pr in (("raw", raw, None),
                                      ("adaptive", policy, prior if policy.use_hybrid else None)):
                    m = ifr_eval(model, tp, side, pol, pr)
                    preds = _per_piece_preds(model, tp, side, pol, pr)
                    y_true = np.concatenate([pc.y for pc in tp])
                    y_pred = np.concatenate(preds)
                    save_and_analyze_results(
                        y_true, y_pred, hand_name, comp,
                        os.path.join(output_dir, f"{name}_{hand_name.lower()}_{comp.lower()}_{mode}_cm.png"),
                        f"{name}-{mode}",
                    )
                    ifr = compute_ifr_for_pieces(tp, side, fingering_override=preds)
                    rows.append({"model": name, "hand": hand_name, "composer": comp, "decode": mode,
                                 "gm": float(m["gm"]), "tol1": float(m["tol1"]), "samples": int(m["samples"]),
                                 "hard_violations": int(m["hard_violations"]),
                                 "soft_violations": int(m["soft_violations"]),
                                 "strategy": policy.label() if mode == "adaptive" else "raw"})
                    ifr_rows.append({"model": name, "hand": hand_name, "composer": comp, "decode": mode,
                                     "ifr": float(ifr["ifr"]), "incapable": int(ifr["incapable"]),
                                     "transitions": int(ifr["transitions"])})
            model.save(os.path.join(checkpoint_dir, f"{name}_{hand_name.lower()}_full.keras"))

        else:  # PdF_WT
            model = PdfBiLSTMDirCRF(vocab_size)
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
            model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, verbose=2, callbacks=callbacks)

            val_by_hard = {}
            for apply_hard in (False, True):
                vy, vp, _ = eval_dir_crf(model, val_pieces, side, apply_hard)
                val_by_hard[apply_hard] = general_match_rate(vy, vp) if len(vy) else 0.0
            best_hard = max(val_by_hard, key=val_by_hard.get)
            print(f"  驗證集 GM  dir-crf={val_by_hard[False]:.4f}  dir-crf+IFRhard={val_by_hard[True]:.4f}"
                  f"  -> {'疊 IFR HARD' if best_hard else '不疊'}")

            for comp, tp in test_pieces.items():
                if not tp:
                    continue
                for mode, apply_hard in (("dir_crf", False), ("dir_crf_ifrhard", True)):
                    ty, tpred, preds = eval_dir_crf(model, tp, side, apply_hard)
                    hv = sum(ifr_count_constraint_violations(pr, pc.events, hand_side=side, severity="hard")
                             for pr, pc in zip(preds, tp))
                    ifr = compute_ifr_for_pieces(tp, side, fingering_override=preds)
                    chosen = apply_hard == best_hard
                    save_and_analyze_results(
                        ty, tpred, hand_name, comp,
                        os.path.join(output_dir, f"{name}_{hand_name.lower()}_{comp.lower()}_{mode}_cm.png"),
                        f"{name}-{mode}",
                    )
                    rows.append({"model": name, "hand": hand_name, "composer": comp,
                                 "decode": mode,
                                 "gm": float(general_match_rate(ty, tpred)),
                                 "tol1": float(tolerance_match_rate(ty, tpred, 1)),
                                 "samples": int(len(ty)), "hard_violations": int(hv),
                                 "soft_violations": -1,
                                 "strategy": "validation-chosen" if chosen else "alt"})
                    ifr_rows.append({"model": name, "hand": hand_name, "composer": comp, "decode": mode,
                                     "ifr": float(ifr["ifr"]), "incapable": int(ifr["incapable"]),
                                     "transitions": int(ifr["transitions"])})
            try:
                np.save(os.path.join(checkpoint_dir, f"{name}_{hand_name.lower()}_transitions.npy"),
                        model.transitions.numpy())
                model.save_weights(os.path.join(checkpoint_dir, f"{name}_{hand_name.lower()}.weights.h5"))
            except Exception as e:  # noqa: BLE001
                print("  儲存權重失敗：", e)

    # 每個變體跑完就落地一次，長跑中途也看得到結果
    df = pd.DataFrame(rows)
    save_csv_safe(df, os.path.join(output_dir, "pitch_difference_results.csv"))
    save_csv_safe(pd.DataFrame(ifr_rows), os.path.join(output_dir, "pitch_difference_ifr.csv"))
    print("\n=== 目前加權平均 GM（依樣本數） ===")
    for (mdl, dec), sub in df.groupby(["model", "decode"]):
        wgm = float((sub["gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"  {mdl:>7s} [{dec:>16s}] : {wgm:.4%}  (n={int(sub['samples'].sum())})")

print(f"\n完成。結果 CSV 見 {output_dir}/。")

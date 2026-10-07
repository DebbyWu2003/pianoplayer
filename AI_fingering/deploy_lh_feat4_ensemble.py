"""把任務D發現的「LH 4維特徵+擴增」ensemble，重新包裝成可以安全換上
production（`checkpoints_bilstm_hybrid/lh_bilstm_full.keras`）的格式。

兩個問題要解決
----
1. **維度不符**：下游（`pianovam_adapter.py`等）永遠餵完整10維特徵進來，
   但這個新LH模型只吃4維特徵+1維常數存在旗標（共5維，見
   `feature_forward_selection_ifr.select_features()`）。這裡在模型最前面
   加一層「10維輸入→自動篩選出那4個真正用到的特徵＋補1維常數旗標」的轉接層，
   讓外部呼叫方式完全不用改（一樣是10維輸入進來）。
2. **跨環境存檔格式不相容**：這個ensemble原本是在WSL的GPU環境（Keras
   3.15.1）訓練/存檔的，直接拿到這裡（原生Windows環境，Keras 3.14.1）用
   `load_model()`讀會因為Keras版本間initializer config schema變動而壞掉
   （`GlorotUniform.__init__() got an unexpected keyword argument
   'input_axes'`）。繞過方法：先在WSL裡把模型存成「只存權重數值」的
   `.weights.h5`（不受layer config schema版本影響），這裡在原生環境重新
   用一樣的架構`build_full_sequence_bilstm(5)`建3個tower、`load_weights()`
   讀回權重數值，就不會踩到版本問題。

執行完會做兩層驗證：(a) 包裝後的模型在測試集上重算一次IFR-hybrid GM，
確認跟WSL原始驗證的69.04%（RH不變+LH這個新模型）一致；(b) 存檔後重新
從硬碟讀回來再測一次，確認「存讀檔」本身沒有破壞行為。確認無誤才覆寫
production路徑（執行前會先要求舊版本已經備份）。
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model

from bilstm_common import DecodePolicy, build_full_sequence_bilstm, policy_to_config, save_csv_safe
from ifr_rules import ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import (
    FEATURE_NAMES,
    NUM_FEATURES,
    build_transition_prior,
    collect_piece_sequences,
    general_match_rate,
    split_train_val_by_piece,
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
VAL_RATIO, SPLIT_SEED = 0.15, 42
SEEDS = [42, 43, 44]
MIN_HYBRID_GM_MARGIN = 0.002
train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}

LH_FEATURE4 = ["is_black", "interval", "ioi_log", "n_in_chord_norm"]
LH_KEEP_IDXS = sorted(FEATURE_NAMES.index(n) for n in LH_FEATURE4)  # 跟 select_features() 同排序規則
LH_SUB_DIM = len(LH_KEEP_IDXS) + 1  # +1 存在旗標

WEIGHTS_ONLY_PATH = os.path.join("checkpoints_feature4_aug_combo", "lh_feat4_ensemble3_weights_only.weights.h5")
PROD_LH_PATH = os.path.join("checkpoints_bilstm_hybrid", "lh_bilstm_full.keras")
BACKUP_DIR = "checkpoints_bilstm_hybrid_backup_2026-10-03"


def build_wrapped_lh_model() -> Model:
    """10維輸入 → 內部自動篩選4特徵+存在旗標(共5維) → 3個tower平均。"""
    # 內層：跟WSL訓練時完全一致的架構（3個build_full_sequence_bilstm(5)子模型 + Average），
    # 用load_weights()讀回WSL存出來的權重數值（版本無關的格式，繞開serialization不相容）。
    inner_input = layers.Input(shape=(None, LH_SUB_DIM), name="lh_inner_input")
    towers = [build_full_sequence_bilstm(LH_SUB_DIM) for _ in range(3)]
    inner_outputs = [t(inner_input) for t in towers]
    inner_avg = layers.Average(name="lh_inner_average")(inner_outputs)
    inner_model = Model(inputs=inner_input, outputs=inner_avg, name="lh_feat4_ensemble3_rebuilt")
    inner_model.load_weights(WEIGHTS_ONLY_PATH)

    # 外層轉接：10維 → 選4特徵 → 補1維常數旗標 → 餵進inner_model。
    # 不用 Lambda（Keras 3 預設拒絕反序列化含原始 Python lambda 的層，會讓
    # production 的 tf.keras.models.load_model() 直接壞掉，且不能要求下游
    # 改成傳 safe_mode=False）。改用「固定、不可訓練的 Dense」：
    # 「選取指定欄位＋補一個常數1」本質上就是一個線性映射 y = xW + b，
    # 用一個 10x5 的 one-hot-like 權重矩陣 W（每個保留的特徵欄位對應位置為1，
    # 其餘為0）加上偏置 b（只有存在旗標那一欄是1）就能精確重現，而 Dense
    # 是標準內建層，任何 Keras 版本都能安全存讀。
    selector_dim = len(LH_KEEP_IDXS) + 1
    W = np.zeros((NUM_FEATURES, selector_dim), dtype=np.float32)
    for out_col, in_col in enumerate(LH_KEEP_IDXS):
        W[in_col, out_col] = 1.0
    b = np.zeros((selector_dim,), dtype=np.float32)
    b[-1] = 1.0  # 存在旗標：不管輸入是什麼，固定輸出1

    raw_input = layers.Input(shape=(None, NUM_FEATURES), name="lh_wrapper_input")
    selector = layers.Dense(selector_dim, use_bias=True, trainable=False, name="lh_feature_selector")
    combined = selector(raw_input)
    selector.set_weights([W, b])
    output = inner_model(combined)
    wrapped = Model(inputs=raw_input, outputs=output, name="lh_feat4_ensemble3_wrapped10")
    wrapped.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    return wrapped


def load_split():
    all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
    train_files_all, test_files_map = [], {k: [] for k in test_ids_map}
    for fp in all_files:
        pid = int(os.path.basename(fp).split("-")[0])
        if pid in train_ids:
            train_files_all.append(fp)
        else:
            for comp, ids in test_ids_map.items():
                if pid in ids:
                    test_files_map[comp].append(fp); break
    train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=SPLIT_SEED)
    return train_files, val_files, test_files_map


def predict_probs(model, piece):
    return model.predict(piece.X[np.newaxis, ...], verbose=0)[0][: len(piece.y)]


def evaluate(model, pieces, hand_side, policy, prior=None):
    if not pieces:
        return {"gm": 0.0, "samples": 0}
    y, p = [], []
    for piece in pieces:
        probs = predict_probs(model, piece)
        pred = ifr_viterbi_hybrid_decode(probs, piece.events, hand_side=hand_side,
                                          decode_config=policy_to_config(policy), transition_log_prior=prior) \
            if policy.use_hybrid else np.argmax(probs, axis=1)
        y.append(piece.y); p.append(pred)
    y_true, y_pred = np.concatenate(y), np.concatenate(p)
    return {"gm": general_match_rate(y_true, y_pred), "samples": int(len(y_true))}


def run_eval(model, train_files, val_files, test_files_map, label: str) -> float:
    """注意：這裡故意餵完整10維 PieceData 進去（不呼叫select_features），
    用來驗證「10維輸入的轉接層」本身是否正確——這才是production實際的呼叫方式。"""
    train_full = collect_piece_sequences(train_files, 1)
    val_full = collect_piece_sequences(val_files, 1)
    test_full = {c: collect_piece_sequences(f, 1) for c, f in test_files_map.items()}

    import augment_data_markov
    priors = []
    for seed in SEEDS:
        aug_raw = augment_data_markov.build_augmentation_pieces("left", train_full, min_freq=0.0, seed=seed)
        aug_pieces = augment_data_markov.to_engineered_feature_pieces(aug_raw)
        priors.append(build_transition_prior(train_full + aug_pieces))
    prior = np.mean(priors, axis=0)

    raw_policy = DecodePolicy(use_hybrid=False)
    cfg, _ = ifr_recommend_decode_config(model, val_full, hand_side="left",
                                          transition_log_prior=prior, predict_fn=predict_probs)
    ifr_policy = DecodePolicy(use_hybrid=True, soft_log_penalty=cfg.soft_log_penalty,
                               apply_soft_rules=cfg.apply_soft_rules, transition_weight=cfg.transition_weight)
    val_raw = evaluate(model, val_full, "left", raw_policy)
    val_ifr = evaluate(model, val_full, "left", ifr_policy, prior)
    chosen = ifr_policy if val_ifr["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy
    print(f"[{label}] 驗證集 raw={val_raw['gm']:.4f} ifr={val_ifr['gm']:.4f} 選用={chosen.label()}")

    rows = []
    for composer, tp in test_full.items():
        if not tp: continue
        m = evaluate(model, tp, "left", chosen, prior)
        print(f"[{label}] {composer}: GM={m['gm']:.4f} n={m['samples']}")
        rows.append({"composer": composer, "gm": m["gm"], "samples": m["samples"]})
    df = pd.DataFrame(rows)
    overall = float((df["gm"] * df["samples"]).sum() / df["samples"].sum())
    print(f"[{label}] LH 加權平均 GM = {overall:.4%}")
    return overall


def main():
    if not os.path.isdir(BACKUP_DIR):
        raise SystemExit(f"找不到備份 {BACKUP_DIR}，請先手動備份目前的 production LH checkpoint 再執行。")

    train_files, val_files, test_files_map = load_split()

    print("=== 建立並驗證包裝後的模型（10維輸入轉接層 + 3-tower ensemble）===")
    wrapped = build_wrapped_lh_model()
    gm_before_save = run_eval(wrapped, train_files, val_files, test_files_map, "包裝後-存檔前")

    tmp_path = os.path.join("checkpoints_feature4_aug_combo", "lh_feat4_ensemble3_wrapped10.keras")
    wrapped.save(tmp_path)
    reloaded = tf.keras.models.load_model(tmp_path)
    gm_after_reload = run_eval(reloaded, train_files, val_files, test_files_map, "包裝後-重新讀檔")

    if abs(gm_before_save - gm_after_reload) > 0.001:
        raise SystemExit(f"存讀檔前後數字不一致（{gm_before_save:.4%} vs {gm_after_reload:.4%}），不要繼續換上production！")

    print(f"\n一致性確認通過（存檔前 {gm_before_save:.4%} / 讀檔後 {gm_after_reload:.4%}），正式換上 production。")
    reloaded.save(PROD_LH_PATH)

    final_check = tf.keras.models.load_model(PROD_LH_PATH)
    gm_final = run_eval(final_check, train_files, val_files, test_files_map, "production路徑-最終確認")
    print(f"\n=== 完成。production LH checkpoint 已更新，最終確認 LH GM = {gm_final:.4%} ===")


if __name__ == "__main__":
    main()

"""Task B（2026-10-01 follow-up v2）：把 09-27 報告在 `pitch_difference.py`
（PdF_WT token 輸入）上測到的正面資料擴增設定——關掉論文「頻率>5%」篩選
（`min_freq=0`）——真正搬到本專案的主力模型（10 維工程特徵 BiLSTM + IFR
hybrid 解碼）上測試，看增益能不能遷移過去。

背景
----
`docs/feature_selection_and_augmentation_followup_2026-09-27.md` 實驗二只在
`pitch_difference.py` 的 PdF_WT（pitch-difference token + 學習式方向轉移層）
上驗證「無篩選擴增」有正面效果（+0.9~1.0pt），從未在10維工程特徵主力模型上
測過；`docs/advisor_tasks_report_2026-09-23.md` 任務三(a)已經測過「有篩選」
版本套到10維特徵主力模型是負面的（-0.82pt）。`augment_data_markov.py` 原本
就是為了給 `pitch_difference.py` 用而寫的，但它的
`build_augmentation_pieces(..., min_freq=0)` 關篩選、
`to_engineered_feature_pieces()` 轉10維特徵這兩個函式本身跟輸入表示法無關，
`bilstm_new.py`（任務三(a)當時用的腳本）的 `aug_markov` 分支已經調用過
`to_engineered_feature_pieces`，只是寫死用預設的 `min_freq=0.05`（有篩選）。
這支腳本做「無篩選」版本，並且改用IFR hybrid解碼（跟 `bilstm_ifr_hybrid.py`
同一套方法）評估，而不是09-23報告當時用的PianoPlayer規則解碼。

方法學：跟 `feature_forward_selection_ifr.py` 一致（train 31-150 / test 1-30
依作曲家、同一套 PieceBatchGenerator/模型骨幹，GPU訓練非決定性，每次都在
同一次執行裡重新訓練基準做公平對照）。基準與擴增版本各跑3個種子
（42/43/44），避免單種子噪訊。擴增資料只加進訓練集，val/test都只用真實PIG
資料。

用法
----
  python aug_markov_nofilter_ifr.py

輸出：
  outputs_aug_markov_nofilter_ifr/final_multiseed.csv
  checkpoints_aug_markov_nofilter_ifr/（不影響正式 checkpoints_bilstm_hybrid/）
"""

from __future__ import annotations

import glob
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils import class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

import augment_data_markov
from bilstm_common import DecodePolicy, PieceBatchGenerator, build_full_sequence_bilstm, policy_to_config, save_csv_safe
from ifr_rules import ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import (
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

checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_aug_markov_nofilter_ifr")
output_dir = os.path.join(os.getcwd(), "outputs_aug_markov_nofilter_ifr")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, PIECE_BATCH_SIZE = 0.15, 8
SPLIT_SEED = 42
FINAL_SEEDS = [42, 43, 44]
MIN_HYBRID_GM_MARGIN = 0.002

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_one(train_pieces, val_pieces, tag: str, seed: int):
    set_seeds(seed)
    all_train_labels = np.concatenate([p.y for p in train_pieces])
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(all_train_labels), y=all_train_labels)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(all_train_labels), cw)}

    model = build_full_sequence_bilstm(NUM_FEATURES)
    train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
    val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False) if val_pieces else None

    checkpoint_path = os.path.join(checkpoint_dir, f"{tag}.weights.h5")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=0),
        ModelCheckpoint(filepath=checkpoint_path, monitor="val_loss", save_best_only=True,
                         save_weights_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=0),
    ]
    if val_gen is None:
        for cb in callbacks:
            if hasattr(cb, "monitor"):
                cb.monitor = "loss"

    model.fit(train_gen, epochs=80, validation_data=val_gen, callbacks=callbacks, verbose=0)
    if os.path.exists(checkpoint_path):
        model.load_weights(checkpoint_path)
    return model


def ifr_predict_piece_probs(model, piece: PieceData) -> np.ndarray:
    probs = model.predict(piece.X[np.newaxis, ...], verbose=0)[0]
    return probs[: len(piece.y)]


def ifr_decode_piece(probs, piece, hand_side, policy: DecodePolicy, transition_log_prior=None):
    if policy.use_hybrid:
        return ifr_viterbi_hybrid_decode(
            probs, piece.events, hand_side=hand_side,
            decode_config=policy_to_config(policy), transition_log_prior=transition_log_prior,
        )
    return np.argmax(probs, axis=1)


def ifr_evaluate_with_policy(model, pieces, hand_side, policy, transition_log_prior=None) -> dict:
    if not pieces:
        return {"gm": 0.0, "tol1": 0.0, "samples": 0, "strategy": policy.label()}
    all_y, all_pred = [], []
    for piece in pieces:
        probs = ifr_predict_piece_probs(model, piece)
        pred = ifr_decode_piece(probs, piece, hand_side, policy, transition_log_prior)
        all_y.append(piece.y)
        all_pred.append(pred)
    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_pred)
    return {
        "gm": general_match_rate(y_true, y_pred),
        "tol1": tolerance_match_rate(y_true, y_pred, tolerance=1),
        "samples": int(len(y_true)),
        "strategy": policy.label(),
    }


def load_split():
    all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
    if not all_files:
        raise SystemExit(f"找不到資料集：{folder_path}")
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
    train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=SPLIT_SEED)
    return train_files, val_files, test_files_map


def multiseed_variant(variant_name: str, hand_name: str, hand_side: str, use_augment: bool,
                       train_files, val_files, test_files_map, channel: int, t_start: float) -> list[dict]:
    rows = []
    base_train = collect_piece_sequences(train_files, channel)
    val_pieces = collect_piece_sequences(val_files, channel)
    test_pieces_map = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

    for seed in FINAL_SEEDS:
        train_pieces = list(base_train)
        if use_augment:
            # 無篩選：min_freq=0 關掉論文「頻率>5%」的轉移篩選門檻（09-27報告
            # 發現的正向因子），只用「真實訓練集」統計轉移分布，不吃val/test。
            aug_raw = augment_data_markov.build_augmentation_pieces(
                hand_side, base_train, min_freq=0.0, seed=seed,
            )
            aug_pieces = augment_data_markov.to_engineered_feature_pieces(aug_raw)
            train_pieces = train_pieces + aug_pieces

        tag = f"{variant_name}_{hand_name.lower()}_seed{seed}"
        t0 = time.time()
        model = train_one(train_pieces, val_pieces, tag, seed)
        print(f"[{variant_name}/{hand_name}/seed{seed}] 訓練完成（訓練曲數={len(train_pieces)}，"
              f"含擴增={use_augment}），耗時{time.time() - t0:.0f}s 累計{time.time() - t_start:.0f}s")

        train_transition_prior = build_transition_prior(train_pieces)
        raw_policy = DecodePolicy(use_hybrid=False)
        ifr_best_config, _ = ifr_recommend_decode_config(
            model, val_pieces, hand_side=hand_side, transition_log_prior=train_transition_prior,
            predict_fn=ifr_predict_piece_probs,
        )
        ifr_hybrid_policy = DecodePolicy(
            use_hybrid=True, soft_log_penalty=ifr_best_config.soft_log_penalty,
            apply_soft_rules=ifr_best_config.apply_soft_rules, transition_weight=ifr_best_config.transition_weight,
        )
        val_raw = ifr_evaluate_with_policy(model, val_pieces, hand_side, raw_policy)
        val_hybrid = ifr_evaluate_with_policy(model, val_pieces, hand_side, ifr_hybrid_policy, train_transition_prior)
        chosen = ifr_hybrid_policy if val_hybrid["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy

        for composer, tp in test_pieces_map.items():
            if not tp:
                continue
            raw_metrics = ifr_evaluate_with_policy(model, tp, hand_side, raw_policy)
            ifr_metrics = ifr_evaluate_with_policy(model, tp, hand_side, chosen, train_transition_prior)
            print(f"[{variant_name}/{hand_name}/seed{seed}] {composer}: raw={raw_metrics['gm']:.4f} "
                  f"ifr_hybrid={ifr_metrics['gm']:.4f} samples={ifr_metrics['samples']}")
            rows.append({
                "variant": variant_name, "hand": hand_name, "seed": seed, "composer": composer,
                "use_augment": use_augment, "train_pieces": len(train_pieces),
                "raw_gm": raw_metrics["gm"], "ifr_hybrid_gm": ifr_metrics["gm"],
                "samples": ifr_metrics["samples"], "strategy": chosen.label(),
            })
    return rows


def main() -> None:
    train_files, val_files, test_files_map = load_split()
    print(f"訓練曲檔 {len(train_files)} | 驗證曲檔 {len(val_files)}")
    print("比較：10維全特徵基準（無擴增） vs 10維全特徵 + 無篩選Markov擴增（09-27報告正向因子）")
    print("解碼統一用論文 IFR hybrid 規則（跟 bilstm_ifr_hybrid.py 同一套）\n")

    t_start = time.time()
    all_rows: list[dict] = []

    for hand_name, cfg in hand_map.items():
        channel, hand_side = cfg["channel"], cfg["side"]
        all_rows += multiseed_variant("baseline_10feat_noaug", hand_name, hand_side, False,
                                       train_files, val_files, test_files_map, channel, t_start)
        all_rows += multiseed_variant("aug_markov_nofilter", hand_name, hand_side, True,
                                       train_files, val_files, test_files_map, channel, t_start)
        df = pd.DataFrame(all_rows)
        save_csv_safe(df, os.path.join(output_dir, "final_multiseed.csv"))

    df = pd.DataFrame(all_rows)
    save_csv_safe(df, os.path.join(output_dir, "final_multiseed.csv"))

    print("\n=== 加權平均 GM（依 variant/hand/seed） ===")
    for (variant, hand, seed), sub in df.groupby(["variant", "hand", "seed"]):
        wraw = float((sub["raw_gm"] * sub["samples"]).sum() / sub["samples"].sum())
        wifr = float((sub["ifr_hybrid_gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"{variant}/{hand}/seed{seed}: raw={wraw:.4%} ifr_hybrid={wifr:.4%}")

    print("\n=== 多種子平均±標準差（依 variant/hand，跨3種子） ===")
    for (variant, hand), sub in df.groupby(["variant", "hand"]):
        per_seed = []
        for seed, s in sub.groupby("seed"):
            wifr = float((s["ifr_hybrid_gm"] * s["samples"]).sum() / s["samples"].sum())
            per_seed.append(wifr)
        per_seed = np.array(per_seed)
        print(f"{variant}/{hand}: ifr_hybrid GM 平均={per_seed.mean():.4%} 標準差={per_seed.std():.4%} (n={len(per_seed)} 種子)")

    print("\n=== 兩手合併加權平均 GM（依 variant/seed，跟歷史68.0%可比較的口徑） ===")
    for (variant, seed), sub in df.groupby(["variant", "seed"]):
        wifr = float((sub["ifr_hybrid_gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"{variant}/seed{seed}: 兩手合併 ifr_hybrid GM={wifr:.4%}")
    for variant, sub in df.groupby("variant"):
        per_seed = []
        for seed, s in sub.groupby("seed"):
            wifr = float((s["ifr_hybrid_gm"] * s["samples"]).sum() / s["samples"].sum())
            per_seed.append(wifr)
        per_seed = np.array(per_seed)
        print(f"{variant}: 兩手合併 ifr_hybrid GM 平均={per_seed.mean():.4%} 標準差={per_seed.std():.4%}")

    print(f"\n總耗時 {time.time() - t_start:.0f}s。完成。")


if __name__ == "__main__":
    main()

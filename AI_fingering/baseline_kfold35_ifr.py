"""下一步 Step 1：把兩個已經各自驗證過有效的槓桿疊在一起，用跟論文同條件的方式
重新量一次分數。

背景
----
- `bilstm_ifr_hybrid.py`（08-12 報告）：10 維特徵 baseline 換用論文 IFR 規則
  做 hybrid Viterbi 解碼（取代 PianoPlayer 物理規則），固定切分下 +1.5pt
  （66.4%→68.0%）。
- `baseline_kfold35.py`（09-16）：同一個 10 維特徵 baseline，改用完整 35-fold
  CV 協定（取代固定 held-out），+1.64pt（66.44%→68.08% raw）。

這兩個實驗從沒同時測過。使用者的指導老師希望能贏過論文自報的 ~70%（Guan &
Zhao 2022，pitch-difference 模型，35-fold CV + 資料擴增 + WT 轉移層下的分數）
——但論文的 70% 本身就是在比我們固定切分寬鬆的協定下量出來的，不是同條件比較。
這支腳本把「10 維特徵 + IFR hybrid 解碼」這個已知最強組合，直接套進 35-fold，
才是跟論文同條件（都用 k-fold 池化）的公平對照。

方法
----
跟 `baseline_kfold35.py` 完全相同的 35-fold 切分與訓練（模型、特徵、訓練流程
逐行一致），解碼階段額外加入論文 IFR 規則的 hybrid Viterbi（`ifr_rules`），
每折每手在驗證集上比較三種策略：raw／PianoPlayer hybrid／IFR hybrid，各自
須明顯優於 raw（門檻 MIN_HYBRID_GM_MARGIN）才會被納入候選，若都不夠明顯優於
raw 就用 raw；若有一種以上明顯優於 raw，取驗證集 GM 最高者。35 折測試預測
拼起來算加權平均 GM，可直接對照 baseline_kfold35.py 的 68.08%（raw）／67.91%
（PP hybrid 自動選用）。

用法：python baseline_kfold35_ifr.py（無參數，全跑；預估數小時，建議背景執行）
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
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from bilstm_common import (
    DecodePolicy,
    PieceBatchGenerator,
    build_full_sequence_bilstm,
    evaluate_with_policy,
    policy_to_config,
    predict_piece_probs,
    tune_hand_decode_config,
)
from ifr_rules import ifr_count_constraint_violations, ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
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
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles",
    ),
)
output_dir = os.path.join(os.getcwd(), "outputs_baseline_kfold35_ifr")
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, VAL_SEED, MIN_HYBRID_GM_MARGIN, PIECE_BATCH_SIZE = 0.15, 42, 0.002, 8
N_FOLDS, FOLD_SEED, EPOCHS, ES_PATIENCE = 35, 42, 80, 12
random.seed(VAL_SEED)
np.random.seed(VAL_SEED)
tf.random.set_seed(VAL_SEED)

hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}


def ifr_decode_piece(probs, piece, hand_side, policy: DecodePolicy, transition_log_prior=None):
    if policy.use_hybrid:
        return ifr_viterbi_hybrid_decode(
            probs, piece.events, hand_side=hand_side,
            decode_config=policy_to_config(policy), transition_log_prior=transition_log_prior,
        )
    return np.argmax(probs, axis=1)


def ifr_evaluate_with_policy(model, pieces, hand_side, policy, transition_log_prior=None):
    if not pieces:
        return {"gm": 0.0, "tol1": 0.0, "hard_violations": 0, "soft_violations": 0, "samples": 0, "strategy": policy.label()}
    all_y, all_pred = [], []
    hard_violations = soft_violations = 0
    for piece in pieces:
        probs = predict_piece_probs(model, piece)
        pred = ifr_decode_piece(probs, piece, hand_side, policy, transition_log_prior)
        all_y.append(piece.y)
        all_pred.append(pred)
        hard_violations += ifr_count_constraint_violations(pred, piece.events, hand_side=hand_side, severity="hard")
        soft_violations += ifr_count_constraint_violations(pred, piece.events, hand_side=hand_side, severity="soft")
    y_true, y_pred = np.concatenate(all_y), np.concatenate(all_pred)
    return {
        "gm": general_match_rate(y_true, y_pred), "tol1": tolerance_match_rate(y_true, y_pred, tolerance=1),
        "hard_violations": hard_violations, "soft_violations": soft_violations,
        "samples": int(len(y_true)), "strategy": policy.label(),
    }


def ifr_tune(model, val_pieces, hand_side, transition_log_prior):
    from pig_pipeline import HybridDecodeConfig
    if not val_pieces:
        return HybridDecodeConfig(soft_log_penalty=-2.5), pd.DataFrame()
    return ifr_recommend_decode_config(
        model, val_pieces, hand_side=hand_side, transition_log_prior=transition_log_prior, predict_fn=predict_piece_probs,
    )


all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
if not all_files:
    raise SystemExit(f"找不到資料集：{folder_path}（可設環境變數 PIANO_FINGERING_DATASET_DIR）")

files_by_piece: dict[int, list[str]] = {}
for fp in all_files:
    try:
        pid = int(os.path.basename(fp).split("-")[0])
    except (ValueError, IndexError):
        continue
    files_by_piece.setdefault(pid, []).append(fp)

piece_ids = sorted(files_by_piece)
rng = np.random.default_rng(FOLD_SEED)
shuffled = piece_ids.copy()
rng.shuffle(shuffled)
folds: list[list[int]] = [list(a) for a in np.array_split(shuffled, N_FOLDS)]

print(f"共 {len(piece_ids)} 首曲子，切成 {N_FOLDS} 折，每折約 {len(piece_ids) / N_FOLDS:.1f} 首")
print("Step 1 實驗：10 維特徵 baseline，每折每手在 raw／PianoPlayer hybrid／IFR hybrid 三者間，")
print("            用驗證集 GM 選最佳策略（須明顯優於 raw 才候選），跟 baseline_kfold35.py 的")
print("            68.08%(raw)／67.91%(PP hybrid 自動選用) 對照。")

rows: list[dict] = []
run_start = time.monotonic()

for fold_idx, test_ids in enumerate(folds):
    fold_start = time.monotonic()
    test_id_set = set(test_ids)
    train_files_all = [fp for pid, fps in files_by_piece.items() if pid not in test_id_set for fp in fps]
    test_files = [fp for pid in test_ids for fp in files_by_piece[pid]]
    train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=VAL_SEED)

    print(f"\n===== Fold {fold_idx + 1}/{N_FOLDS} =====")

    for hand_name, cfg in hand_map.items():
        side, channel = cfg["side"], cfg["channel"]
        hand_start = time.monotonic()
        print(f"\n----- Fold {fold_idx} / {hand_name} -----")

        train_pieces = collect_piece_sequences(train_files, channel)
        val_pieces = collect_piece_sequences(val_files, channel)
        test_pieces = collect_piece_sequences(test_files, channel)
        if not train_pieces or not test_pieces:
            print("  訓練或測試資料為空，略過。")
            continue

        labels = np.concatenate([p.y for p in train_pieces])
        cw = class_weight.compute_class_weight("balanced", classes=np.unique(labels), y=labels)
        cw_map = {int(c): float(w) for c, w in zip(np.unique(labels), cw)}
        train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
        val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False) if val_pieces else None

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=ES_PATIENCE, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
        ]
        if val_gen is None:
            for cb in callbacks:
                if hasattr(cb, "monitor"):
                    cb.monitor = "loss"

        model = build_full_sequence_bilstm(NUM_FEATURES)
        model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, verbose=2, callbacks=callbacks)

        prior = build_transition_prior(train_pieces)
        raw = DecodePolicy(use_hybrid=False)
        val_raw = evaluate_with_policy(model, val_pieces, side, raw)

        pp_cfg, pp_sweep = tune_hand_decode_config(model, val_pieces, side, prior)
        pp_hybrid = DecodePolicy(use_hybrid=True, soft_log_penalty=pp_cfg.soft_log_penalty,
                                 apply_soft_rules=pp_cfg.apply_soft_rules, transition_weight=pp_cfg.transition_weight)
        val_pp = evaluate_with_policy(model, val_pieces, side, pp_hybrid, prior)

        ifr_cfg, ifr_sweep = ifr_tune(model, val_pieces, side, prior)
        ifr_hybrid = DecodePolicy(use_hybrid=True, soft_log_penalty=ifr_cfg.soft_log_penalty,
                                  apply_soft_rules=ifr_cfg.apply_soft_rules, transition_weight=ifr_cfg.transition_weight)
        val_ifr = ifr_evaluate_with_policy(model, val_pieces, side, ifr_hybrid, prior)

        candidates = [("raw", raw, val_raw["gm"], False)]
        if val_pp["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN:
            candidates.append(("pp_hybrid", pp_hybrid, val_pp["gm"], False))
        if val_ifr["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN:
            candidates.append(("ifr_hybrid", ifr_hybrid, val_ifr["gm"], True))
        chosen_name, chosen_policy, chosen_val_gm, chosen_is_ifr = max(candidates, key=lambda c: c[2])
        print(f"  驗證集 GM  raw={val_raw['gm']:.4f}  pp_hybrid={val_pp['gm']:.4f}  ifr_hybrid={val_ifr['gm']:.4f}"
              f"  -> 採用 {chosen_name}")

        eval_fn = ifr_evaluate_with_policy if chosen_is_ifr else evaluate_with_policy
        test_raw = evaluate_with_policy(model, test_pieces, side, raw)
        test_chosen = eval_fn(model, test_pieces, side, chosen_policy, prior if chosen_policy.use_hybrid else None)

        rows.append({"fold": fold_idx, "hand": hand_name, "decode": "raw",
                     "gm": float(test_raw["gm"]), "tol1": float(test_raw["tol1"]), "samples": int(test_raw["samples"]),
                     "strategy": "raw"})
        rows.append({"fold": fold_idx, "hand": hand_name, "decode": "adaptive",
                     "gm": float(test_chosen["gm"]), "tol1": float(test_chosen["tol1"]),
                     "samples": int(test_chosen["samples"]), "strategy": chosen_name})

        hand_elapsed = time.monotonic() - hand_start
        total_elapsed = time.monotonic() - run_start
        print(f"  Fold {fold_idx} {hand_name} 測試 GM  raw={test_raw['gm']:.4f}  {chosen_name}={test_chosen['gm']:.4f}"
              f"  (n={test_chosen['samples']})  [耗時 {hand_elapsed/60:.1f} 分鐘，累計 {total_elapsed/3600:.2f} 小時]")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "baseline_kfold35_ifr_results.csv"), index=False)
    print("\n=== 目前累積加權平均 GM（依樣本數，跨已完成折數） ===")
    for (hand_name, dec), sub in df.groupby(["hand", "decode"]):
        wgm = float((sub["gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"  {hand_name:>3s} [{dec:>8s}] : {wgm:.4%}  (n={int(sub['samples'].sum())}, folds so far={sub['fold'].nunique()})")

    folds_done = fold_idx + 1
    avg_fold_time = (time.monotonic() - run_start) / folds_done
    eta_hours = avg_fold_time * (N_FOLDS - folds_done) / 3600
    print(f"已完成 {folds_done}/{N_FOLDS} 折，預估剩餘時間約 {eta_hours:.1f} 小時")

print("\n完成。結果 CSV 見 outputs_baseline_kfold35_ifr/baseline_kfold35_ifr_results.csv")

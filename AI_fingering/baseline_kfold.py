"""差異點 4（評測協定）驗證實驗：把本專案 baseline（`bilstm_new.py` 的 10 維特徵
全曲 BiLSTM）從固定 held-out 切分（train 31-150 / test 1-30）換成論文式的
pooled k-fold 交叉驗證，量測評測協定本身對分數的影響。

回應 `pitch_difference_model_analysis_2026-09-10.md` §7 建議 2 / 差異點 4：論文
主消融用 35-fold CV（150 首曲池，每折輪流當測試集），比固定切分寬鬆。完整
35-fold 在本機（純 CPU）單一模型要 17-35 小時，不可行；這裡改用 5-fold 當低成本
代理實驗——protocol 差異（同一批曲子、只是切法不同）帶來的效應方向應該一致，
只是量測沒那麼細。

方法
----
- 150 首曲子（piece 1-150）依固定種子打散、切成 5 個 30 首的 fold。
- 每一折：其餘 4 折（120 首）當 train pool，再依 `split_train_val_by_piece`
  切 15% 當驗證集；本折 30 首當測試集。
- 模型、特徵、解碼策略（raw vs hybrid、驗證集門檻 MIN_HYBRID_GM_MARGIN）完全
  比照 `bilstm_new.py`，唯一變數是 train/test 的切分方式。
- 5 折測試預測拼起來，等於 150 首曲子每首都被測過恰好一次，算加權平均 GM，
  直接對照 `model_comparison_2026-07-31.md` 的固定切分基準（66.44%）。

用法：python baseline_kfold.py（無參數，全跑；很久，建議背景執行並重導向 log）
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
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from bilstm_common import (
    DecodePolicy,
    PieceBatchGenerator,
    build_full_sequence_bilstm,
    evaluate_with_policy,
    predict_with_policy,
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
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles",
    ),
)
output_dir = os.path.join(os.getcwd(), "outputs_baseline_kfold")
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, VAL_SEED, MIN_HYBRID_GM_MARGIN, PIECE_BATCH_SIZE = 0.15, 42, 0.002, 8
N_FOLDS, FOLD_SEED, EPOCHS, ES_PATIENCE = 5, 42, 80, 12
random.seed(VAL_SEED)
np.random.seed(VAL_SEED)
tf.random.set_seed(VAL_SEED)

hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}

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

print(f"共 {len(piece_ids)} 首曲子，切成 {N_FOLDS} 折，每折約 {len(piece_ids) // N_FOLDS} 首")
for i, f in enumerate(folds):
    print(f"  fold {i}: {len(f)} 首 (piece ids 範例 {sorted(f)[:5]}...)")

rows: list[dict] = []

for fold_idx, test_ids in enumerate(folds):
    test_id_set = set(test_ids)
    train_files_all = [fp for pid, fps in files_by_piece.items() if pid not in test_id_set for fp in fps]
    test_files = [fp for pid in test_ids for fp in files_by_piece[pid]]
    train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=VAL_SEED)

    print(f"\n===== Fold {fold_idx + 1}/{N_FOLDS} =====")
    print(f"訓練曲檔 {len(train_files)} | 驗證曲檔 {len(val_files)} | 測試曲檔 {len(test_files)}")

    for hand_name, cfg in hand_map.items():
        side, channel = cfg["side"], cfg["channel"]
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
        best_cfg, sweep_df = tune_hand_decode_config(model, val_pieces, side, prior)
        save_csv_safe(sweep_df, os.path.join(output_dir, f"fold{fold_idx}_{hand_name.lower()}_decode_sweep.csv"))
        hybrid = DecodePolicy(use_hybrid=True, soft_log_penalty=best_cfg.soft_log_penalty,
                              apply_soft_rules=best_cfg.apply_soft_rules,
                              transition_weight=best_cfg.transition_weight)
        raw = DecodePolicy(use_hybrid=False)
        v_raw = evaluate_with_policy(model, val_pieces, side, raw)
        v_hyb = evaluate_with_policy(model, val_pieces, side, hybrid, prior)
        policy = hybrid if v_hyb["gm"] >= v_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw
        print(f"  驗證集 GM  raw={v_raw['gm']:.4f}  hybrid={v_hyb['gm']:.4f}  -> 採用 {policy.label()}")

        for mode, pol, pr in (("raw", raw, None), ("adaptive", policy, prior if policy.use_hybrid else None)):
            m = evaluate_with_policy(model, test_pieces, side, pol, pr)
            rows.append({
                "fold": fold_idx, "hand": hand_name, "decode": mode,
                "gm": float(m["gm"]), "tol1": float(m["tol1"]), "samples": int(m["samples"]),
                "hard_violations": int(m["hard_violations"]), "soft_violations": int(m["soft_violations"]),
                "strategy": policy.label() if mode == "adaptive" else "raw",
            })
        print(f"  Fold {fold_idx} {hand_name} 測試 GM  raw={rows[-2]['gm']:.4f}  adaptive={rows[-1]['gm']:.4f}"
              f"  (n={rows[-1]['samples']})")

    # 每折跑完就落地一次，長跑中途也看得到結果
    df = pd.DataFrame(rows)
    save_csv_safe(df, os.path.join(output_dir, "baseline_kfold_results.csv"))
    print("\n=== 目前累積加權平均 GM（依樣本數，跨已完成折數） ===")
    for (hand_name, dec), sub in df.groupby(["hand", "decode"]):
        wgm = float((sub["gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"  {hand_name:>3s} [{dec:>8s}] : {wgm:.4%}  (n={int(sub['samples'].sum())}, folds so far={sub['fold'].nunique()})")

print("\n完成。結果 CSV 見 outputs_baseline_kfold/baseline_kfold_results.csv")

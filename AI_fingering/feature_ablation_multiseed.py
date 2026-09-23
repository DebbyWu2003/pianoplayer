"""任務1補強（2026-09-23）：只重跑`feature_ablation.py`裡兩手方向不一致的5個
特徵，各用多個隨機種子跑，取平均±標準差，判斷方向是否穩定跨越0——排除單次
訓練隨機性造成的雜訊。

背景：`feature_ablation.py`（單一種子=42）發現10個特徵裡有5個
（duration_log、pitch_norm、onset_vel_norm、key_x_norm、ioi_log）左右手方向
相反，懷疑是訓練隨機性造成，不是真正的特徵效果。`is_black`、`interval`已經
兩手方向一致（穩健結論），`is_chord`、`chord_nr_norm`、`n_in_chord_norm`也
一致或接近0，都不需要重跑。

做法：對這5個特徵 + baseline，每個(手,設定)組合都跑多個種子（含原本的42，
再補42+1=43、42+2=44兩個新種子，共3個種子），方法學跟`feature_ablation.py`
完全一致（同一套train/val/test切分——固定切分不受VAL_SEED影響，只有模型初始化
/批次順序這些訓練隨機性受種子影響）。

用法
----
  python feature_ablation_multiseed.py

輸出 `outputs_feature_ablation/feature_ablation_multiseed_results.csv`
（每列一個種子的原始結果）與
`outputs_feature_ablation/feature_ablation_multiseed_summary.csv`
（依特徵/手彙整平均±標準差）。
"""

from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np
import pandas as pd

from feature_ablation import drop_feature, hand_map, test_ids_map, train_and_eval
from pig_pipeline import NUM_FEATURES, collect_piece_sequences, split_train_val_by_piece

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
output_dir = os.path.join(os.getcwd(), "outputs_feature_ablation")
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO = 0.15
SPLIT_SEED = 42  # train/val 切分固定用這個種子，跟原本 feature_ablation.py 一致，不隨模型種子變
MODEL_SEEDS = [42, 43, 44]  # 42 沿用原本 feature_ablation.py 已有的結果，43/44 是新補的兩個
FEATURES_TO_RERUN = ["duration_log", "pitch_norm", "onset_vel_norm", "key_x_norm", "ioi_log"]

train_ids = set(range(31, 151))


def train_and_eval_seeded(train_pieces, val_pieces, test_pieces_map, num_features, tag, seed):
    """跟 feature_ablation.train_and_eval 一樣，但可以指定模型種子（不是寫死42）。"""
    import random
    import tensorflow as tf
    from sklearn.utils import class_weight
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

    from bilstm_common import build_full_sequence_bilstm, PieceBatchGenerator
    from pig_pipeline import general_match_rate
    from feature_ablation import checkpoint_dir, PIECE_BATCH_SIZE

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    all_train_labels = np.concatenate([p.y for p in train_pieces])
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(all_train_labels), y=all_train_labels)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(all_train_labels), cw)}

    model = build_full_sequence_bilstm(num_features)
    train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
    val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False) if val_pieces else None

    checkpoint_path = os.path.join(checkpoint_dir, f"{tag}_seed{seed}.weights.h5")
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

    all_y, all_pred = [], []
    for composer, tp in test_pieces_map.items():
        for piece in tp:
            probs = model.predict(piece.X[np.newaxis, ...], verbose=0)[0][: len(piece.y)]
            pred = np.argmax(probs, axis=1)
            all_y.append(piece.y)
            all_pred.append(pred)
    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_pred)
    return float(general_match_rate(y_true, y_pred))


def main() -> None:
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
    print(f"訓練曲檔 {len(train_files)} | 驗證曲檔 {len(val_files)}")
    print(f"重跑特徵：{FEATURES_TO_RERUN}")
    print(f"種子：{MODEL_SEEDS}（42已有 feature_ablation.py 的既有結果，這裡重新跑一次確保方法完全一致，"
          f"避免用不同腳本版本的舊結果直接混進來）\n")

    rows: list[dict] = []
    t_start = time.time()

    for hand_name, cfg in hand_map.items():
        channel = cfg["channel"]
        base_train = collect_piece_sequences(train_files, channel)
        base_val = collect_piece_sequences(val_files, channel)
        base_test = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

        for seed in MODEL_SEEDS:
            t0 = time.time()
            gm_full = train_and_eval_seeded(base_train, base_val, base_test, NUM_FEATURES,
                                             f"{hand_name.lower()}_full", seed)
            print(f"[{hand_name}/seed{seed}] baseline raw GM = {gm_full:.4%}  "
                  f"（耗時 {time.time()-t0:.0f}s，累計 {time.time()-t_start:.0f}s）")
            rows.append({"hand": hand_name, "seed": seed, "feature_dropped": "(none, baseline)",
                         "gm": gm_full, "delta_vs_full": 0.0})

            for idx, feat_name in enumerate(__import__("pig_pipeline").FEATURE_NAMES):
                if feat_name not in FEATURES_TO_RERUN:
                    continue
                t0 = time.time()
                drop_train = drop_feature(base_train, idx)
                drop_val = drop_feature(base_val, idx)
                drop_test = {c: drop_feature(v, idx) for c, v in base_test.items()}
                gm_drop = train_and_eval_seeded(drop_train, drop_val, drop_test, NUM_FEATURES - 1,
                                                 f"{hand_name.lower()}_drop_{feat_name}", seed)
                delta = gm_full - gm_drop
                print(f"[{hand_name}/seed{seed}] 拿掉 {feat_name:<16s} raw GM = {gm_drop:.4%}  "
                      f"(Δ={delta:+.4%})  （耗時 {time.time()-t0:.0f}s，累計 {time.time()-t_start:.0f}s）")
                rows.append({"hand": hand_name, "seed": seed, "feature_dropped": feat_name,
                             "gm": gm_drop, "delta_vs_full": delta})

                df = pd.DataFrame(rows)
                df.to_csv(os.path.join(output_dir, "feature_ablation_multiseed_results.csv"), index=False)

    df = pd.DataFrame(rows)
    diverging = df[df["feature_dropped"] != "(none, baseline)"]
    summary = (
        diverging.groupby(["hand", "feature_dropped"])["delta_vs_full"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.to_csv(os.path.join(output_dir, "feature_ablation_multiseed_summary.csv"), index=False)

    print("\n=== 多種子彙整（平均 Δ ± 標準差，n=種子數） ===")
    for _, r in summary.iterrows():
        stable = "穩定跨0" if (r["mean"] - r["std"] <= 0 <= r["mean"] + r["std"]) else "方向穩定"
        print(f"  [{r['hand']}] {r['feature_dropped']:<16s} "
              f"Δ={r['mean']:+.4%} ± {r['std']:.4%}  (n={int(r['count'])})  {stable}")

    print(f"\n完成，總耗時 {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()

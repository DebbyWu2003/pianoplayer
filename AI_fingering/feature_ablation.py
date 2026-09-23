"""指導教授任務 1（2026-09-23）：BiLSTM baseline 的 10 維特徵，哪幾個真正有效？

背景
----
`bilstm_new.py`（本專案主 baseline，10 維工程特徵，raw GM 66.44%）用的 10 個
特徵定義在 `pig_pipeline.FEATURE_NAMES`：pitch_norm / interval / ioi_log /
is_black / duration_log / key_x_norm / is_chord / chord_nr_norm /
n_in_chord_norm / onset_vel_norm。專案裡雖然有支叫 `single_feature_ablation.py`
的腳本，但它做的其實是「10維特徵 vs 1維絕對音高 vs 1維相對音高差」這種
**整組特徵表示法**的比較，不是逐一拿掉這 10 個特徵裡的某一個——沒辦法回答
「哪幾個特徵真正有效」。

做法：leave-one-feature-out 消融——固定其餘 9 個特徵不變，每次拿掉 1 個，
重新訓練一個 9 維的 BiLSTM，比較測試集 GM 掉多少。掉最多的代表那個特徵
對模型貢獻最大；掉很少甚至不掉代表那個特徵可能是雜訊/冗餘。

方法學跟 `bilstm_new.py` 一致（train 31-150 / test 1-30 依作曲家、
VAL_SEED=42 固定切分、`build_full_sequence_bilstm` 同骨幹、
`PieceBatchGenerator` 同批次邏輯），**只用 raw GM（純模型輸出，不套用
PianoPlayer/IFR 事後解碼規則）**——特徵消融要看的是特徵對模型本身預測
能力的貢獻，混進解碼規則反而會混淆訊號，所以刻意不像 `bilstm_new.py`
那樣做 hybrid 解碼搜尋。

用法
----
  python feature_ablation.py

輸出 `outputs_feature_ablation/feature_ablation_results.csv`、
checkpoint `checkpoints_feature_ablation/`。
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

from bilstm_common import build_full_sequence_bilstm, PieceBatchGenerator
from pig_pipeline import (
    FEATURE_NAMES,
    NUM_FEATURES,
    PieceData,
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
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles",
    ),
)

checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_feature_ablation")
output_dir = os.path.join(os.getcwd(), "outputs_feature_ablation")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, VAL_SEED, PIECE_BATCH_SIZE = 0.15, 42, 8

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}


def drop_feature(pieces: list[PieceData], feature_idx: int | None) -> list[PieceData]:
    """回傳新的 PieceData 列表，X 少一欄（feature_idx=None 時原樣傳回，代表 baseline）。"""
    if feature_idx is None:
        return pieces
    out = []
    for p in pieces:
        X = np.delete(p.X, feature_idx, axis=1)
        out.append(PieceData(file_path=p.file_path, piece_id=p.piece_id, X=X, y=p.y, events=p.events))
    return out


def train_and_eval(
    train_pieces: list[PieceData], val_pieces: list[PieceData],
    test_pieces_map: dict[str, list[PieceData]], num_features: int, tag: str,
) -> float:
    """訓練一個模型，回傳三個作曲家合併的 pooled raw GM。"""
    random.seed(VAL_SEED)
    np.random.seed(VAL_SEED)
    tf.random.set_seed(VAL_SEED)

    all_train_labels = np.concatenate([p.y for p in train_pieces])
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(all_train_labels), y=all_train_labels)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(all_train_labels), cw)}

    model = build_full_sequence_bilstm(num_features)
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
    print(f"10 個特徵：{FEATURE_NAMES}")
    print("方法：leave-one-feature-out，raw GM（不套用事後解碼規則），"
          "跟 bilstm_new.py 用同一套 train/val/test 切分與模型骨幹\n")

    rows: list[dict] = []
    t_start = time.time()

    for hand_name, cfg in hand_map.items():
        channel = cfg["channel"]
        base_train = collect_piece_sequences(train_files, channel)
        base_val = collect_piece_sequences(val_files, channel)
        base_test = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

        # baseline：全部 10 個特徵
        t0 = time.time()
        gm_full = train_and_eval(base_train, base_val, base_test, NUM_FEATURES, f"{hand_name.lower()}_full")
        print(f"[{hand_name}] baseline（10 維特徵）raw GM = {gm_full:.4%}  "
              f"（耗時 {time.time() - t0:.0f}s，累計 {time.time() - t_start:.0f}s）")
        rows.append({"hand": hand_name, "feature_dropped": "(none, baseline)",
                     "gm": gm_full, "delta_vs_full": 0.0})

        for idx, feat_name in enumerate(FEATURE_NAMES):
            t0 = time.time()
            drop_train = drop_feature(base_train, idx)
            drop_val = drop_feature(base_val, idx)
            drop_test = {c: drop_feature(v, idx) for c, v in base_test.items()}
            gm_drop = train_and_eval(
                drop_train, drop_val, drop_test, NUM_FEATURES - 1, f"{hand_name.lower()}_drop_{feat_name}",
            )
            delta = gm_full - gm_drop  # 正值：拿掉這個特徵後 GM 下降，代表這個特徵有幫助
            print(f"[{hand_name}] 拿掉 {feat_name:<16s} raw GM = {gm_drop:.4%}  "
                  f"(Δ={delta:+.4%})  （耗時 {time.time() - t0:.0f}s，累計 {time.time() - t_start:.0f}s）")
            rows.append({"hand": hand_name, "feature_dropped": feat_name, "gm": gm_drop, "delta_vs_full": delta})

            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(output_dir, "feature_ablation_results.csv"), index=False)

    print("\n=== 依 Δ（拿掉後 GM 下降幅度）排序，由大到小 = 最重要的特徵在前 ===")
    df = pd.DataFrame(rows)
    for hand_name, sub in df.groupby("hand"):
        sub_sorted = sub[sub["feature_dropped"] != "(none, baseline)"].sort_values("delta_vs_full", ascending=False)
        print(f"\n[{hand_name}]")
        for _, r in sub_sorted.iterrows():
            print(f"  {r['feature_dropped']:<16s} Δ={r['delta_vs_full']:+.4%}  (GM={r['gm']:.4%})")

    print(f"\n完成，總耗時 {time.time() - t_start:.0f}s。結果存於 "
          f"{os.path.join(output_dir, 'feature_ablation_results.csv')}")


if __name__ == "__main__":
    main()

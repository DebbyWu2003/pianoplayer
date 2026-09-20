"""Phase 1：把 PianoVAM 的偵測結果接上本專案既有 pipeline，做跨資料集
泛化測試——「PIG 訓練出來的 BiLSTM，套在 PianoVAM 業餘演奏者身上」的 GM。

背景
----
`pianovam_finger_prototype.py` 已經對每個音符判斷出（左右手、指法、信心
分數）。這支腳本把該輸出轉成 `pig_pipeline.py` 認得的 `PieceData` 格式
（跟訓練 `bilstm_new.py` 用的 10 維特徵完全同一套公式），載入既有訓練好
的 BiLSTM checkpoint，對 PianoVAM 的音符序列做推論，比對「模型推薦指法」
跟「我們偵測出的真實彈奏指法」。

方法學上的取捨（見 `docs/video_fingering_system_plan_2026-09-20.md` §6）：
  - **序列本身**用全部有判斷出左右手的音符建構（不論信心高低），維持
    音符間的音程/IOI 特徵連續，不因為丟掉低信心音符而讓相鄰音符的間隔
    特徵失真。
  - **算 GM 時**只採信信心 >= `--min-confidence`（預設 0.8，沿用論文的
    「強候選」門檻）的音符，避免把不可靠的猜測當成真值評分。
  - 完全沒偵測到任何指尖靠近目標鍵的音符（`hand` 為空）整首直接排除，
    因為連要放進哪一手的序列都不知道。

用法
----
  python pianovam_adapter.py --records 2024-02-14_19-10-09 2024-02-17_21-44-37 ...
  python pianovam_adapter.py --all-downloaded   # 用 pianovam_sample/outputs/ 底下現有的全部錄音

需要先跑過 `bilstm_new.py` 產生 `checkpoints_bilstm_hybrid/{rh,lh}_bilstm_full.keras`。
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

from pig_pipeline import (
    NoteEvent,
    PieceData,
    _annotate_chords,  # noqa: F401  (module 內部函式，但邏輯完全復用，見檔頭說明)
    _row_to_event,
    build_note_features,
    general_match_rate,
    tolerance_match_rate,
)

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DATA_DIR = os.path.join(os.path.dirname(__file__), "pianovam_sample")
CHECKPOINT_DIR = os.path.join(os.getcwd(), "checkpoints_bilstm_hybrid")

HAND_NAME_TO_SIDE = {"Right": "right", "Left": "left"}
HAND_NAME_TO_CHANNEL = {"Right": 0, "Left": 1}

# `pig_pipeline._annotate_chords` 用 groupby("onset_time") 的「精確相等」判斷
# 和弦——這對 PIG 的量化樂譜時間沒問題（同一和弦的音符本來就共用同一個
# onset_time），但 PianoVAM 的 onset 是真實按鍵的連續時間戳，就算是同一個
# 和弦，人手按下的時間點也一定會差個幾毫秒，精確相等幾乎不會發生。這裡在
# 呼叫 _annotate_chords 之前，先用容忍窗把「幾毫秒內」的音符 onset 各自
# 貼齊成同一個值（取該組第一個音符的 onset），讓後面的精確相等分組正確
# 判斷出和弦。
CHORD_ONSET_TOLERANCE_SEC = 0.05  # 跟 pianovam_diagnose_dropout.py 分析和弦比例時用的門檻一致


def _snap_chord_onsets(df_hand: pd.DataFrame) -> pd.DataFrame:
    df = df_hand.sort_values("onset_time").reset_index(drop=True)
    onsets = df["onset_time"].values.copy()
    group_start = onsets[0]
    for i in range(1, len(onsets)):
        if onsets[i] - onsets[i - 1] < CHORD_ONSET_TOLERANCE_SEC:
            onsets[i] = group_start
        else:
            group_start = onsets[i]
    df["onset_time"] = onsets
    return df


def load_prototype_and_velocity(record: str) -> pd.DataFrame:
    """合併 `pianovam_finger_prototype.py` 的偵測結果（手/指/信心）跟原始
    TSV 的 velocity（prototype 的輸出 CSV 沒有存這欄，這裡用 note_idx 對回去接）。
    """
    proto_path = os.path.join(DATA_DIR, "outputs", f"{record}_finger_prototype.csv")
    tsv_path = os.path.join(DATA_DIR, "TSV", f"{record}.tsv")
    proto = pd.read_csv(proto_path)
    tsv = pd.read_csv(tsv_path, sep="\t")
    tsv.columns = [c.lstrip("# ").strip() for c in tsv.columns]
    tsv = tsv.reset_index().rename(columns={"index": "note_idx"})
    merged = proto.merge(tsv[["note_idx", "velocity"]], on="note_idx", how="left")
    merged["record"] = record
    return merged


def build_hand_piece(df_hand_all: pd.DataFrame, hand_name: str, piece_id: int, file_tag: str):
    """回傳 (PieceData, confidence array, is_ambiguous array)，三者逐音符對齊。"""
    df_hand = df_hand_all[df_hand_all["hand"] == hand_name].sort_values("onset").reset_index(drop=True)
    if len(df_hand) < 2:
        return None

    # 對齊 pig_pipeline._annotate_chords / build_note_features 期待的欄位命名。
    df_hand = df_hand.rename(
        columns={
            "midi_note": "temp_midi",
            "onset": "onset_time",
            "key_offset": "offset_time",
            "velocity": "onset_vel",
        }
    )
    df_hand = _snap_chord_onsets(df_hand)
    df_hand = _annotate_chords(df_hand)

    features = build_note_features(df_hand).astype(np.float32)
    finger = df_hand["finger"].astype(int).values
    labels = finger - 1  # PIG 慣例：0-4 對應指法 1-5

    events: list[NoteEvent] = [_row_to_event(row) for _, row in df_hand.iterrows()]

    piece = PieceData(
        file_path=f"pianovam:{file_tag}:{hand_name}",
        piece_id=piece_id,
        X=features,
        y=labels.astype(np.int64),
        events=events,
    )
    confidence = df_hand["confidence"].values.astype(np.float32)
    is_ambiguous = df_hand["is_ambiguous"].values.astype(bool)
    return piece, confidence, is_ambiguous


def predict_piece(model, piece: PieceData) -> np.ndarray:
    probs = model.predict(piece.X[np.newaxis, ...], verbose=0)[0][: len(piece.y)]
    return np.argmax(probs, axis=1)


def load_models(checkpoint_dir: str = CHECKPOINT_DIR) -> dict:
    """Phase 9 用：載入一次，`pipeline.py` 可以重複呼叫 `predict_piece` 不用每次重載。"""
    rh_model_path = os.path.join(checkpoint_dir, "rh_bilstm_full.keras")
    lh_model_path = os.path.join(checkpoint_dir, "lh_bilstm_full.keras")
    if not (os.path.exists(rh_model_path) and os.path.exists(lh_model_path)):
        raise SystemExit(
            f"找不到 {checkpoint_dir} 底下的 rh/lh checkpoint，"
            "請先跑完 `python bilstm_new.py` 產生 baseline 模型。"
        )
    return {
        "Right": tf.keras.models.load_model(rh_model_path),
        "Left": tf.keras.models.load_model(lh_model_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="*", default=None)
    ap.add_argument("--all-downloaded", action="store_true")
    ap.add_argument("--min-confidence", type=float, default=0.8)
    args = ap.parse_args()

    if args.all_downloaded or not args.records:
        pattern = os.path.join(DATA_DIR, "outputs", "*_finger_prototype.csv")
        records = sorted(
            os.path.basename(p).replace("_finger_prototype.csv", "") for p in glob.glob(pattern)
        )
    else:
        records = args.records

    print(f"處理 {len(records)} 筆錄音：{records}")

    models = load_models()
    print("已載入 PIG 訓練出的 baseline BiLSTM（10 維特徵，checkpoints_bilstm_hybrid/）")

    rows = []
    detail_rows = []
    for piece_id, record in enumerate(records):
        df_all = load_prototype_and_velocity(record)
        df_all = df_all[df_all["hand"].notna()].copy()

        for hand_name in ("Right", "Left"):
            built = build_hand_piece(df_all, hand_name, piece_id, record)
            if built is None:
                continue
            piece, confidence, is_ambiguous = built

            y_pred = predict_piece(models[hand_name], piece)
            y_true = piece.y

            # 供 Phase 4（比對系統）使用的逐音符明細：真實 vs 模型建議指法，
            # 連 onset/信心分數都留著，之後算負擔差或找最偏離的音符不用重跑模型。
            for idx, (event, real_f, model_f, conf, amb) in enumerate(
                zip(piece.events, y_true, y_pred, confidence, is_ambiguous)
            ):
                detail_rows.append(
                    {
                        "record": record,
                        "hand": hand_name,
                        "idx_in_hand": idx,
                        "onset": event.onset,
                        "midi_note": event.midi,
                        "real_finger": int(real_f) + 1,
                        "model_finger": int(model_f) + 1,
                        "match": bool(real_f == model_f),
                        "confidence": float(conf),
                        "is_ambiguous": bool(amb),
                    }
                )

            keep = confidence >= args.min_confidence
            n_total = len(y_true)
            n_kept = int(keep.sum())
            if n_kept == 0:
                print(f"  {record} / {hand_name}：{n_total} 個音符，全部低於信心門檻，略過。")
                continue

            gm = general_match_rate(y_true[keep], y_pred[keep])
            tol1 = tolerance_match_rate(y_true[keep], y_pred[keep], tolerance=1)
            rows.append(
                {
                    "record": record,
                    "hand": hand_name,
                    "n_notes_total": n_total,
                    "n_notes_scored": n_kept,
                    "coverage": n_kept / n_total,
                    "gm": gm,
                    "tol1": tol1,
                }
            )
            print(
                f"  {record} / {hand_name}：{n_kept}/{n_total} 個音符達信心門檻"
                f"（覆蓋率 {n_kept / n_total:.1%}），GM={gm:.4f}  tol1={tol1:.4f}"
            )

    if not rows:
        print("沒有任何錄音/手產出可評分的結果。")
        return

    df = pd.DataFrame(rows)
    out_path = os.path.join(DATA_DIR, "outputs", "cross_dataset_gm.csv")
    df.to_csv(out_path, index=False)

    detail_path = os.path.join(DATA_DIR, "outputs", "cross_dataset_detail.csv")
    pd.DataFrame(detail_rows).to_csv(detail_path, index=False)
    print(f"逐音符明細已存到 {detail_path}（Phase 4 比對系統用）")

    print(f"\n結果已存到 {out_path}")
    print("\n=== 加權平均 GM（依 n_notes_scored 加權） ===")
    for hand_name, sub in df.groupby("hand"):
        wgm = (sub["gm"] * sub["n_notes_scored"]).sum() / sub["n_notes_scored"].sum()
        print(f"  {hand_name}: {wgm:.4%}  (n={int(sub['n_notes_scored'].sum())})")
    overall_wgm = (df["gm"] * df["n_notes_scored"]).sum() / df["n_notes_scored"].sum()
    print(f"  合計: {overall_wgm:.4%}  (n={int(df['n_notes_scored'].sum())})")
    print(f"\n平均覆蓋率（可評分音符占比）：{df['coverage'].mean():.1%}")


if __name__ == "__main__":
    main()

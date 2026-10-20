"""PianoVAM prototype：從 Handskeleton + TSV + metadata 推算每個音符的左右手與指法。

背景
----
PianoVAM 目前公開釋出的資料集（HuggingFace `PianoVAM/PianoVAM_v1`）還沒有
`Fingering/` 標籤（README 標記 Coming Soon），但論文描述的核心演算法所需的
原始材料都已經公開：

  - `TSV/*.tsv`：每個音符的 onset／key_offset（手指實際按著鍵的時間窗）／
    frame_offset／note（MIDI 音高）／velocity。
  - `Handskeleton/*.json`：每個影格（60fps）的左右手 21 點 MediaPipe 關鍵點
    （正規化座標，相對整個 1920x1080 影格）。
  - `metadata.json`：每筆錄音的鍵盤四角像素座標（`Point_LT/RT/RB/LB`）。

注意：PianoVAM 的原始 MIDI／TSV **沒有分左右手**（單一 track、單一
channel），跟 PIG 資料集已經分好 RH/LH channel 不一樣——左右手要靠這支腳本
自己從 Handskeleton 判斷出來，不是現成欄位。

這支腳本重現論文描述的幾何演算法：對每個音符，在 `[onset, key_offset]`
這段時間窗內，找出哪一隻手的哪根手指指尖最常落在這個音符對應的鍵位範圍內，
把「落在範圍內的影格數 / 時間窗總影格數」當信心分數，>=0.8 視為強候選
（沿用論文門檻），否則標記為不確定（論文報告約 20% 的音符落在這一類，
需要人工複核）。

Prototype 的已知簡化（之後要接正式 pipeline 前應該檢視/校正）
--------------------------------------------------------------
1. 鍵盤幾何用「52 個白鍵等間距＋黑鍵取相鄰兩個白鍵中點」的簡化模型，不是
   精確的 88 鍵物理座標表；比直接沿用 `pig_pipeline.keypos_midi()`（cm 近似、
   不分黑白鍵、且未依八度重置）精確，但仍是簡化。**曾經試過一版理論上更
   精確的替代公式（`piano_key_geometry.py`，依真實鋼琴尺寸校正鍵盤最邊緣
   的系統性偏差），在 18 筆錄音上實測反而略差，已經確認不採用**，過程見
   `docs/video_fingering_system_plan_2026-09-20.md` §13。
2. 鍵盤四角到正規化座標的透視轉換是手寫的 DLT homography（4 點對應），
   不依賴 OpenCV——這裡完全不碰影像像素，只轉換 Handskeleton 給的座標點。
3. 沒有 ground truth 可以驗證準確率（`Fingering/` 還沒公開），這支腳本的
   產出是拿來人工抽查（例如挑幾個高信心/低信心的音符時間點回去看影片核對），
   之後 PianoVAM 正式釋出 `Fingering/` 或本專案自己標一批小樣本時，才能算
   真正的準確率。

用法
----
  python pianovam_finger_prototype.py \\
      --record 2024-02-14_19-10-09 \\
      --data-dir pianovam_sample

輸出：`pianovam_sample/outputs/<record>_finger_prototype.csv`
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

VIDEO_W, VIDEO_H = 1920, 1080
FPS = 60

# MediaPipe Hands 指尖 landmark index -> 鋼琴指法編號（1=拇指...5=小指）
FINGERTIP_LANDMARK = {1: 4, 2: 8, 3: 12, 4: 16, 5: 20}

# 實測發現：PianoVAM Handskeleton 的 "Left"/"Right" 標籤，物理位置剛好左右
# 相反（"Left" 手的平均像素 x 落在畫面偏右側，"Right" 手落在偏左側，三筆
# 錄音都驗證過同一個方向）。這是 MediaPipe Hands 有名的地雷：預設把輸入
# 影像當成「自拍鏡像」在標左右手，不是外部攝影機直接看到的畫面，PianoVAM
# 的俯拍設置顯然沒有針對這點校正。這裡把讀到的標籤直接反過來，還原成
# 「彈奏者自己的左右手」（左手彈鍵盤物理位置偏左＝低音，右手偏右＝高音）。
MEDIAPIPE_HAND_LABEL_SWAP = {"Left": "Right", "Right": "Left"}

# 一個白鍵佔的正規化寬度容忍範圍（用來判斷指尖是否「落在」目標鍵位）
HIT_TOLERANCE_KEYS = 0.6  # 容忍 0.6 個白鍵寬度的誤差

# 2026-10-20：拿 PianoVAM v1.2 官方人工標註（Fingering_GT/）驗證後發現，
# 「同一個鍵快速反覆敲擊」（鋼琴技巧上常見的手指替換/finger substitution，
# 例如 3-2-1 輪流敲同一鍵做快速 trill）是這支腳本的系統性弱點：手指在
# [onset, key_offset] 窗內换動很快，但負責「休息/靠近」這個鍵的手指（通常
# 是拇指）會長時間停留在鍵位附近，使它在「指尖落在鍵位內的影格數」這個
# 計分邏輯裡持續勝出，蓋過真正按下的那根手指——而且這個失誤**不會反映在
# 信心分數上**（手動核對過的案例：confidence=1.0、is_ambiguous=False，
# 但指法判斷整段都錯）。既有的 `strong_threshold`／`is_ambiguous` 機制
# 完全偵測不到這類錯誤。這裡新增一個獨立的風險旗標 `is_rapid_repeat`：
# 跟上一個同音高音符的 onset 間隔小於此門檻，就標記起來，讓下游（例如
# `pipeline.py` 的報告）可以額外提醒「這幾個音即使信心分數滿分，也要
# 保留懷疑」，不是用來改變判斷邏輯本身。
RAPID_REPEAT_GAP_SEC = 0.3


# ==========================================================================
# 鍵盤幾何：MIDI pitch -> 正規化水平位置 [0,1]（0=A0 最左白鍵中心，1=C8 最右）
#
# `piano_key_geometry.py` 有一版理論上更精確的替代實作（依真實鋼琴尺寸、
# 反推自實際鍵盤繪製套件的黑鍵定位公式，修正這裡「52 個白鍵當成 51 個
# 間隔」在鍵盤最邊緣造成的 0.5 個琴鍵寬系統性偏差）。**在全部 18 筆錄音上
# 實測過，那個版本並沒有改善結果**（加權平均不確定比例 19.4%→20.4%，
# 18 筆裡 11 筆變差、4 筆變好），推測是這裡的理論偏差（平均 0.25 個琴鍵寬）
# 量級比其他誤差來源（校正點擊精準度、MediaPipe 座標雜訊）還小，換公式
# 換到的是雜訊、不是訊號，所以**維持這裡原本的版本**，不採用
# `piano_key_geometry.py`。完整的查證過程、理論推導、實測數字見
# `docs/video_fingering_system_plan_2026-09-20.md` §13 的補充章節。
# ==========================================================================
def build_key_x_ratio_table() -> dict[int, float]:
    white_pitch_classes = {0, 2, 4, 5, 7, 9, 11}  # C D E F G A B（以 C=0 起算）
    notes = list(range(21, 109))  # A0..C8，88 鍵

    white_idx: dict[int, int] = {}
    idx = 0
    for m in notes:
        if m % 12 in white_pitch_classes:
            white_idx[m] = idx
            idx += 1
    n_white = idx  # 52

    table: dict[int, float] = {}
    for m in notes:
        if m in white_idx:
            table[m] = white_idx[m] / (n_white - 1)
        else:
            # 黑鍵一定夾在左右兩個白鍵之間（m-1、m+1 皆為白鍵），取中點簡化
            table[m] = (white_idx[m - 1] + white_idx[m + 1]) / 2.0 / (n_white - 1)
    return table


KEY_X_RATIO = build_key_x_ratio_table()
KEY_WIDTH_NORM = 1.0 / 51  # 52 個白鍵、51 個間隔 -> 一個白鍵寬度的正規化尺度


# ==========================================================================
# 手寫 DLT homography（4 點對應），只做座標轉換，不需要 OpenCV
# ==========================================================================
def compute_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """src_pts、dst_pts 各是 (4,2)，回傳 3x3 矩陣 H 使 dst ~ H @ [src,1]。"""
    A = []
    b = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([x, y, 1, 0, 0, 0, -x * u, -y * u])
        b.append(u)
        A.append([0, 0, 0, x, y, 1, -x * v, -y * v])
        b.append(v)
    A = np.array(A, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    h = np.linalg.solve(A, b)
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """pts: (N,2) 像素座標 -> (N,2) 正規化座標。"""
    n = pts.shape[0]
    homo = np.hstack([pts, np.ones((n, 1))])
    out = homo @ H.T
    return out[:, :2] / out[:, 2:3]


def parse_point(s: str) -> tuple[float, float]:
    x, y = s.split(",")
    return float(x.strip()), float(y.strip())


# ==========================================================================
# 資料載入
# ==========================================================================
def load_metadata_entry(data_dir: str, record: str) -> dict:
    with open(os.path.join(data_dir, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    for entry in meta.values():
        if entry.get("record_time") == record:
            return entry
    raise KeyError(f"metadata.json 找不到 record_time={record}")


def load_tsv(data_dir: str, record: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "TSV", f"{record}.tsv")
    df = pd.read_csv(path, sep="\t", comment=None, skiprows=0)
    # 第一行是 "# onset\tkey_offset\t..." 註解，pandas 會把 "# onset" 當欄名
    df.columns = [c.lstrip("# ").strip() for c in df.columns]
    return df


def load_handskeleton(data_dir: str, record: str) -> dict:
    path = os.path.join(data_dir, "Handskeleton", f"{record}.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ==========================================================================
# 主邏輯：對每個音符判斷左右手 + 指法
# ==========================================================================
def detect_hand_finger_for_note(
    onset: float, key_offset: float, target_ratio: float, hs: dict, homography: np.ndarray,
    swap_hands: bool = True,
) -> tuple[str | None, int | None, float, int]:
    """swap_hands=True（預設）：假設 hs 是 PianoVAM 官方釋出的 Handskeleton，
    左右手標籤是 MediaPipe 自拍鏡像造成的反向標籤，套用 MEDIAPIPE_HAND_LABEL_SWAP
    還原。swap_hands=False：hs 來自 `video_hand_extractor.py`，左右手判斷已經
    在擷取階段用鍵盤相對位置做過，不是 MediaPipe 的 handedness 分類，不需要
    （也不應該）再反過來一次。
    """
    start_frame = int(np.floor(onset * FPS))
    end_frame = max(start_frame, int(np.ceil(key_offset * FPS)))
    frame_ids = range(start_frame, end_frame + 1)
    total_frames = len(list(frame_ids))

    hit_counts: dict[tuple[str, int], int] = {}
    for fid in range(start_frame, end_frame + 1):
        frame = hs.get(str(fid))
        if frame is None:
            continue
        for raw_hand_name in ("Left", "Right"):
            landmarks = frame.get(raw_hand_name)
            if not landmarks:
                continue
            hand_name = MEDIAPIPE_HAND_LABEL_SWAP[raw_hand_name] if swap_hands else raw_hand_name
            for finger, tip_idx in FINGERTIP_LANDMARK.items():
                x_norm, y_norm = landmarks[tip_idx][0], landmarks[tip_idx][1]
                px, py = x_norm * VIDEO_W, y_norm * VIDEO_H
                u, _v = apply_homography(homography, np.array([[px, py]]))[0]
                if abs(u - target_ratio) <= HIT_TOLERANCE_KEYS * KEY_WIDTH_NORM:
                    key = (hand_name, finger)
                    hit_counts[key] = hit_counts.get(key, 0) + 1

    if not hit_counts or total_frames == 0:
        return None, None, 0.0, total_frames

    (best_hand, best_finger), best_hits = max(hit_counts.items(), key=lambda kv: kv[1])
    confidence = best_hits / total_frames
    return best_hand, best_finger, confidence, total_frames


def corners_from_meta(meta: dict) -> np.ndarray:
    return np.array(
        [
            parse_point(meta["Point_LT"]),
            parse_point(meta["Point_RT"]),
            parse_point(meta["Point_RB"]),
            parse_point(meta["Point_LB"]),
        ]
    )


def run_finger_detection(
    notes: pd.DataFrame, hs: dict, corners_px: np.ndarray, *,
    strong_threshold: float = 0.8, swap_hands: bool = True, limit: int = 0,
    progress_every: int = 500, key_x_ratio: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Phase 9 用的可重用版本：`main()`／`pipeline.py` 都呼叫這支，不重複邏輯。
    `notes` 只需要 `note`/`onset`/`key_offset` 三欄（跟 PianoVAM TSV 或
    `midi_note_reader.read_midi_as_notes` 的輸出格式相容）。

    `key_x_ratio`：不傳時用模組預設的理論模型 `KEY_X_RATIO`；傳入時用呼叫端
    提供的表（例如 `key_grid_refine.refine_calibration_for_frame` 用自動
    偵測到的黑鍵位置修正過的版本），讓每次錄音可以用自己校正過的鍵位，不是
    全部錄音共用同一份理論座標。
    """
    key_x_ratio = key_x_ratio if key_x_ratio is not None else KEY_X_RATIO
    canonical = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    H = compute_homography(corners_px, canonical)

    last_onset_by_note: dict[int, float] = {}
    rows = []
    subset = notes if limit <= 0 else notes.iloc[:limit]
    for i, row in subset.iterrows():
        note = int(row["note"])
        target_ratio = key_x_ratio[note]
        hand, finger, conf, n_frames = detect_hand_finger_for_note(
            row["onset"], row["key_offset"], target_ratio, hs, H, swap_hands=swap_hands,
        )
        prev_onset = last_onset_by_note.get(note)
        is_rapid_repeat = prev_onset is not None and (row["onset"] - prev_onset) < RAPID_REPEAT_GAP_SEC
        last_onset_by_note[note] = row["onset"]
        rows.append(
            {
                "note_idx": i,
                "onset": row["onset"],
                "key_offset": row["key_offset"],
                "midi_note": note,
                "hand": hand,
                "finger": finger,
                "confidence": conf,
                "n_frames": n_frames,
                "is_ambiguous": conf < strong_threshold,
                "is_rapid_repeat": is_rapid_repeat,
            }
        )
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  已處理 {i + 1}/{len(notes)} 個音符...")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default="2024-02-14_19-10-09")
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "pianovam_sample"))
    ap.add_argument("--strong-threshold", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 個音符（0=全部），先小批測試用")
    ap.add_argument("--no-hand-swap", action="store_true",
                     help="Handskeleton 來自 video_hand_extractor.py（左右手已用鍵盤位置判斷過），"
                          "不要再套用 PianoVAM 官方檔案專用的鏡像修正")
    ap.add_argument("--calibration-file", default=None,
                     help="用 keyboard_calibration.py 產出的獨立校正檔（含 Point_LT/RT/RB/LB），"
                          "取代從 {data-dir}/metadata.json 查 record_time 的做法——處理非 PianoVAM "
                          "的使用者自己影片時用這個，不用假造一份 metadata.json。")
    args = ap.parse_args()

    print(f"載入 {args.record} 的 metadata / TSV / Handskeleton ...")
    if args.calibration_file:
        with open(args.calibration_file, encoding="utf-8") as f:
            meta = json.load(f)
        print(f"  鍵盤校正來自 {args.calibration_file}（非 PianoVAM metadata.json）")
    else:
        meta = load_metadata_entry(args.data_dir, args.record)
    notes = load_tsv(args.data_dir, args.record)
    hs = load_handskeleton(args.data_dir, args.record)
    corners_px = corners_from_meta(meta)

    print(f"鍵盤四角（像素）: {corners_px.tolist()}")
    print(f"共 {len(notes)} 個音符，Handskeleton 共 {len(hs)} 個影格")

    df = run_finger_detection(
        notes, hs, corners_px,
        strong_threshold=args.strong_threshold, swap_hands=not args.no_hand_swap, limit=args.limit,
    )
    out_dir = os.path.join(args.data_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.record}_finger_prototype.csv")
    df.to_csv(out_path, index=False)

    n = len(df)
    n_detected = (df["hand"].notna()).sum()
    n_ambiguous = df["is_ambiguous"].sum()
    print(f"\n完成，結果存到 {out_path}")
    print(f"總音符數：{n}")
    print(f"完全沒偵測到任何指尖落在目標鍵位的音符：{n - n_detected}（{(n - n_detected) / n:.1%}）")
    print(f"低於信心門檻 {args.strong_threshold}（含完全沒偵測到）：{n_ambiguous}（{n_ambiguous / n:.1%}）")
    if n_detected:
        print("\n手別分布（偵測到的音符中）：")
        print(df.loc[df["hand"].notna(), "hand"].value_counts())
        print("\n指法分布（偵測到的音符中）：")
        print(df.loc[df["finger"].notna(), "finger"].value_counts().sort_index())
        print("\n信心分數分布：")
        print(df["confidence"].describe())


if __name__ == "__main__":
    main()

"""方向 2 Phase 1：對 PIG 資料集的 150 首曲子算一個量化難度分數。

背景
----
`docs/advisor_tasks_report_2026-10-14.md`「方向 2」規劃：循序漸進學習
系統的分級不能只用作曲家當難度代理指標（同一作曲家難度差異可以很大），
要用曲子本身的特徵算量化分數。這支模組就是 Phase 1 的實作。

方法：全部重用專案已經做好的特徵工程，不重新設計
----
不碰 PIG 的指法標註本身（難度分數只看「這首曲子長怎樣」，不看「指法
標對不對」），只需要音符的音高/時間/黑白鍵/和弦結構，這些
`pig_pipeline.py` 全部已經有：

1. `pig_pipeline.build_piece_sequence(file_path, hand_channel,
   include_pp_aux=True)` 給整首曲子（單手）未切窗口的全曲特徵矩陣，
   其中 `include_pp_aux=True` 時最後一欄是 PianoPlayer 自己算出的
   `pp_cost`（log 過）——這是「這個音要花多少手指移動力氣」的現成訊號，
   直接當「手指移動成本」特徵用。
2. 四個難度訊號，兩手（channel 0=右手／1=左手）分別算、再取平均代表
   整首曲子：
   - `note_density`：音符數 / 曲長秒數——越密集越難抓拍子/手速。
   - `interval_velocity`：音程大小（半音/12，特徵第 2 欄）除以跟前一音的
     時間間隔（同樣跳的距離，時間越少越難，PianoPlayer 的 `pp_cost` 也是
     同一套 dx/dt 邏輯；排除和弦內同時發聲的音符，避免除以接近 0 的時間）。
   - `chord_complexity`：和弦內音數（特徵第 9 欄還原回原始音數）的
     平均值——同時按的鍵越多，手型/跨度要求越高。
   - `finger_cost`：PianoPlayer 的 `pp_cost_log`（特徵最後一欄）平均值
     ——直接是「手指移動物理成本」的現成估計，不用自己設計。
3. 對全部 150 首曲子，四個訊號各自做 z-score 正規化（減平均除標準差），
   取平均當最終 `difficulty_score`——先用等權重，不做沒有根據的加權；
   如果 `validate_piece_difficulty.py` 驗證發現某個訊號方向不對，再回來
   調整，不要一開始就臆測權重該怎麼分配。

用法
----
  python piece_difficulty.py
  （預設掃 ../PianoFingeringDataset_v1.2/PianoFingeringDataset_v1.2/，
  輸出 piece_difficulty_scores.csv）
"""

from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

from pig_pipeline import build_piece_sequence, piece_id_from_path

DEFAULT_DATASET_ROOT = os.path.join(
    os.path.dirname(__file__), "..", "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2",
)

# build_note_features() 的欄位順序（見 pig_pipeline.py），搭配
# include_pp_aux=True 時最後再加 5 維 one-hot + 1 維 pp_cost_log。
COL_INTERVAL = 1
COL_N_IN_CHORD_NORM = 8
COL_PP_COST_LOG = 15  # 10 base + 5 finger one-hot + 1 pp_cost_log（最後一欄）


def list_pig_pieces(dataset_root: str = DEFAULT_DATASET_ROOT) -> list[dict]:
    """掃 FingeringFiles/，依曲子編號分組、每組取第一個標註檔當代表
    （同一首曲子不同標註者的音符內容完全相同，難度分數不需要每個標註者
    都算一次），解析 ScorePDF/ 檔名取出作曲家/曲名。
    """
    fingering_dir = os.path.join(dataset_root, "FingeringFiles")
    scorepdf_dir = os.path.join(dataset_root, "ScorePDF")

    by_piece_id: dict[int, str] = {}
    for file_path in sorted(glob.glob(os.path.join(fingering_dir, "*.txt"))):
        pid = piece_id_from_path(file_path)
        if pid not in by_piece_id:
            by_piece_id[pid] = file_path

    titles: dict[int, tuple[str, str]] = {}
    for pdf_path in glob.glob(os.path.join(scorepdf_dir, "*.pdf")):
        name = os.path.splitext(os.path.basename(pdf_path))[0]
        match = re.match(r"(\d+)_([A-Za-z-]+)_(.+)", name)
        if match:
            pid = int(match.group(1))
            titles[pid] = (match.group(2), match.group(3).replace("_", " "))

    pieces = []
    for pid in sorted(by_piece_id):
        composer, title = titles.get(pid, ("Unknown", "Unknown"))
        pieces.append({"piece_id": pid, "file_path": by_piece_id[pid], "composer": composer, "title": title})
    return pieces


def _hand_signals(file_path: str, hand_channel: int) -> tuple[float, float, float, float] | None:
    """回傳 (note_density, interval_velocity, chord_complexity, finger_cost)
    單手的四個原始訊號，這手資料不足時回傳 None。
    """
    piece = build_piece_sequence(file_path, hand_channel, include_pp_aux=True)
    if piece is None or len(piece.events) < 2:
        return None
    return signals_from_features(np.array([e.onset for e in piece.events]), piece.X)


def signals_from_features(onsets: np.ndarray, X: np.ndarray) -> tuple[float, float, float, float] | None:
    """四個難度訊號的實際公式；PIG（`_hand_signals`）和 CIPI（`cipi_difficulty.py`）
    共用這一份，確保兩邊特徵定義完全一致。

    onsets：每個音的起音時間（秒）；X：`build_note_features` + pp_aux 的特徵矩陣
    （NUM_FEATURES_PP_AUX 欄）。
    """
    if len(onsets) < 2:
        return None
    span = onsets[-1] - onsets[0]
    if span <= 0:
        return None

    note_density = len(onsets) / span

    # 音程「速度」而不是原始跨度：同樣的跳動距離，慢慢彈（時間夠用）比快速
    # 彈（時間很趕）輕鬆很多，PianoPlayer 自己的 pp_cost 已經是這個邏輯
    # （dx/dt），這裡讓音程訊號也一致套用，不要讓「跨度大但彈很慢」被誤判
    # 成難（驗證時發現 Satie Gymnopédie 正是因為這個原因被高估）。和弦內
    # 同時按下的音符 onset 相同（ioi≈0），不是真的「手指移動」，要排除，
    # 否則除以接近 0 的時間會產生假的極端值。
    ioi = np.diff(onsets, prepend=onsets[0])
    sequential = ioi > 0.02  # 排除和弦內同時發聲的音符對
    if sequential.any():
        interval_velocity = float(
            (np.abs(X[sequential, COL_INTERVAL]) / ioi[sequential]).mean()
        )
    else:
        interval_velocity = 0.0

    chord_complexity = float((X[:, COL_N_IN_CHORD_NORM] * 5.0).mean())
    finger_cost = float(X[:, COL_PP_COST_LOG].mean())
    return note_density, interval_velocity, chord_complexity, finger_cost


def compute_piece_signals(file_path: str) -> dict | None:
    """兩手分別算，再平均代表整首曲子；任一手資料不足就只用另一手；
    兩手都沒有就回傳 None（呼叫端負責跳過並記警告，不中斷整批）。
    """
    hands = [_hand_signals(file_path, ch) for ch in (0, 1)]
    hands = [h for h in hands if h is not None]
    if not hands:
        return None
    arr = np.array(hands)
    note_density, interval_velocity, chord_complexity, finger_cost = arr.mean(axis=0)
    return {
        "note_density": note_density, "interval_velocity": interval_velocity,
        "chord_complexity": chord_complexity, "finger_cost": finger_cost,
    }


SIGNAL_COLUMNS = ["note_density", "interval_velocity", "chord_complexity", "finger_cost"]

DEFAULT_TIERS_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "piece_tiers.csv")


def list_all_pieces(tiers_csv: str = DEFAULT_TIERS_CSV) -> list[dict]:
    """混合曲庫（PIG＋CIPI）版的 piece_id → file_path/composer/title 查詢表。

    跟 `list_pig_pieces()` 不同：這個直接讀已經分級好的 `piece_tiers.csv`
    （混合曲庫上線後，裡面同時有 PIG 150 首和 CIPI Henle 1~3 級的曲子），
    不是重新掃 PIG 資料夾——UI／過關判定／產生正式樂譜這些只需要「這個
    piece_id 對應哪個檔案」的地方統一改用這個，PIG 和 CIPI 曲子一視同仁。
    `list_pig_pieces()` 本身保留不變，給 `piece_difficulty.py` 自己重算
    PIG 難度分數時用。
    """
    df = pd.read_csv(tiers_csv)
    return df[["piece_id", "file_path", "composer", "title"]].to_dict("records")


_ILLEGAL_FILENAME_CHARS = str.maketrans("", "", '<>:"/\\|?*')


def piece_output_name(piece_id: int, composer: str, title: str) -> str:
    """`transcribe_notes.transcribe_pig_piece()` 和 `learning_gate._piece_output_name()`
    都要用同一個檔名規則才找得到同一份輸出檔，统一成這支函式，不要各自維護一份。

    2026-12-15 混合曲庫踩到的真 bug：CIPI 有些曲名本身帶雙引號（例如
    `Piece from the "London Music Book"`），原本只有 `.replace(" ", "_")`，
    雙引號在 Windows 檔名裡是非法字元，寫檔直接 `OSError: [Errno 22]
    Invalid argument`。這裡把 Windows／macOS 都不允許的檔名字元
    （`<>:"/\\|?*`）整個拿掉，不只處理空白。
    """
    raw = f"{piece_id}_{composer}_{title}".replace(" ", "_")
    return raw.translate(_ILLEGAL_FILENAME_CHARS)


def score_all_pieces(pieces: list[dict]) -> pd.DataFrame:
    rows = []
    for p in pieces:
        signals = compute_piece_signals(p["file_path"])
        if signals is None:
            print(f"  跳過 piece_id={p['piece_id']}（{p['composer']} {p['title']}）：兩手資料都不足。")
            continue
        rows.append({**p, **signals})

    df = pd.DataFrame(rows)
    for col in SIGNAL_COLUMNS:
        z = (df[col] - df[col].mean()) / df[col].std()
        df[f"{col}_z"] = z
    df["difficulty_score"] = df[[f"{c}_z" for c in SIGNAL_COLUMNS]].mean(axis=1)
    return df.sort_values("difficulty_score", ascending=False).reset_index(drop=True)


def main() -> None:
    pieces = list_pig_pieces()
    print(f"找到 {len(pieces)} 首 PIG 曲子，開始算難度訊號（會跑一次 PianoPlayer，第一次較久，"
          f"之後靠 pp_aux_cache/ 加速）...")
    df = score_all_pieces(pieces)
    out_csv = "piece_difficulty_scores.csv"
    df.to_csv(out_csv, index=False)

    print(f"\n成功算出 {len(df)}/{len(pieces)} 首曲子的難度分數，已存到 {out_csv}\n")
    print("=== 分數最高（推測最難）的 10 首 ===")
    for _, row in df.head(10).iterrows():
        print(f"  {row['difficulty_score']:+.2f}  [{row['piece_id']:>3}] {row['composer']} - {row['title']}")
    print("\n=== 分數最低（推測最簡單）的 10 首 ===")
    for _, row in df.tail(10).iloc[::-1].iterrows():
        print(f"  {row['difficulty_score']:+.2f}  [{row['piece_id']:>3}] {row['composer']} - {row['title']}")


if __name__ == "__main__":
    main()

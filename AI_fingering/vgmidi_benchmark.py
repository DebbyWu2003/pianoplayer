"""用 VGMIDI 資料集驗證 expression_analysis.py 的規則式 valence/arousal 有沒有道理。

VGMIDI（Ferreira & Whitehead, ISMIR'19）對 200 首遊戲配樂鋼琴改編 MIDI，各找約 30 位受試者
做逐小節的 valence/arousal 標註（[-1, 1]）。這裡把每首曲子多位標註者的結果平均成一組
「人類共識」，跟 midi_expression_features.py + expression_analysis.compute_expression() 算出來
的逐小節 valence/arousal 做 Pearson 相關係數比對。

這驗證的是「規則式訊號能不能對到人類聽感的大方向」，不是「情緒偵測模型準不準」——本來就是
規則式建議，不是訓練出來的模型。VGMIDI 是遊戲配樂改編，跟古典鋼琴曲目風格不同，相關係數高
只能當作方法論可行性的佐證，不是系統在目標曲目（Bach/Mozart/Chopin）上有效的直接證據。

使用方式:
    python vgmidi_benchmark.py --data vgmidi_data
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import sys

from expression_analysis import compute_expression
from midi_expression_features import build_measure_features_from_midi

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _load_pieces(annotations_dir: str) -> dict[str, dict]:
    """讀取所有 vgmidi_raw_*.json，回傳 {unique_id: {name, midi, measures, valence_raters, arousal_raters}}。

    不同 round 的檔案各自有自己的 piece0/piece1/... 編號，同一個實際曲子可能在兩個檔案裡
    各出現一次、各有一批獨立標註者，這裡跟 VGMIDI 官方 build_dataset.py 一樣，把它們當成
    獨立樣本處理，不嘗試合併去重（简单、也不會引入我們自己的合併邏輯風險）。
    """
    pieces: dict[str, dict] = {}
    round_idx = 0
    for json_path in sorted(glob.glob(os.path.join(annotations_dir, "vgmidi_raw_*.json"))):
        round_idx += 1
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        raw_pieces = data["pieces"]
        for annotation_id, ann in data["annotations"].items():
            piece_id = annotation_id.split("_")[0]
            if piece_id not in raw_pieces:
                continue
            unique_id = f"r{round_idx}_{piece_id}"
            if unique_id not in pieces:
                pieces[unique_id] = {
                    "name": raw_pieces[piece_id]["name"],
                    "midi": raw_pieces[piece_id]["midi"],
                    "measures": raw_pieces[piece_id]["measures"],
                    "valence_raters": [],
                    "arousal_raters": [],
                }
            expected_len = pieces[unique_id]["measures"]
            if len(ann["valence"]) == expected_len and len(ann["arousal"]) == expected_len:
                pieces[unique_id]["valence_raters"].append(ann["valence"])
                pieces[unique_id]["arousal_raters"].append(ann["arousal"])

    return pieces


def _consensus(raters: list[list[float]]) -> list[float] | None:
    if not raters:
        return None
    n = len(raters[0])
    return [statistics.fmean(r[i] for r in raters) for i in range(n)]


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return None
    return cov / (var_x * var_y) ** 0.5


def evaluate(data_dir: str) -> dict:
    annotations_dir = os.path.join(data_dir, "labelled", "annotations")
    midi_dir = os.path.join(data_dir, "labelled", "midi")

    pieces = _load_pieces(annotations_dir)
    print(f"標註檔案讀到 {len(pieces)} 個 (round, piece) 樣本")

    rows: list[dict] = []
    skipped_no_midi = 0
    skipped_no_raters = 0
    length_mismatches: list[int] = []

    for unique_id, piece in pieces.items():
        midi_path = os.path.join(midi_dir, piece["midi"])
        if not os.path.isfile(midi_path):
            skipped_no_midi += 1
            continue

        gt_valence = _consensus(piece["valence_raters"])
        gt_arousal = _consensus(piece["arousal_raters"])
        if gt_valence is None or gt_arousal is None:
            skipped_no_raters += 1
            continue

        features = build_measure_features_from_midi(midi_path)
        if not features:
            continue
        expr = compute_expression(features)

        pred_valence = [e.valence for e in expr]
        pred_arousal = [e.arousal for e in expr]

        n = min(len(gt_valence), len(pred_valence))
        if n != len(gt_valence):
            length_mismatches.append(abs(len(gt_valence) - len(pred_valence)))

        has_key_info = sum(f.has_key_info for f in features) / len(features) >= 0.5

        rows.append(
            {
                "id": unique_id,
                "name": piece["name"],
                "n_raters": len(piece["valence_raters"]),
                "n_measures_gt": len(gt_valence),
                "n_measures_pred": len(pred_valence),
                "has_key_info": has_key_info,
                "valence_r": _pearson(gt_valence[:n], pred_valence[:n]),
                "arousal_r": _pearson(gt_arousal[:n], pred_arousal[:n]),
            }
        )

    print(f"略過（找不到 MIDI 檔）: {skipped_no_midi}")
    print(f"略過（沒有符合長度的標註者）: {skipped_no_raters}")
    if length_mismatches:
        print(
            f"小節數對不齊的曲子: {len(length_mismatches)}/{len(rows)}"
            f"（平均差 {statistics.fmean(length_mismatches):.1f} 小節，已截斷取較短者比較）"
        )

    return {"rows": rows}


def _summarize(rows: list[dict], label: str) -> None:
    valence_rs = [r["valence_r"] for r in rows if r["valence_r"] is not None]
    arousal_rs = [r["arousal_r"] for r in rows if r["arousal_r"] is not None]
    print(f"\n--- {label}（{len(rows)} 首曲子）---")
    if valence_rs:
        print(f"valence 相關係數: 平均 {statistics.fmean(valence_rs):+.3f}，中位數 {statistics.median(valence_rs):+.3f}")
    else:
        print("valence 相關係數: 無資料")
    if arousal_rs:
        print(f"arousal 相關係數: 平均 {statistics.fmean(arousal_rs):+.3f}，中位數 {statistics.median(arousal_rs):+.3f}")
    else:
        print("arousal 相關係數: 無資料")


def main() -> None:
    parser = argparse.ArgumentParser(description="VGMIDI 相關係數驗證。")
    parser.add_argument("--data", default="vgmidi_data", help="VGMIDI 資料根目錄（含 labelled/midi、labelled/annotations）")
    parser.add_argument("--csv", default="vgmidi_benchmark_results.csv", help="逐曲結果輸出 CSV 路徑")
    args = parser.parse_args()

    result = evaluate(args.data)
    rows = result["rows"]

    if not rows:
        print("沒有任何可比對的曲子，請確認 --data 路徑正確。")
        sys.exit(1)

    _summarize(rows, "全部曲子")
    _summarize([r for r in rows if r["has_key_info"]], "有調性標記")
    _summarize([r for r in rows if not r["has_key_info"]], "沒有調性標記（valence 退回大調預設）")

    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n逐曲結果已存: {args.csv}")


if __name__ == "__main__":
    main()

"""混合曲庫：幫 piece_tiers.csv 裡每一首 CIPI 曲子產生指法/PDF/參考指法 JSON
（`learning_app_previews/` 底下），PIG 150 首不受影響（這支只處理 source=="CIPI"
的列）。單首失敗不中斷整批，失敗清單印在最後，沿用本專案一貫做法
（`cipi_difficulty.py` 的 `_safe_movement_signals` 也是同樣的設計）。

用法
----
  python generate_mixed_repertoire_assets.py                # 全部 CIPI 曲子
  python generate_mixed_repertoire_assets.py --limit 5       # 只做前 5 首，測試用
  python generate_mixed_repertoire_assets.py --skip-existing # 跳過已經產生過的（預設行為）
"""

from __future__ import annotations

import argparse
import os
import time

import pandas as pd

from learning_gate import REFERENCE_DIR
from piece_difficulty import list_all_pieces, piece_output_name
from transcribe_notes import transcribe_pig_piece

TIERS_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "piece_tiers.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="就算已經產生過也重做")
    args = ap.parse_args()

    df = pd.read_csv(TIERS_CSV)
    cipi_rows = df[df["source"] == "CIPI"].sort_values("piece_id")
    if args.limit:
        cipi_rows = cipi_rows.head(args.limit)

    pieces_by_id = {p["piece_id"]: p for p in list_all_pieces(TIERS_CSV)}

    total = len(cipi_rows)
    ok, skipped, failed = 0, 0, []
    t0 = time.time()
    for i, (_, row) in enumerate(cipi_rows.iterrows(), 1):
        piece_id = int(row["piece_id"])
        match = pieces_by_id[piece_id]
        name = piece_output_name(match["piece_id"], match["composer"], match["title"])
        pdf_path = os.path.join(REFERENCE_DIR, f"{name}_fingered.pdf")
        if not args.force and os.path.exists(pdf_path):
            skipped += 1
            continue
        try:
            transcribe_pig_piece(piece_id, None, REFERENCE_DIR)
            ok += 1
        except Exception as exc:  # 單首失敗不中斷整批
            failed.append((piece_id, row["composer"], row["title"], f"{type(exc).__name__}: {exc}"))
            print(f"  ⚠️ piece_id={piece_id}（{row['composer']} - {row['title']}）失敗：{exc}")
        if i % 10 == 0 or i == total:
            print(f"進度 {i}/{total}（成功 {ok}、跳過 {skipped}、失敗 {len(failed)}，"
                  f"已花 {time.time() - t0:.0f} 秒）", flush=True)

    print(f"\n完成：成功 {ok}、跳過（已存在）{skipped}、失敗 {len(failed)}/{total}")
    if failed:
        print("失敗清單：")
        for piece_id, composer, title, err in failed:
            print(f"  [{piece_id}] {composer} - {title}：{err}")


if __name__ == "__main__":
    main()

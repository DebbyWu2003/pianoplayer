"""快速診斷：MediaPipe 手部偵測的「掉幀率」跟哪個錄音的不確定比例有沒有關係。

對每筆錄音，統計每個音符時間窗內，Handskeleton 完全沒有偵測到任何一隻手
（Left/Right 皆為 null 或整格缺失）的比例，跟 prototype 腳本量到的「低信心
比例」放在一起比較，幫助判斷高不確定比例是「MediaPipe 追蹤失敗」還是
「手指真的移動太快/太模糊，幾何比對本身判斷不出來」。
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from pianovam_finger_prototype import FPS, load_handskeleton, load_tsv  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), "pianovam_sample")
RECORDS = {
    "2024-02-14_19-10-09": ("Yonghyun", "Advanced", 20.9),
    "2024-02-17_21-44-37": ("Changyun", "Beginner", 5.3),
    "2024-02-15_20-07-54": ("Doha", "Intermediate", 29.3),
    "2024-09-02_12-45-12": ("Junhyung", "Advanced", 3.0),
    "2024-09-04_16-13-44": ("jiwoo", "Beginner", 0.7),
    "2024-09-04_19-52-57": ("Minwook", "Advanced", 47.1),
}

for record, (performer, skill, amb_pct) in RECORDS.items():
    notes = load_tsv(DATA_DIR, record)
    hs = load_handskeleton(DATA_DIR, record)

    no_hand_frame_ratios = []
    for _, row in notes.iterrows():
        start_frame = int(np.floor(row["onset"] * FPS))
        end_frame = max(start_frame, int(np.ceil(row["key_offset"] * FPS)))
        total = end_frame - start_frame + 1
        no_hand = 0
        for fid in range(start_frame, end_frame + 1):
            frame = hs.get(str(fid))
            if frame is None or (not frame.get("Left") and not frame.get("Right")):
                no_hand += 1
        no_hand_frame_ratios.append(no_hand / total)

    avg_dropout = float(np.mean(no_hand_frame_ratios))
    pct_notes_any_dropout = float(np.mean([r > 0 for r in no_hand_frame_ratios])) * 100
    print(
        f"{record}  {performer:<10} {skill:<12} 低信心比例={amb_pct:>5}%  "
        f"平均掉幀率={avg_dropout:.1%}  至少掉一幀的音符比例={pct_notes_any_dropout:.1f}%  "
        f"(n_notes={len(notes)})"
    )

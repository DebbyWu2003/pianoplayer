"""真正的 88 鍵鋼琴鍵位座標表——取代 `pianovam_finger_prototype.py` 原本
「白鍵等距＋黑鍵取中點」的簡化版本。

查證依據
--------
1. 標準鋼琴一個八度（7 個白鍵）寬度 164~165mm，本專案採 165.1mm；白鍵寬
   23.5mm、黑鍵寬 13.7mm（業界通用規格，多份鋼琴技師/尺寸參考資料一致）。
   跟 `pig_pipeline.py` 既有的 `keybsize = 16.5` cm（換算 165mm）幾乎完全
   吻合，是個交叉驗證。
2. 黑鍵定位：反推自實際在用的鋼琴鍵盤 SVG 繪製套件
   （github.com/jesperdj/pianokeys，MIT 授權）原始碼——白鍵等寬緊鄰排列時，
   黑鍵中心點在數學上剛好等於「左右兩個相鄰白鍵中心點的中點」，證實這是
   業界標準簡化，不是本專案自己湊的。

修正的地方（跟舊版 `KEY_X_RATIO` 的差異）
------------------------------------------
舊版把 52 個白鍵當成「52 個點」，用 `index / 51` 正規化，兩端點正好落在
校正時點擊的角點上；但實際上使用者點的角點是**最外側琴鍵的外緣**，不是
鍵的中心。正確模型應該把 52 個白鍵當成「52 個等寬的鍵」平鋪滿整個校正
範圍，白鍵中心在 `(index + 0.5) / 52`。兩種算法在鍵盤中間幾乎沒有差異，
但在最低音／最高音附近，舊版誤差可以到 0.5 個琴鍵寬（跟
`HIT_TOLERANCE_KEYS = 0.6` 的容忍值同量級）——這支模組修正這個系統性偏差。

用法
----
  from piano_key_geometry import KEY_X_RATIO, KEY_WIDTH_NORM
  # 取代 pianovam_finger_prototype.py 原本自己定義的同名變數
"""

from __future__ import annotations

OCTAVE_WIDTH_MM = 165.1
N_WHITE_PER_OCTAVE = 7
WHITE_KEY_WIDTH_MM = OCTAVE_WIDTH_MM / N_WHITE_PER_OCTAVE  # 23.586mm
BLACK_KEY_WIDTH_MM = 13.7  # 僅供參考／未來若做寬度感知的命中判斷可用

WHITE_PITCH_CLASSES = {0, 2, 4, 5, 7, 9, 11}  # C D E F G A B（C=0 起算）
MIDI_LOW, MIDI_HIGH = 21, 108  # A0..C8，88 鍵


def _white_key_index_table() -> dict[int, int]:
    """MIDI note -> 這是全鍵盤第幾個白鍵（0-indexed），只給白鍵。"""
    idx = 0
    table: dict[int, int] = {}
    for m in range(MIDI_LOW, MIDI_HIGH + 1):
        if m % 12 in WHITE_PITCH_CLASSES:
            table[m] = idx
            idx += 1
    return table


_WHITE_IDX = _white_key_index_table()
N_WHITE = len(_WHITE_IDX)  # 52
KEY_WIDTH_NORM = 1.0 / N_WHITE  # 一個白鍵寬度的正規化尺度（新：1/52，舊版是 1/51）


def build_key_x_ratio_table() -> dict[int, float]:
    """MIDI note -> 正規化水平位置 [0,1]，0=鍵盤最左邊緣，1=最右邊緣。

    白鍵中心 = (index + 0.5) / 52（52 個等寬鍵平鋪滿整個校正範圍，跟使用者
    點的角點語意一致：角點是最外側琴鍵的外緣，不是鍵的中心）。
    黑鍵中心 = 左右兩個相鄰白鍵中心的中點（見檔頭說明，等同白鍵間的邊界）。
    """
    table: dict[int, float] = {}
    for m in range(MIDI_LOW, MIDI_HIGH + 1):
        if m in _WHITE_IDX:
            table[m] = (_WHITE_IDX[m] + 0.5) / N_WHITE
        else:
            left_white, right_white = m - 1, m + 1  # 黑鍵一定夾在兩個白鍵之間
            left_ratio = (_WHITE_IDX[left_white] + 0.5) / N_WHITE
            right_ratio = (_WHITE_IDX[right_white] + 0.5) / N_WHITE
            table[m] = (left_ratio + right_ratio) / 2.0
    return table


KEY_X_RATIO = build_key_x_ratio_table()


if __name__ == "__main__":
    # 跟舊版 pianovam_finger_prototype.KEY_X_RATIO 比較誤差大小
    import sys

    sys.path.insert(0, ".")
    from pianovam_finger_prototype import KEY_X_RATIO as OLD_TABLE

    print(f"白鍵寬度：{WHITE_KEY_WIDTH_MM:.3f}mm，容忍值對應約 "
          f"{0.6 * WHITE_KEY_WIDTH_MM:.1f}mm")
    print(f"{'MIDI':>5} {'舊版':>8} {'新版':>8} {'差異(琴鍵寬)':>14}")
    diffs = []
    for m in range(MIDI_LOW, MIDI_HIGH + 1):
        old, new = OLD_TABLE[m], KEY_X_RATIO[m]
        diff_in_keys = (new - old) / KEY_WIDTH_NORM
        diffs.append(abs(diff_in_keys))
        if m in (MIDI_LOW, MIDI_LOW + 1, MIDI_LOW + 2, 60, MIDI_HIGH - 2, MIDI_HIGH - 1, MIDI_HIGH):
            print(f"{m:>5} {old:>8.4f} {new:>8.4f} {diff_in_keys:>+14.3f}")
    print(f"\n全部 88 鍵差異：最大 {max(diffs):.3f} 個琴鍵寬，平均 {sum(diffs)/len(diffs):.3f} 個琴鍵寬")

"""產生 2026-10-01「特徵組合系統化搜尋 + 資料擴增遷移」實驗 v2 報告的簡報（.pptx）。

視覺風格延續 build_feature_selection_and_augmentation_ppt.py / build_advisor_tasks_ppt.py
（米白底、Georgia大標、Consolas小標籤、鋼琴鍵裝飾條），色票/字體/輔助函式直接沿用同一套
token，讓這份簡報跟之前交出去的放在一起不會突兀。

內容取材自 AI_fingering/docs/feature_search_and_augmentation_v2_2026-10-01.md，
所有數字都對應該報告與對應的 outputs_*/*.csv 結果。任務A/B之後同一天又追加了
兩件事：混合擴增設定（RH無擴增+LH擴增，從既有結果重新組合，不需重訓）、
任務C（模型正則化，對照「過擬合」假說，結果是負面的）——這份簡報已包含這兩項。

用法：python build_feature_search_and_augmentation_v2_ppt.py
輸出：C:\\pianoplayer\\Feature_Search_and_Augmentation_v2_2026-10-01.pptx
"""

from __future__ import annotations

from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

# ---------------------------------------------------------------------------
# 色票 / 字體（跟前一版簡報同一套 token）
# ---------------------------------------------------------------------------
BG = RGBColor(0xEF, 0xEC, 0xE3)
CARD = RGBColor(0xF8, 0xF6, 0xEE)
DARK = RGBColor(0x1E, 0x1A, 0x16)
GOLD = RGBColor(0x8A, 0x65, 0x26)
MUTED = RGBColor(0x5B, 0x56, 0x4C)
FAINT = RGBColor(0x94, 0x8C, 0x7A)
WHITE_KEY = RGBColor(0xF8, 0xF6, 0xEE)
BLACK_KEY = RGBColor(0x1E, 0x1A, 0x16)
GOOD = RGBColor(0x3F, 0x6B, 0x4A)
WARN = RGBColor(0xA8, 0x4A, 0x3B)

F_EYEBROW = "Consolas"
F_TITLE = "Georgia"
F_BODY = "Calibri"

SLIDE_W = Emu(12191695)
SLIDE_H = Emu(6858000)
MARGIN_L = Emu(594360)
NO_GRID_TABLE_STYLE = "{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"

TOTAL_SLIDES = 13


def new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def blank_slide(prs: Presentation):
    layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(layout)
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_W, SLIDE_H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG
    bg.line.fill.background()
    bg.shadow.inherit = False
    return slide


def _set_run(run, font=F_BODY, size=11, bold=False, color=DARK, italic=False):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def add_text(slide, left, top, width, height, text, font=F_BODY, size=11, bold=False,
             color=DARK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=None,
             italic=False):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if line_spacing:
            p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        _set_run(run, font=font, size=size, bold=bold, color=color, italic=italic)
    return box


def add_eyebrow(slide, text, top=Emu(566928), left=MARGIN_L, width=Emu(9000000)):
    return add_text(slide, left, top, width, Emu(274320), text, font=F_EYEBROW, size=12.5,
                     bold=True, color=GOLD)


def add_page_number(slide, n):
    return add_text(slide, Emu(10408615), Emu(585216), Emu(1188720), Emu(274320),
                     f"{n:02d} \u2014 {TOTAL_SLIDES:02d}", font=F_EYEBROW, size=11,
                     color=FAINT, align=PP_ALIGN.RIGHT)


def add_footer(slide, text):
    return add_text(slide, MARGIN_L, Emu(6473952), Emu(9000000), Emu(274320), text,
                     font=F_EYEBROW, size=9.5, color=FAINT)


def add_title(slide, text, top=Emu(841248), size=30, width=Emu(10789920), height=Emu(822960)):
    return add_text(slide, MARGIN_L, top, width, height, text, font=F_TITLE, size=size,
                     bold=True, color=DARK)


def header_block(slide, page_no, eyebrow, title, title_size=28, title_top=Emu(841248)):
    add_eyebrow(slide, eyebrow)
    add_page_number(slide, page_no)
    add_title(slide, title, top=title_top, size=title_size)


def add_card(slide, left, top, width, height, fill=CARD):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    try:
        shp.adjustments[0] = 0.06
    except Exception:
        pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_stat_card(slide, left, top, width, height, big, label, sub=None, big_color=DARK):
    add_card(slide, left, top, width, height)
    pad = Emu(182880)
    add_text(slide, left + pad, top + Emu(137160), width - 2 * pad, Emu(548640), big,
              font=F_TITLE, size=26, bold=True, color=big_color)
    add_text(slide, left + pad, top + Emu(685800), width - 2 * pad, Emu(365760), label,
              font=F_EYEBROW, size=9.5, bold=True, color=GOLD)
    if sub:
        add_text(slide, left + pad, top + height - Emu(548640), width - 2 * pad, Emu(502920),
                  sub, font=F_BODY, size=9, color=MUTED, line_spacing=1.15)
    return None


def add_table(slide, left, top, width, height, headers, rows, col_widths=None,
              header_size=10.5, body_size=11, first_col_bold=True, row_colors=None):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    gframe = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    tbl = gframe.table
    tbl._tbl.find(qn("a:tblPr")).set("firstRow", "1")
    tbl._tbl.find(qn("a:tblPr")).set("bandRow", "1")
    style_el = tbl._tbl.find(qn("a:tblPr")).find(qn("a:tableStyleId"))
    if style_el is None:
        style_el = tbl._tbl.find(qn("a:tblPr")).makeelement(qn("a:tableStyleId"), {})
        tbl._tbl.find(qn("a:tblPr")).append(style_el)
    style_el.text = NO_GRID_TABLE_STYLE

    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = w

    for ci, htext in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = BG
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = htext
        _set_run(run, font=F_EYEBROW, size=header_size, bold=True, color=FAINT)

    for ri, row in enumerate(rows):
        fill = CARD if ri % 2 == 0 else BG
        text_color_row = row_colors[ri] if row_colors else None
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = fill
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = str(val)
            bold = first_col_bold and ci == 0
            color = text_color_row if text_color_row else DARK
            _set_run(run, font=F_BODY, size=body_size, bold=bold, color=color)
    return gframe


def add_bullets(slide, left, top, width, height, items, size=13, gap=Pt(8), color=MUTED, bullet_color=GOLD):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = gap
        r1 = p.add_run()
        r1.text = "\u2014  "
        _set_run(r1, font=F_EYEBROW, size=size, bold=True, color=bullet_color)
        r2 = p.add_run()
        r2.text = item
        _set_run(r2, font=F_BODY, size=size, color=color)
    return box


def add_quote_card(slide, left, top, width, height, quote, cite):
    add_card(slide, left, top, width, height, fill=CARD)
    pad = Emu(228600)
    add_text(slide, left + pad, top + Emu(137160), Emu(365760), Emu(365760), "\u201C",
             font=F_TITLE, size=30, bold=True, color=GOLD)
    add_text(slide, left + pad + Emu(365760), top + Emu(182880), width - 2 * pad - Emu(365760),
             height - Emu(731520), quote, font=F_BODY, size=12.5, color=DARK,
             italic=True, line_spacing=1.3)
    add_text(slide, left + pad, top + height - Emu(411480), width - 2 * pad, Emu(320040),
             cite, font=F_EYEBROW, size=10, color=FAINT)


# ---------------------------------------------------------------------------
# 建立簡報
# ---------------------------------------------------------------------------
prs = new_deck()

# --- Slide 1: 標題 ------------------------------------------------------
s = blank_slide(prs)
add_text(s, MARGIN_L, Emu(1554480), Emu(9144000), Emu(365760),
         "系統化搜尋實驗 v2 \u00b7 FEATURE SEARCH + AUGMENTATION", font=F_EYEBROW, size=13,
         bold=True, color=GOLD)
add_text(s, MARGIN_L, Emu(1965960), Emu(10789920), Emu(1828800),
         "68.0% 沒被打破，但找到更穩的答案", font=F_TITLE, size=42, bold=True, color=DARK)
add_text(s, MARGIN_L, Emu(3429000), Emu(9700000), Emu(1000000),
         "用貪婪前向選擇取代窮舉／單特徵消融，系統化搜尋10維特徵的組合；"
         "把09-27報告驗證過的資料擴增設定真正遷移到本專案主力的10維工程特徵模型上；"
         "再加碼驗證混合擴增設定與模型正則化兩個後續方向。",
         font=F_BODY, size=16, color=MUTED, line_spacing=1.25)
key_y = Emu(4600000)
white_w, white_h = Emu(566928), Emu(914400)
for i in range(18):
    x = MARGIN_L + i * white_w
    k = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, key_y, white_w, white_h)
    k.fill.solid(); k.fill.fore_color.rgb = WHITE_KEY; k.line.fill.background(); k.shadow.inherit = False
black_xs = [1060704, 1627632, 2761488, 3328416, 3895344, 5029200, 5596128,
            6729984, 7296912, 7863840, 8997696, 9564624]
for x in black_xs:
    k = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(x), key_y, Emu(201168), Emu(566928))
    k.fill.solid(); k.fill.fore_color.rgb = BLACK_KEY; k.line.fill.background(); k.shadow.inherit = False
add_text(s, MARGIN_L, Emu(5750000), Emu(10000000), Emu(320040),
         "feature_forward_selection_ifr.py \u00b7 aug_markov_nofilter_ifr.py \u00b7 "
         "regularization_sweep_ifr.py \u2014 2026-10-01",
         font=F_EYEBROW, size=11.5, color=FAINT)

# --- Slide 2: 摘要 --------------------------------------------------------
s = blank_slide(prs)
header_block(s, 1, "摘要 \u00b7 SUMMARY", "任務A部分正面、任務B正面、任務C負面")
card_w, card_h, gap = Emu(5420000), Emu(2750000), Emu(160000)
cx = MARGIN_L
cy = Emu(2050000)
stats = [
    ("67.21% \u00b1 0.17pt", "任務A：系統化特徵組合搜尋",
     "4維候選子集（core + n_in_chord_norm）3種子平均比10維基準（66.81%\u00b10.98pt）高"
     "+0.40pt、標準差只剩1/6；沒有穩健打破68.0%\u2014\u2014這個數字本身在種子噪訊上緣。"),
    ("68.23% \u00b1 0.57pt", "任務B：資料擴增遷移 + 混合設定",
     "「無5%篩選」擴增遷移到10維模型，LH +1.40pt、RH \u22120.72pt；混合設定（RH無擴增+LH"
     "擴增）68.23%是三種設定裡最好，建議採用。"),
]
big_colors = [GOLD, GOOD]
for i, (big, label, sub) in enumerate(stats):
    add_stat_card(s, cx + i * (card_w + gap), cy, card_w, card_h, big, label, sub,
                  big_color=big_colors[i])
add_card(s, MARGIN_L, Emu(4950000), Emu(11000232), Emu(900000))
add_text(s, MARGIN_L + Emu(228600), Emu(5070000), Emu(10500000), Emu(650000),
         "任務C（模型正則化，對照過擬合假說）：負面——更高dropout／L2／縮小LSTM三種手段"
         "全部比不加正則化差，也沒追上4維子集，顯示特徵選擇才是真正有效的處方。",
         font=F_BODY, size=12.5, bold=True, color=WARN, line_spacing=1.3)
add_text(s, MARGIN_L, Emu(6000000), Emu(10800000), Emu(500000),
         "評估方法全程一致：train 31-150／test 1-30依作曲家、不用35-fold；任何正面結果都"
         "補跑3個種子才下結論。",
         font=F_BODY, size=11.5, color=MUTED, line_spacing=1.3)

# --- Slide 3: 任務A - 方法 ------------------------------------------------
s = blank_slide(prs)
header_block(s, 2, "任務A \u00b7 METHOD", "貪婪前向選擇，而不是窮舉或單特徵消融")
add_text(s, MARGIN_L, Emu(1850000), Emu(11000232), Emu(500000),
         "10維特徵窮舉需2\u00b9\u2070=1024次訓練，不現實。用既有單特徵LOO消融證據把10個特徵分三組（每手分開）：",
         font=F_BODY, size=13, color=DARK, line_spacing=1.3)
headers = ["分組", "RH", "LH", "依據"]
rows = [
    ["core（強制最先加入）", "is_black, interval,\nduration_log", "is_black, interval",
     "兩手一致有幫助；\nduration_log對RH穩健"],
    ["ambiguous（真正貪婪搜尋）", "onset_vel_norm, pitch_norm,\nkey_x_norm, ioi_log,\nn_in_chord_norm",
     "duration_log, key_x_norm,\nioi_log, onset_vel_norm,\nn_in_chord_norm", "消融判定噪訊等級，\n順序交給資料決定"],
    ["harmful（最後補上驗證）", "chord_nr_norm, is_chord", "pitch_norm, chord_nr_norm,\nis_chord",
     "兩手一致、拿掉反而更好"],
]
add_table(s, MARGIN_L, Emu(2450000), Emu(11000232), Emu(2600000), headers, rows,
          col_widths=[Emu(2300232), Emu(3000000), Emu(3000000), Emu(2700000)],
          header_size=10.5, body_size=11, first_col_bold=True)
add_text(s, MARGIN_L, Emu(5350000), Emu(11000232), Emu(1100000),
         "流程：從core出發，每步把ambiguous組剩下的候選全部個別試訓練，挑驗證集raw GM最高的"
         "正式加入，直到用完；再補上harmful特徵把曲線補到全10維。這跟「相信單種子LOO排序」"
         "比，真正讓資料決定組合順序，也量到LOO量不到的特徵交互作用。",
         font=F_BODY, size=12.5, color=MUTED, line_spacing=1.3)

# --- Slide 4: 任務A - 除錯插曲 --------------------------------------------
s = blank_slide(prs)
header_block(s, 3, "任務A \u00b7 除錯插曲 \u00b7 DEBUG NOTE", "小特徵子集撞上的 cuDNN 遮罩 bug")
add_bullets(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(3100000), [
    "搜尋跑到LH的core步驟（只剩is_black+interval兩維）時，cuDNN LSTM丟出"
    "InvalidArgumentError：「RNN mask that does not correspond to right-padded sequences」。",
    "原因：build_full_sequence_bilstm用Masking(mask_value=0.0)，靠「整個時間步全部是0」"
    "判斷是不是padding；但特徵子集只剩2~3維時，一個真實音符完全可能剛好所有保留特徵值都是0"
    "（例如白鍵is_black=0、同音高重複interval=0同時發生），被誤判成padding，產生非連續"
    "右padding的mask，cuDNN直接拒絕執行。10維全特徵因duration_log幾乎不可能是0而躲開這個問題。",
    "修法：select_features()額外固定附加一欄全1的「存在旗標」，保證真實時間步至少一欄非0，"
    "純粹修正遮罩判斷、不帶特徵資訊。RH的18步曲線（core必含duration_log）不受影響，腳本"
    "補了續跑邏輯只重跑LH，沒有浪費運算。",
], size=13.5, gap=Pt(12))
add_card(s, MARGIN_L, Emu(5350000), Emu(11000232), Emu(900000))
add_text(s, MARGIN_L + Emu(228600), Emu(5460000), Emu(10500000), Emu(700000),
         "通用意義：未來測\u22643~4維的小特徵子集都可能撞到同樣的遮罩碰撞，遇到同類崩潰可以"
         "直接聯想到這裡。",
         font=F_BODY, size=12.5, bold=True, color=GOLD, line_spacing=1.3)

# --- Slide 5: 任務A - GM 對特徵數曲線 --------------------------------------
s = blank_slide(prs)
header_block(s, 4, "任務A \u00b7 RESULT", "GM 對特徵數的曲線：兩手最高點都落在4維")
headers = ["RH（core=is_black+interval+duration_log）", "累積維度", "驗證集 raw GM"]
rows = [
    ["core", "3", "68.75%"],
    ["+ n_in_chord_norm（最高點）", "4", "69.41%"],
    ["+ onset_vel_norm / key_x_norm / pitch_norm / ioi_log", "8", "69.16%"],
    ["+ chord_nr_norm / is_chord（= 全10維基準）", "10", "68.97%"],
]
row_colors = [None, GOOD, None, None]
add_table(s, MARGIN_L, Emu(1900000), Emu(11000232), Emu(1900000), headers, rows,
          col_widths=[Emu(6600232), Emu(2000000), Emu(2400000)],
          header_size=10, body_size=11.5, first_col_bold=False, row_colors=row_colors)
headers2 = ["LH（core=is_black+interval）", "累積維度", "驗證集 raw GM"]
rows2 = [
    ["core", "2", "69.58%"],
    ["+ ioi_log", "3", "71.22%"],
    ["+ n_in_chord_norm（最高點，比全10維高近5pt）", "4", "72.70%"],
    ["+ chord_nr_norm / is_chord / pitch_norm（= 全10維基準）", "10", "67.99%"],
]
row_colors2 = [None, None, GOOD, WARN]
add_table(s, MARGIN_L, Emu(4050000), Emu(11000232), Emu(1900000), headers2, rows2,
          col_widths=[Emu(6600232), Emu(2000000), Emu(2400000)],
          header_size=10, body_size=11.5, first_col_bold=False, row_colors=row_colors2)
add_text(s, MARGIN_L, Emu(6150000), Emu(10800000), Emu(400000),
         "關鍵發現：n_in_chord_norm 在 LOO 消融裡被判定噪訊等級，但跟 core 組合時是最大贏家"
         "\u2014\u2014這是貪婪組合搜尋才量得到的交互作用。",
         font=F_BODY, size=12, color=GOLD, italic=True)

# --- Slide 6: 任務A - 多種子驗證與解讀 --------------------------------------
s = blank_slide(prs)
header_block(s, 5, "任務A \u00b7 多種子驗證 \u00b7 VALIDATION", "沒有穩健打破68.0%，但更穩定")
headers = ["版本", "seed 42", "seed 43", "seed 44", "平均 \u00b1 標準差"]
rows = [
    ["全10維基準（本次重訓）", "68.00%", "66.84%", "65.59%", "66.81% \u00b1 0.98pt"],
    ["4維候選子集", "67.44%", "67.02%", "67.18%", "67.21% \u00b1 0.17pt"],
]
row_colors = [WARN, GOOD]
add_table(s, MARGIN_L, Emu(1900000), Emu(11000232), Emu(1500000), headers, rows,
          col_widths=[Emu(3800232), Emu(1800000), Emu(1800000), Emu(1800000), Emu(1800000)],
          header_size=10.5, body_size=12, first_col_bold=False, row_colors=row_colors)
add_bullets(s, MARGIN_L, Emu(3700000), Emu(11000232), Emu(1700000), [
    "68.0%這個歷史記錄，正好落在10維基準3個種子的噪訊區間上緣（65.59%~68.00%，標準差近1pt）"
    "\u2014\u2014不是一個穩定能重現的數字。",
    "4維子集平均（67.21%）沒有穩健超過68.0%，但比「同一次執行、公平對照」的10維基準"
    "平均（66.81%）高+0.40pt，且標準差降到1/6（0.98pt\u21920.17pt）。",
], size=13, gap=Pt(10))
add_card(s, MARGIN_L, Emu(5500000), Emu(11000232), Emu(900000))
add_text(s, MARGIN_L + Emu(228600), Emu(5610000), Emu(10500000), Emu(700000),
         "結論：沒找到能穩健、大幅打破68.0%的組合；但系統化搜尋揭露了LOO消融量不到的特徵"
         "交互作用，若重視可重現性，4維版本是更穩健的選擇。",
         font=F_BODY, size=12.5, bold=True, color=DARK, line_spacing=1.3)

# --- Slide 7: 任務B - 背景與方法 -------------------------------------------
s = blank_slide(prs)
header_block(s, 6, "任務B \u00b7 BACKGROUND", "把PdF_WT驗證過的擴增設定遷移到主力模型")
headers = ["實驗", "模型 / 輸入表示法", "「無篩選」擴增效果"]
rows = [
    ["09-27報告實驗二", "pitch_difference.py（PdF_WT token + 學習式轉移層）", "dir-CRF +1.00pt / +IFR HARD +0.89pt"],
    ["09-23報告任務三(a)", "10維工程特徵主力模型（有篩選版本）", "\u22120.82pt（負面）"],
    ["這次（任務B）", "10維工程特徵主力模型（無篩選版本，首次測）", "\u2192 見下頁"],
]
row_colors = [GOOD, WARN, GOLD]
add_table(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(2000000), headers, rows,
          col_widths=[Emu(2600232), Emu(5400000), Emu(3000000)],
          header_size=10, body_size=11.5, first_col_bold=False, row_colors=row_colors)
add_text(s, MARGIN_L, Emu(4250000), Emu(10800000), Emu(1600000),
         "方法：augment_data_markov.build_augmentation_pieces(hand_side, train_pieces, "
         "min_freq=0.0)（關閉論文「頻率>5%」篩選）產生50段合成曲目，"
         "to_engineered_feature_pieces()轉成10維工程特徵，只加進訓練集"
         "（134首真實+50首合成=184首），val/test維持只用真實PIG資料。基準與擴增版本"
         "都各跑3個種子，解碼統一用IFR hybrid（跟bilstm_ifr_hybrid.py同一套方法）。",
         font=F_BODY, size=13, color=MUTED, line_spacing=1.35)

# --- Slide 8: 任務B - 結果 ------------------------------------------------
s = blank_slide(prs)
header_block(s, 7, "任務B \u00b7 RESULT", "兩手合併+0.27pt，左右手方向相反")
headers = ["手", "無擴增基準", "+無篩選擴增", "\u0394 平均"]
rows = [
    ["RH", "65.44% \u00b1 0.30pt", "64.73% \u00b1 0.40pt", "\u22120.72pt（負面）"],
    ["LH", "70.05% \u00b1 0.73pt", "71.46% \u00b1 1.00pt", "+1.40pt（正面）"],
]
row_colors = [WARN, GOOD]
add_table(s, MARGIN_L, Emu(1950000), Emu(10000000), Emu(1500000), headers, rows,
          col_widths=[Emu(1600000), Emu(3000000), Emu(3000000), Emu(2400000)],
          header_size=10.5, body_size=13, first_col_bold=True, row_colors=row_colors)
headers2 = ["兩手合併", "seed 42", "seed 43", "seed 44", "平均 \u00b1 標準差"]
rows2 = [
    ["無擴增基準", "67.90%", "67.41%", "67.43%", "67.58% \u00b1 0.23pt"],
    ["+無篩選擴增", "67.48%", "67.90%", "68.15%", "67.85% \u00b1 0.28pt"],
]
add_table(s, MARGIN_L, Emu(3800000), Emu(11000232), Emu(1500000), headers2, rows2,
          col_widths=[Emu(2400232), Emu(1700000), Emu(1700000), Emu(1700000), Emu(2000000)],
          header_size=10, body_size=12, first_col_bold=True)
add_text(s, MARGIN_L, Emu(5600000), Emu(10800000), Emu(700000),
         "最佳單種子（seed44）兩手合併68.15%，些微超過歷史68.0%記錄，但這個比較基準本身"
         "就有\u00b11pt量級的種子噪訊，不宜過度解讀單次數字。",
         font=F_BODY, size=12.5, color=MUTED, italic=True, line_spacing=1.3)

# --- Slide 9: 任務B - 跨架構重現的解讀 --------------------------------------
s = blank_slide(prs)
header_block(s, 8, "任務B \u00b7 分析 \u00b7 ANALYSIS", "同一個不對稱模式，兩種架構都重現")
add_quote_card(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(1500000),
    "09-27報告在PdF_WT上：LH增益+2.91~3.23pt（Bach/Chopin）、RH小幅下降。"
    "這次在10維工程特徵上：LH平均+1.40pt、RH平均\u22120.72pt\u2014\u2014方向完全一致。",
    "\u2014 跨兩種完全不同的輸入表示法（pitch-difference token 與 10維工程特徵）重現")
add_bullets(s, MARGIN_L, Emu(3750000), Emu(11000232), Emu(1900000), [
    "解讀：擴增資料帶來的額外指法轉移統計，對左手（訓練資料量較少、更依賴外部先驗補強）"
    "邊際價值本來就比右手高\u2014\u2014不是PdF_WT學習式轉移層特有的效果，而是這個資料集左右手"
    "資料量不對稱造成的。",
    "10維特徵+IFR解碼時的transition_prior（從訓練曲目統計、餵進Viterbi）扮演了跟PdF_WT"
    "學習式轉移層類似的角色，一樣吃得到擴增資料的更豐富轉移分布。",
], size=13, gap=Pt(10))
add_card(s, MARGIN_L, Emu(5800000), Emu(11000232), Emu(650000))
add_text(s, MARGIN_L + Emu(228600), Emu(5880000), Emu(10500000), Emu(500000),
         "這個方向性在混合設定（下一頁）裡會再被利用：讓LH吃到擴增增益、RH避開損失。",
         font=F_BODY, size=12.5, bold=True, color=GOOD)

# --- Slide 10: 任務B 追加驗證 - 混合擴增設定 ------------------------------
s = blank_slide(prs)
header_block(s, 9, "任務B 追加驗證 \u00b7 MIXED SETTING", "三種設定一起比：混合最好")
add_text(s, MARGIN_L, Emu(1850000), Emu(11000232), Emu(500000),
         "RH、LH本來就是獨立訓練的模型，不需要重新訓練\u2014\u2014直接把已有的「RH無擴增」3種子跟"
         "「LH有擴增」3種子按seed配對、重新加權平均，就能還原「混合設定」的正式數字：",
         font=F_BODY, size=13, color=DARK, line_spacing=1.3)
headers = ["設定", "seed 42", "seed 43", "seed 44", "平均 \u00b1 標準差"]
rows = [
    ["兩手都無擴增（基準）", "67.90%", "67.41%", "67.43%", "67.58% \u00b1 0.23pt"],
    ["兩手都有擴增", "67.48%", "67.90%", "68.15%", "67.85% \u00b1 0.28pt"],
    ["混合（RH無擴增 + LH有擴增）", "67.46%", "68.40%", "68.83%", "68.23% \u00b1 0.57pt"],
]
row_colors = [FAINT, FAINT, GOOD]
add_table(s, MARGIN_L, Emu(2450000), Emu(11000232), Emu(2000000), headers, rows,
          col_widths=[Emu(4200232), Emu(1700000), Emu(1700000), Emu(1700000), Emu(1700000)],
          header_size=10, body_size=12.5, first_col_bold=False, row_colors=row_colors)
add_card(s, MARGIN_L, Emu(4850000), Emu(11000232), Emu(1400000))
add_text(s, MARGIN_L + Emu(228600), Emu(5000000), Emu(10500000), Emu(1150000),
         "混合設定三種子平均（68.23%）是三種設定裡最高的\u2014\u2014比兩手都無擴增高+0.65pt、"
         "比兩手都有擴增高+0.38pt，驗證了任務B的推測：擴增對LH淨正面、對RH淨負面，"
         "混合設定能同時吃到LH的增益又避開RH的損失。\n"
         "結論：若要正式導入主力pipeline，混合設定（RH用原始模型、LH用擴增模型）是"
         "目前驗證過最好的選擇。",
         font=F_BODY, size=13, bold=True, color=GOOD, line_spacing=1.35)

# --- Slide 11: 任務C - 背景與方法 -------------------------------------------
s = blank_slide(prs)
header_block(s, 10, "任務C \u00b7 BACKGROUND", "過擬合假說的對照實驗：正則化，不做特徵選擇")
add_text(s, MARGIN_L, Emu(1850000), Emu(11000232), Emu(900000),
         "任務A發現10維特徵的驗證曲線在4維後普遍走低，推測可能是「10維對這個只有134首"
         "訓練曲目的架構偏大、有輕微過擬合」。如果真的是容量問題，與其做特徵選擇，直接"
         "幫模型加強正則化、但保留全部10維特徵，應該也能達到類似甚至更好的效果\u2014\u2014這是"
         "這次要驗證的假說。",
         font=F_BODY, size=13, color=DARK, line_spacing=1.35)
headers = ["變體", "LSTM單元", "Dense單元", "Dropout", "L2"]
rows = [
    ["baseline（對照組）", "128+64", "128", "0.4/0.4/0.3", "無"],
    ["higher_dropout", "128+64", "128", "0.5/0.5/0.4", "無"],
    ["l2", "128+64", "128", "0.4/0.4/0.3", "kernel+recurrent 1e-4"],
    ["smaller_lstm", "64+32", "64", "0.4/0.4/0.3", "無"],
]
add_table(s, MARGIN_L, Emu(3000000), Emu(11000232), Emu(2100000), headers, rows,
          col_widths=[Emu(3000232), Emu(2000000), Emu(2000000), Emu(2000000), Emu(2000000)],
          header_size=10, body_size=11.5, first_col_bold=True)
add_text(s, MARGIN_L, Emu(5300000), Emu(10800000), Emu(900000),
         "全部4變體都保留完整10維特徵。流程：先用單種子（42）跑探索性比較（驗證集raw GM），"
         "挑出表現最好的「非baseline」變體，再補跑3個種子+IFR hybrid解碼正式比較。",
         font=F_BODY, size=12.5, color=MUTED, line_spacing=1.3)

# --- Slide 12: 任務C - 結果 ------------------------------------------------
s = blank_slide(prs)
header_block(s, 11, "任務C \u00b7 RESULT", "三種正則化全部沒贏，假說不成立")
headers = ["手", "baseline", "higher_dropout", "l2", "smaller_lstm"]
rows = [
    ["RH（探索，單種子raw GM）", "68.43%", "67.22%", "67.77%", "67.42%"],
    ["LH（探索，單種子raw GM）", "70.27%", "69.10%", "68.36%", "69.15%"],
]
add_table(s, MARGIN_L, Emu(1900000), Emu(11000232), Emu(1500000), headers, rows,
          col_widths=[Emu(3600232), Emu(1850000), Emu(1850000), Emu(1850000), Emu(1850000)],
          header_size=10, body_size=11.5, first_col_bold=False)
headers2 = ["方法（3種子平均\u00b1標準差，IFR-hybrid GM）", "兩手合併"]
rows2 = [
    ["10維 baseline（任務C重訓）", "67.00% \u00b1 0.37pt"],
    ["10維 + smaller_lstm 正則化", "66.42% \u00b1 0.85pt"],
    ["4維特徵子集（任務A，對照參考）", "67.21% \u00b1 0.17pt"],
]
row_colors = [None, WARN, GOOD]
add_table(s, MARGIN_L, Emu(3650000), Emu(9000000), Emu(1700000), headers2, rows2,
          col_widths=[Emu(6500232), Emu(2500000)],
          header_size=10.5, body_size=12.5, first_col_bold=False, row_colors=row_colors)
add_card(s, MARGIN_L, Emu(5550000), Emu(11000232), Emu(950000))
add_text(s, MARGIN_L + Emu(228600), Emu(5660000), Emu(10500000), Emu(750000),
         "結論：正則化沒有支持過擬合假說\u2014\u2014三種手段全部比不加正則化的baseline差，"
         "也沒追上4維特徵子集。較可能的解釋：曲線走低是幾個特徵本身對這個架構是雜訊/"
         "有害，不是單純容量太大；特徵選擇才是目前驗證過真的有效的處方。",
         font=F_BODY, size=12.5, bold=True, color=WARN, line_spacing=1.3)

# --- Slide 13: 總結 --------------------------------------------------------
s = blank_slide(prs)
header_block(s, 12, "結論 \u00b7 CONCLUSION", "三個任務的答案，跟建議後續")
headers = ["任務", "結果", "一句話結論"]
rows = [
    ["A. 系統化特徵組合搜尋", "\u26a0\ufe0f 部分正面",
     "沒打破68.0%（本身在種子噪訊上緣），但4維子集更穩定（標準差降到1/6），"
     "且發現n_in_chord_norm的交互價值"],
    ["B. 資料擴增遷移 + 混合設定", "\u2705 正面",
     "兩手合併+0.27pt，左右手不對稱跨架構重現；混合設定（RH無擴增+LH擴增）"
     "68.23%是三種設定裡最好，建議採用"],
    ["C. 模型正則化（對照過擬合假說）", "\u274c 負面",
     "三種正則化全部更差，沒追上4維子集；過擬合假說不成立，特徵選擇才是有效處方"],
]
row_colors = [GOLD, GOOD, WARN]
add_table(s, MARGIN_L, Emu(1900000), Emu(11000232), Emu(2500000), headers, rows,
          col_widths=[Emu(2900232), Emu(1700000), Emu(6400000)],
          header_size=10.5, body_size=11, first_col_bold=False, row_colors=row_colors)
add_card(s, MARGIN_L, Emu(4700000), Emu(11000232), Emu(1700000))
add_bullets(s, MARGIN_L + Emu(228600), Emu(4880000), Emu(10500000), Emu(1400000), [
    "正式管線建議：RH用原始10維無擴增模型、LH用10維+無篩選擴增模型（混合設定），"
    "解碼維持IFR hybrid\u2014\u2014這是目前驗證過最好的組合。",
    "任務A的4維子集若重視可重現性也值得考慮，但跟混合設定是兩個獨立的改動"
    "（特徵數 vs 擴增資料），合併使用的效果還沒測過，可作為下一步。",
], size=12.5, gap=Pt(6), color=DARK, bullet_color=GOLD)


for s in prs.slides:
    add_footer(s, "特徵組合系統化搜尋 + 資料擴增遷移 v2 \u00b7 2026-10-01")

out_path = r"C:\pianoplayer\Feature_Search_and_Augmentation_v2_2026-10-01.pptx"
prs.save(out_path)
print("Saved:", out_path)

"""產生 2026-09-27 特徵刪減 + 資料擴增疊加 follow-up 報告的簡報（.pptx）。

視覺風格延續 `build_advisor_tasks_ppt.py` / `build_followup_ppt.py`（米白底、
Georgia大標、Consolas小標籤、鋼琴鍵裝飾條），色票/字體/輔助函式直接沿用同一套
token，讓這份簡報跟之前交出去的放在一起不會突兀。

內容取材自
`AI_fingering/docs/feature_selection_and_augmentation_followup_2026-09-27.md`，
所有數字都對應該報告與對應的 outputs_*/*.csv、log 檔結果。

用法：python build_feature_selection_and_augmentation_ppt.py
輸出：C:\\pianoplayer\\Feature_Selection_and_Augmentation_Followup_2026-09-27.pptx
"""

from __future__ import annotations

from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

# ---------------------------------------------------------------------------
# 色票 / 字體（跟 build_advisor_tasks_ppt.py 同一套 token）
# ---------------------------------------------------------------------------
BG = RGBColor(0xEF, 0xEC, 0xE3)
CARD = RGBColor(0xF8, 0xF6, 0xEE)
DARK = RGBColor(0x1E, 0x1A, 0x16)
GOLD = RGBColor(0x8A, 0x65, 0x26)
MUTED = RGBColor(0x5B, 0x56, 0x4C)
FAINT = RGBColor(0x94, 0x8C, 0x7A)
WHITE_KEY = RGBColor(0xF8, 0xF6, 0xEE)
BLACK_KEY = RGBColor(0x1E, 0x1A, 0x16)
GOOD = RGBColor(0x3F, 0x6B, 0x4A)   # 穩健/正向結論用（綠）
WARN = RGBColor(0xA8, 0x4A, 0x3B)   # 不一致/負向結論用（磚紅）

F_EYEBROW = "Consolas"
F_TITLE = "Georgia"
F_BODY = "Calibri"

SLIDE_W = Emu(12191695)
SLIDE_H = Emu(6858000)
MARGIN_L = Emu(594360)
NO_GRID_TABLE_STYLE = "{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"

TOTAL_SLIDES = 10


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
         "Follow-up 實驗報告 \u00b7 FEATURE + AUGMENTATION", font=F_EYEBROW, size=13,
         bold=True, color=GOLD)
add_text(s, MARGIN_L, Emu(1965960), Emu(10789920), Emu(1828800),
         "一個負面結果，一個正面結果", font=F_TITLE, size=44, bold=True, color=DARK)
add_text(s, MARGIN_L, Emu(3429000), Emu(9700000), Emu(914400),
         "把任務一消融實驗建議拿掉的特徵真的拿掉重訓；把任務三兩個已知正向的資料擴增"
         "因子疊加測試——用 RTX 4090 GPU 重新跑過。",
         font=F_BODY, size=17, color=MUTED, line_spacing=1.25)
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
         "feature_selected_ifr.py \u00b7 pitch_difference.py (aug_markov_nofilter) \u2014 2026-09-27",
         font=F_EYEBROW, size=11.5, color=FAINT)

# --- Slide 2: 摘要 --------------------------------------------------------
s = blank_slide(prs)
header_block(s, 1, "摘要 \u00b7 SUMMARY", "兩個 follow-up 實驗，兩個相反的結果")
card_w, card_h, gap = Emu(5420000), Emu(2600000), Emu(160000)
cx = MARGIN_L
cy = Emu(2050000)
stats = [
    ("\u22121.54pt / \u22120.39pt", "實驗1：特徵刪減（負面）",
     "拿掉 is_chord/chord_nr_norm（兩手）+ pitch_norm（僅LH）重訓後，raw／IFR-hybrid GM"
     "都略降，跟消融實驗預期方向相反；只驗證過1個種子。"),
    ("+1.00pt / +0.89pt", "實驗2：資料擴增疊加（正面）",
     "把「無5%篩選」+「PdF_WT學習式轉移層」疊加，dir-CRF／+IFR HARD GM都明顯提升，"
     "遠大於任一單獨因子（皆在±0.3pt內）。"),
]
big_colors = [WARN, GOOD]
for i, (big, label, sub) in enumerate(stats):
    add_stat_card(s, cx + i * (card_w + gap), cy, card_w, card_h, big, label, sub,
                  big_color=big_colors[i])
add_text(s, MARGIN_L, Emu(5050000), Emu(10800000), Emu(1400000),
         "兩個實驗都在 RTX 4090（透過 WSL2）上重新訓練 baseline 做公平對照，不直接引用"
         "舊文件數字——GPU 的 cuDNN 算子是非決定性的，跟過去 CPU 訓練的數字不會逐位重現。",
         font=F_BODY, size=13, color=MUTED, line_spacing=1.3)

# --- Slide 3: 方法學備註 ---------------------------------------------------
s = blank_slide(prs)
header_block(s, 2, "方法學備註 \u00b7 METHODOLOGY", "這次改用 4090 GPU，過程中的兩個插曲")
add_bullets(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(3200000), [
    "原生 Windows 的 tensorflow>=2.11 不支援 GPU，改用 WSL2（Ubuntu-24.04）另建 venv 裝"
    "tensorflow[and-cuda]，手動把 nvidia-*-cu12 套件的 lib/ 目錄加進 LD_LIBRARY_PATH 才讓"
    "4090 被 TF 偵測到。",
    "GPU 上 cuDNN 卷積/LSTM 算子預設非決定性，同種子不保證逐位重現——因此每個實驗都在"
    "同一次執行裡重新訓練 baseline，不直接引用舊文件數字。",
    "資料擴增疊加實驗（PdF_WT + aug_markov_nofilter）在 WSL/GPU 上訓練到第 3 輪左右，"
    "兩次都因系統記憶體不足被中斷（只跑 PdF_WT、不加擴增資料則不會發生）——懷疑跟這支"
    "腳本的自訂 CRF 訓練迴圈有關，改回原生 Windows CPU 環境跑完（較慢但穩定）。",
    "特徵刪減實驗跟 PdF_WT 無擴增 baseline 都在 GPU 上順利完成，沒有遇到這個問題。",
], size=14, gap=Pt(14))

# --- Slide 4: 實驗一 - 背景 ------------------------------------------------
s = blank_slide(prs)
header_block(s, 3, "實驗一 \u00b7 EXPERIMENT 1", "把消融實驗建議拿掉的特徵，真的拿掉重訓")
headers = ["特徵", "消融結論（09-23報告任務一）", "這次的處理"]
rows = [
    ["is_chord", "兩手方向一致：拿掉後 GM 反而上升", "兩手都拿掉"],
    ["chord_nr_norm", "兩手方向一致：拿掉後 GM 反而上升", "兩手都拿掉"],
    ["pitch_norm", "僅左手經3種子驗證後穩健有害；右手是噪訊", "只在左手拿掉，右手保留"],
]
add_table(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(1650000), headers, rows,
          col_widths=[Emu(2400232), Emu(5600000), Emu(3000000)],
          header_size=10.5, body_size=12, first_col_bold=True)
add_text(s, MARGIN_L, Emu(3900000), Emu(10800000), Emu(2200000),
         "結果：RH 從 10 維降到 8 維（拿掉 is_chord、chord_nr_norm）；\n"
         "LH 從 10 維降到 7 維（再多拿掉 pitch_norm）。\n\n"
         "方法：新寫 feature_selected_ifr.py，跟 bilstm_new.py 完全一致的 train/val/test 切分"
         "與模型骨幹，解碼統一用論文 IFR hybrid 規則（跟 bilstm_ifr_hybrid.py 08-12 報告"
         "記錄 68.0% 的那種解碼一致）。baseline（10維全特徵）在同一次執行裡重新訓練，"
         "確保公平對照。",
         font=F_BODY, size=14, color=DARK, line_spacing=1.35)

# --- Slide 5: 實驗一 - 結果 ------------------------------------------------
s = blank_slide(prs)
header_block(s, 4, "實驗一 \u00b7 RESULT", "raw／IFR-hybrid GM 都略降")
headers = ["版本", "raw GM", "IFR-hybrid GM"]
rows = [
    ["baseline（10維全特徵，本次重跑）", "65.9995%", "66.9173%"],
    ["精簡特徵（RH 8維／LH 7維）", "64.4560%", "66.5294%"],
    ["差值", "\u22121.54pt", "\u22120.39pt"],
]
row_colors = [None, None, WARN]
add_table(s, MARGIN_L, Emu(1900000), Emu(9500000), Emu(1500000), headers, rows,
          col_widths=[Emu(5200000), Emu(2150000), Emu(2150000)],
          header_size=11, body_size=13, row_colors=row_colors)
headers2 = ["手／作曲家", "baseline raw\u2192精簡 raw", "baseline IFR\u2192精簡 IFR"]
rows2 = [
    ["RH \u00b7 Bach", "61.45%\u219260.50%（\u22120.95pt）", "63.87%\u219261.58%（\u22122.29pt）"],
    ["RH \u00b7 Mozart", "57.33%\u219255.79%（\u22121.54pt）", "57.49%\u219257.07%（\u22120.42pt）"],
    ["RH \u00b7 Chopin", "71.34%\u219270.09%（\u22121.25pt）", "71.31%\u219271.91%（+0.60pt）"],
    ["LH \u00b7 Bach", "57.07%\u219256.37%（\u22120.70pt）", "61.68%\u219260.51%（\u22121.17pt）"],
    ["LH \u00b7 Mozart", "68.59%\u219265.74%（\u22122.85pt）", "66.76%\u219267.27%（+0.51pt）"],
    ["LH \u00b7 Chopin", "74.94%\u219273.03%（\u22121.91pt）", "75.93%\u219276.03%（+0.10pt）"],
]
add_table(s, MARGIN_L, Emu(3650000), Emu(11000232), Emu(2650000), headers2, rows2,
          col_widths=[Emu(2200232), Emu(4400000), Emu(4400000)],
          header_size=10, body_size=10.5, first_col_bold=True)

# --- Slide 6: 實驗一 - 解讀 ------------------------------------------------
s = blank_slide(prs)
header_block(s, 5, "實驗一 \u00b7 分析 \u00b7 ANALYSIS", "誠實的負面結果，為什麼？")
add_bullets(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(3300000), [
    "單特徵消融的訊號不保證線性疊加：原始消融是「固定其餘9個不動，每次只拿掉1個」，"
    "這次同時拿掉2~3個。特徵之間可能有交互作用（例如 is_chord 跟 n_in_chord_norm／"
    "key_x_norm 資訊重疊），單獨拿掉時模型還能靠其他特徵補償，一次拿多個可能讓所有"
    "重疊訊號的來源一起消失。",
    "這次只跑了1個種子：消融報告本身強調過很多delta是噪訊等級（標準差常常比平均值"
    "還大），這次「多特徵一起拿掉」沒有多種子重複，−1.54pt／−0.39pt有一部分可能就是"
    "訓練隨機性造成的正常波動。",
    "IFR hybrid 解碼會用訓練資料建 transition prior，拿掉這幾個特徵間接改變了模型"
    "輸出機率分布的形狀，跟先驗的交互方式也可能因此改變。",
], size=13.5, gap=Pt(12))
add_card(s, MARGIN_L, Emu(5350000), Emu(11000232), Emu(1050000))
add_text(s, MARGIN_L + Emu(228600), Emu(5480000), Emu(10500000), Emu(800000),
         "結論：不建議把精簡特徵版本換上主力管線——維持10維全特徵仍是目前最穩健的選擇。"
         "若要真正驗證，需要對這個「多特徵同時拿掉」的設定補跑多種子排除隨機性。",
         font=F_BODY, size=13, bold=True, color=WARN, line_spacing=1.3)

# --- Slide 7: 實驗二 - 背景 ------------------------------------------------
s = blank_slide(prs)
header_block(s, 6, "實驗二 \u00b7 EXPERIMENT 2", "資料擴增：疊加兩個已知正向因子")
headers = ["因子", "單獨效果（09-23報告）"]
rows = [
    ["(b) 拿掉論文附錄「頻率>5%」篩選（保留更完整轉移分布）", "adaptive GM: \u22120.53pt\u2192\u22120.30pt"],
    ["(c) 在 PdF_WT（含學習式方向轉移層，最貼近論文情境）上測試", "+IFR HARD: +0.30pt"],
]
add_table(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(1650000), headers, rows,
          col_widths=[Emu(7800232), Emu(3200000)], header_size=10.5, body_size=12.5,
          first_col_bold=False)
add_quote_card(s, MARGIN_L, Emu(3900000), Emu(11000232), Emu(1500000),
    "資料擴增在 PdF_WT 上出現正效果，若想追更高分，可以嘗試把 (b)（無篩選）跟 (c)"
    "（PdF_WT）疊加測試，看兩個正向因子加在一起效果會不會更明顯。",
    "\u2014 advisor_tasks_report_2026-09-23.md，後續可能的方向 \u00b7 第2點")
add_text(s, MARGIN_L, Emu(5650000), Emu(10800000), Emu(700000),
         "方法：python pitch_difference.py PdF_WT aug_markov_nofilter（程式碼09-23已寫好，"
         "這次沒有修改），同一個 VAL_SEED=42、同一套切分，擴增資料只加進訓練集。",
         font=F_BODY, size=12.5, color=MUTED, line_spacing=1.3)

# --- Slide 8: 實驗二 - 結果 ------------------------------------------------
s = blank_slide(prs)
header_block(s, 7, "實驗二 \u00b7 RESULT", "疊加效果遠大於任一單獨因子")
headers = ["設定", "dir-CRF（raw）", "+IFR HARD（adaptive）"]
rows = [
    ["單獨 (c) PdF_WT + 有篩選擴增（09-23報告）", "\u22120.03pt", "+0.30pt"],
    ["單獨 (b) 無篩選擴增（陽春PdF，09-23報告）", "+0.03pt", "\u22120.30pt"],
    ["這次 (b)+(c) 疊加", "+1.00pt", "+0.89pt"],
]
row_colors = [FAINT, FAINT, GOOD]
add_table(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(1900000), headers, rows,
          col_widths=[Emu(5400232), Emu(2800000), Emu(2800000)],
          header_size=10.5, body_size=12, first_col_bold=False, row_colors=row_colors)
headers2 = ["設定", "dir-CRF（raw）", "+IFR HARD（adaptive）"]
rows2 = [
    ["PdF_WT，無擴增（本次重跑baseline）", "65.89%", "66.10%"],
    ["PdF_WT，+論文式擴增（無篩選，疊加b+c）", "66.89%", "66.99%"],
]
add_table(s, MARGIN_L, Emu(4150000), Emu(11000232), Emu(1300000), headers2, rows2,
          col_widths=[Emu(5400232), Emu(2800000), Emu(2800000)],
          header_size=10.5, body_size=12.5, first_col_bold=False)
add_text(s, MARGIN_L, Emu(5700000), Emu(10800000), Emu(700000),
         "疊加後的效果（+0.89~1.00pt）明顯大於任一單獨因子（都在±0.3pt內），且遠大於"
         "簡單相加（0.30+0.03\u22480.33pt）——兩者之間有正向交互作用，不只是獨立疊加。",
         font=F_BODY, size=13, color=GOOD, italic=True, line_spacing=1.3)

# --- Slide 9: 實驗二 - 分手明細與解讀 ---------------------------------------
s = blank_slide(prs)
header_block(s, 8, "實驗二 \u00b7 分析 \u00b7 ANALYSIS", "增益主要來自左手")
headers = ["手 \u00b7 作曲家", "baseline GM", "疊加後 GM", "\u0394"]
rows = [
    ["RH \u00b7 Bach", "60.38%", "60.00%", "\u22120.38pt"],
    ["RH \u00b7 Mozart", "53.93%", "53.66%", "\u22120.26pt"],
    ["RH \u00b7 Chopin", "70.50%", "70.98%", "+0.47pt"],
    ["LH \u00b7 Bach", "58.48%", "61.39%", "+2.91pt"],
    ["LH \u00b7 Mozart", "72.84%", "73.34%", "+0.49pt"],
    ["LH \u00b7 Chopin", "75.21%", "78.45%", "+3.23pt"],
]
row_colors = [WARN, WARN, GOOD, GOOD, GOOD, GOOD]
add_table(s, MARGIN_L, Emu(1950000), Emu(9200000), Emu(3000000), headers, rows,
          col_widths=[Emu(2800000), Emu(2100000), Emu(2100000), Emu(2200000)],
          header_size=10.5, body_size=12, first_col_bold=True, row_colors=row_colors)
add_bullets(s, MARGIN_L, Emu(5150000), Emu(11000232), Emu(1600000), [
    "增益集中在LH（Bach +2.91pt、Chopin +3.23pt），RH三個作曲家反而兩個小幅下降——"
    "跟09-23報告§1.3的獨立發現方向一致：指法轉移相關訊號對左手的邊際價值本來就比右手高。",
    "尚未驗證能否遷移到本專案真正的10維特徵主力模型（這裡用pitch-difference token輸入）。",
], size=12.5, gap=Pt(8))

# --- Slide 10: 總結 --------------------------------------------------------
s = blank_slide(prs)
header_block(s, 9, "結論 \u00b7 CONCLUSION", "兩個實驗的答案，跟建議後續")
headers = ["實驗", "結果", "一句話結論"]
rows = [
    ["1. 特徵刪減", "\u274c 負面", "raw \u22121.54pt、IFR-hybrid \u22120.39pt；維持10維全特徵仍最穩健，只驗證過1個種子"],
    ["2. 資料擴增疊加", "\u2705 正面", "dir-CRF +1.00pt、+IFR HARD +0.89pt；增益主要來自左手，尚未驗證能否遷移到主力模型"],
]
row_colors = [WARN, GOOD]
add_table(s, MARGIN_L, Emu(1900000), Emu(11000232), Emu(1750000), headers, rows,
          col_widths=[Emu(2200232), Emu(1300000), Emu(7500000)],
          header_size=10.5, body_size=11.5, first_col_bold=False, row_colors=row_colors)
add_card(s, MARGIN_L, Emu(3950000), Emu(11000232), Emu(2350000))
add_bullets(s, MARGIN_L + Emu(228600), Emu(4130000), Emu(10500000), Emu(2000000), [
    "特徵刪減實驗只做了1個種子，若要確定「拿掉這幾個特徵是否穩健變差」，需要跟"
    "§1.3同樣的做法補跑2~3個種子。",
    "資料擴增疊加的正面效果只在pitch-difference token輸入（PdF_WT）上驗證過，下一步"
    "可以把同一組「無篩選擴增資料」轉成10維工程特徵，加進本專案真正的主力baseline，"
    "看增益能不能遷移過去。",
    "WSL/GPU訓練疊加擴增資料時出現的記憶體累積現象，值得另外用較小規模的重現實驗"
    "定位根因。",
], size=12.5, gap=Pt(6), color=DARK, bullet_color=GOLD)


for s in prs.slides:
    add_footer(s, "特徵刪減 + 資料擴增疊加 Follow-up \u00b7 2026-09-27")

out_path = r"C:\pianoplayer\Feature_Selection_and_Augmentation_Followup_2026-09-27.pptx"
prs.save(out_path)
print("Saved:", out_path)

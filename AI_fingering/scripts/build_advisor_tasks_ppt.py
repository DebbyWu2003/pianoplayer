"""產生 2026-09-23 指導教授任務報告的簡報（.pptx）。

視覺風格延續 `build_followup_ppt.py`（米白底、Georgia大標、Consolas小標籤、
鋼琴鍵裝飾條），色票/字體/輔助函式直接沿用同一套 token，讓這份簡報跟之前
交出去的兩份放在一起不會突兀。

內容取材自 `AI_fingering/docs/advisor_tasks_report_2026-09-23.md`，所有數字
都對應該報告與對應的 outputs_*/*.csv 結果、論文原文（arXiv:2108.09058，
用 pypdf 從PDF全文抓下核對過）。

用法：python build_advisor_tasks_ppt.py
輸出：C:\\pianoplayer\\Advisor_Tasks_Report_2026-09-23.pptx
"""

from __future__ import annotations

from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

# ---------------------------------------------------------------------------
# 色票 / 字體（跟 build_followup_ppt.py 同一套 token）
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

TOTAL_SLIDES = 11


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
         "指導教授任務報告 \u00b7 ADVISOR TASKS", font=F_EYEBROW, size=13, bold=True, color=GOLD)
add_text(s, MARGIN_L, Emu(1965960), Emu(10789920), Emu(1828800),
         "三個問題，三個答案", font=F_TITLE, size=44, bold=True, color=DARK)
add_text(s, MARGIN_L, Emu(3429000), Emu(9700000), Emu(914400),
         "BiLSTM baseline 的 10 個特徵哪些真正有效？論文為什麼用 35-fold 而非"
         "10-fold？論文的資料擴增方法效果能不能重現？",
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
         "feature_ablation.py \u00b7 augment_data_markov.py \u00b7 pitch_difference.py \u2014 2026-09-23",
         font=F_EYEBROW, size=11.5, color=FAINT)

# --- Slide 2: 摘要 --------------------------------------------------------
s = blank_slide(prs)
header_block(s, 1, "摘要 \u00b7 SUMMARY", "三個任務，三個各自獨立的答案")
card_w, card_h, gap = Emu(3550000), Emu(2350000), Emu(160000)
cx = MARGIN_L
cy = Emu(2000000)
stats = [
    ("is_black / interval", "任務1：最重要的特徵（多種子驗證）",
     "兩手一致最重要；duration_log僅右手有幫助、pitch_norm僅左手有害，其餘6組合確認為噪訊"),
    ("35 \u2260 慣例", "任務2：為什麼不是10-fold",
     "PIG：150首曲對應309份標註，35組是避免資料洩漏的設計結果，非機器學習常見預設值"),
    ("+0.24pt / \u22120.53pt", "任務3：資料擴增忠實重現",
     "raw小幅進步、adaptive反降；優於先前PianoPlayer標註版本（全部負值），但未完全重現論文+1.23pt"),
]
for i, (big, label, sub) in enumerate(stats):
    add_stat_card(s, cx + i * (card_w + gap), cy, card_w, card_h, big, label, sub)
add_text(s, MARGIN_L, Emu(4650000), Emu(10800000), Emu(1500000),
         "三個任務彼此獨立，但都遵守同一個原則：先查證論文原文（直接從arXiv PDF全文核對，"
         "不用轉述文獻回顧的二手資訊），再用忠實的方法重現/驗證，最後誠實標出哪些結論穩健、"
         "哪些還需要更多樣本才能下定論。",
         font=F_BODY, size=13, color=MUTED, line_spacing=1.3)

# --- Slide 3: 任務一 - 10個特徵 ------------------------------------------
s = blank_slide(prs)
header_block(s, 2, "任務一 \u00b7 TASK 1", "BiLSTM baseline 的 10 個特徵")
headers = ["#", "特徵", "公式", "意義"]
rows = [
    ["1", "pitch_norm", "(MIDI\u221260)/12", "絕對音高"],
    ["2", "interval", "\u0394MIDI/12", "跟前一音的半音差"],
    ["3", "ioi_log", "log(1+\u0394onset)", "跟前一音的時間間隔"],
    ["4", "is_black", "0/1", "是否黑鍵"],
    ["5", "duration_log", "log(1+時值)", "音符時值"],
    ["6", "key_x_norm", "鍵盤x座標(cm)/200", "鍵盤上的實際水平位置"],
    ["7", "is_chord", "0/1", "是否為和弦的一部分"],
    ["8", "chord_nr_norm", "和弦內排序/(音數\u22121)", "和弦裡第幾顆音（低到高）"],
    ["9", "n_in_chord_norm", "和弦音數/5", "這個和弦幾個音"],
    ["10", "onset_vel_norm", "力度/127", "彈奏力度"],
]
add_table(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(4150000), headers, rows,
          col_widths=[Emu(500232), Emu(2500000), Emu(3500000), Emu(4500000)],
          header_size=11, body_size=12)

# --- Slide 4: 任務一 - 消融結果（含多種子驗證後的最終結論） -----------------
s = blank_slide(prs)
header_block(s, 3, "任務一 · RESULT", "leave-one-feature-out：多種子驗證後的最終結論")
headers = ["特徵", "RH", "LH", "判讀（3種子平均±標準差）"]
rows = [
    ["is_black", "+2.65%", "+0.54%", "穩健：兩手都有幫助"],
    ["interval", "+1.02%", "+0.46%", "穩健：兩手都有幫助"],
    ["duration_log", "+0.53%±0.42%", "-0.43%±1.96%", "穩健：僅右手有幫助"],
    ["pitch_norm", "+0.01%±0.53%", "-1.61%±0.65%", "穩健：僅左手有害"],
    ["chord_nr_norm", "-0.19%", "-0.96%", "穩健：拿掉更好"],
    ["is_chord", "-0.37%", "-0.87%", "穩健：拿掉更好"],
    ["onset_vel_norm", "+0.25%±0.53%", "+0.33%±0.53%", "噪訊（3種子皆跨0）"],
    ["ioi_log", "+0.00%±0.11%", "+0.03%±0.79%", "噪訊（3種子皆跨0）"],
    ["key_x_norm", "-0.16%±0.33%", "-0.39%±2.18%", "噪訊（3種子皆跨0）"],
    ["n_in_chord_norm", "-0.25%", "+0.03%", "噪訊等級"],
]
row_colors = [GOOD, GOOD, GOOD, WARN, MUTED, MUTED, FAINT, FAINT, FAINT, MUTED]
add_table(s, MARGIN_L, Emu(1900000), Emu(11000232), Emu(3550000), headers, rows,
          col_widths=[Emu(2600232), Emu(2800000), Emu(2800000), Emu(2800000)],
          header_size=10.5, body_size=11, row_colors=row_colors)
add_text(s, MARGIN_L, Emu(5580000), Emu(10800000), Emu(800000),
         "原本5個「兩手方向不一致」的特徵，補跑2個種子（共3個）後真相大白："
         "duration_log右手真的有幫助、pitch_norm左手真的有害，其餘3個確定是噪訊。",
         font=F_BODY, size=12, color=GOOD, italic=True, line_spacing=1.25)

# --- Slide 5: 任務二 - 論文原文 -------------------------------------------
s = blank_slide(prs)
header_block(s, 4, "任務二 \u00b7 TASK 2", "為什麼是 35-fold，不是常見的 10-fold？")
add_quote_card(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(1950000),
    "The PIG dataset has 150 pieces scores and 309 music fingering data. "
    "Due to one piece of score may correspond to multiple fingering, the "
    "dataset is split into 35 non-overlapping subsets. And fingerings "
    "belonging to the same score are all in the same subset.",
    "\u2014 Guan & Zhao (2022), \u00a74.1，arXiv:2108.09058（PDF全文核對）")
add_text(s, MARGIN_L, Emu(4150000), Emu(10800000), Emu(2100000),
         "PIG資料集150首「曲子」，但同一首可能有不只一份人工標註（找了不同人/次標註），"
         "總共309份「指法標註」。為避免同一首曲子的不同標註同時落在訓練/測試集造成資料"
         "洩漏，論文規定「同曲的所有標註必須綁在同一組」，再切成35組不重疊子集。\n\n"
         "\u2192 35不是機器學習常見慣例（像10-fold那樣的圓整預設值），而是配合PIG資料集"
         "「一曲對應多份標註」這個結構、在「同曲同組」限制下設計出來的分組數字。",
         font=F_BODY, size=14, color=DARK, line_spacing=1.3)

# --- Slide 6: 任務二 - 協定本身的效果 --------------------------------------
s = blank_slide(prs)
header_block(s, 5, "任務二 \u00b7 RESULT", "35-fold 本身就是比較寬鬆的協定")
add_quote_card(s, MARGIN_L, Emu(1900000), Emu(11000232), Emu(1500000),
    "for the best-performing third-order hidden Markov model, Mgen has also "
    "increased by 3%, and Mhigh has increased by 1.6%. Using the same "
    "training set... the model results have also improved by 2.1% and 0.1%.",
    "\u2014 Guan & Zhao (2022), \u00a74.3.6：跟 Nakamura 固定切分的公平對照")
headers = ["協定", "本專案10維特徵baseline GM"]
rows = [
    ["固定切分（train 31-150／test 1-30）", "66.44%"],
    ["35-fold CV", "68.08%（+1.64pt）"],
]
add_table(s, MARGIN_L, Emu(3650000), Emu(8200000), Emu(1200000), headers, rows,
          col_widths=[Emu(5500000), Emu(2700000)], body_size=13)
add_text(s, MARGIN_L, Emu(5050000), Emu(10800000), Emu(1300000),
         "光把評測協定從「固定held-out測試集」換成「35-fold」，同一個模型的Mgen就能自動"
         "高出2.1~3個百分點——35-fold每折用約97%資料訓練（固定切分只有80%），這是論文"
         "分數看起來比較高的部分原因，不是模型本身更強。本專案獨立驗證方向一致（+1.64pt）。",
         font=F_BODY, size=13, color=MUTED, line_spacing=1.3)

# --- Slide 7: 任務三 - 論文的方法 ------------------------------------------
s = blank_slide(prs)
header_block(s, 6, "任務三 \u00b7 TASK 3", "論文的資料擴增方法：從真實標註統計取樣")
add_quote_card(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(2400000),
    "The generation of the augmented set is based on the fingering frequency "
    "distribution and the pitch-difference corresponding to the fingering "
    "in PIG... statistics are made on the pitch-difference with a frequency "
    "of more than 5%... the transition probability matrix of the front and "
    "back fingerings is established... generates a total of 50 cases of "
    "data, and the length of each case is between 150 and 300.",
    "\u2014 Guan & Zhao (2022), \u00a74.3.4 + Appendix")
add_text(s, MARGIN_L, Emu(4550000), Emu(10800000), Emu(1700000),
         "從PIG訓練集統計「指法轉移」頻率分佈（依上行/下行/和弦分桶、只保留頻率>5%的"
         "轉移），建轉移機率表後取樣生成50段合成序列（每段150\u2013300音符），加進訓練集。"
         "論文效果：Mgen +1.23pt、Mhigh +0.9pt。",
         font=F_BODY, size=14, color=DARK, line_spacing=1.3)

# --- Slide 8: 任務三 - 兩次實驗比較 -----------------------------------------
s = blank_slide(prs)
header_block(s, 7, "任務三 \u00b7 RESULT", "兩次資料擴增實驗：方法不同，結果不同")
headers = ["版本", "標籤來源", "raw GM", "adaptive GM"]
rows = [
    ["augment_data.py（09-14）", "PianoPlayer規則引擎（~44%準確率）", "\u22120.4~1.3pt（4種組合全負）", "\u2014"],
    ["augment_data_markov.py（PdF，有篩選）", "PIG真實標註統計取樣（忠實重現）", "+0.24pt", "−0.53pt"],
    ["augment_data_markov.py（PdF_WT，論文情境）", "同上，套用在含學習式轉移層的模型上", "−0.03pt", "+0.30pt"],
]
add_table(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(1500000), headers, rows,
          col_widths=[Emu(3200232), Emu(4300000), Emu(1800000), Emu(1700000)],
          header_size=10.5, body_size=11.5, first_col_bold=False)
add_bullets(s, MARGIN_L, Emu(3750000), Emu(10800000), Emu(2500000), [
    "先前版本用音樂理論生成音階/琶音/和弦，指法用PianoPlayer規則引擎標註——不是從PIG"
    "真實標註取樣，結果全部是負的，很可能是標籤品質不佳（~44%準確率）拖累的。",
    "這次改成直接從PIG訓練集統計指法轉移頻率分佈再取樣生成，是論文方法的忠實重現。"
    "raw GM方向轉正，但adaptive（hybrid解碼）反而下降——比先前進步，但還沒完全重現"
    "論文的+1.23pt。",
], size=13.5)

# --- Slide 9: 任務三 - 為什麼沒有完全重現 -----------------------------------
s = blank_slide(prs)
header_block(s, 8, "任務三 \u00b7 分析 \u00b7 ANALYSIS", "為什麼adaptive反而變差？")
add_text(s, MARGIN_L, Emu(1950000), Emu(10800000), Emu(700000),
         "技術上合理的解釋：解碼先驗被「頻率>5%篩選」扭曲",
         font=F_TITLE, size=18, bold=True, color=DARK)
add_bullets(s, MARGIN_L, Emu(2750000), Emu(10800000), Emu(2600000), [
    "adaptive/hybrid解碼會用訓練集統計出的指法轉移頻率當「解碼先驗」，而這個訓練集"
    "包含了合成資料。",
    "生成演算法依論文描述「頻率>5%才保留」做篩選，等於只從常見轉移取樣，完全捨棄"
    "訓練集裡真實存在、但頻率較低的轉移組合——合成資料的轉移分布因此比真實資料"
    "更集中在少數常見模式。",
    "約9000\u201315000個額外合成音符混進訓練集後，把解碼先驗的統計量往「常見轉移」拉得"
    "更極端，在測試集裡較少見、但合法的轉移上判斷變差。",
    "另外，論文的B\u2192D對照是在「已有學習式手指轉移層(WT)+prior rule」的完整模型上"
    "疊加擴增集；這次是在沒有WT層的陽春PdF變體上測試，情境不完全對等。",
], size=13.5)

# --- Slide 9b: 任務三 - 四項追加實驗 ----------------------------------------
s = blank_slide(prs)
header_block(s, 9, "任務三 · 追加實驗 · FOLLOW-UP", "四個方向都做了，答案更完整")
headers = ["追加實驗", "結果", "結論"]
rows = [
    ["(a) 套用在10維特徵baseline上", "66.44% → 65.62% (-0.82pt)", "負面：對本專案主力模型沒幫助"],
    ["(b) 拿掉5%頻率篩選門檻", "adaptive -0.53pt → -0.30pt", "部分支持：篩選確實是原因之一"],
    ["(c) 在PdF_WT(含轉移層)上測試", "+IFR HARD: 65.99% → 66.29%", "正面：+0.30pt，最貼近論文情境"],
    ["(d) 人工抽查合成序列", "0/39大跳；八度配1-5指等", "生成品質正常，不是adaptive變差的主因"],
]
add_table(s, MARGIN_L, Emu(1900000), Emu(11000232), Emu(2600000), headers, rows,
          col_widths=[Emu(3500232), Emu(3300000), Emu(4200000)],
          header_size=10.5, body_size=11, first_col_bold=False)
add_card(s, MARGIN_L, Emu(4750000), Emu(11000232), Emu(1650000))
add_text(s, MARGIN_L + Emu(228600), Emu(4930000), Emu(10500000), Emu(1300000),
         "最重要的發現：擴增效果高度依賴模型架構——套用在簡化的PdF或本專案主力"
         "10維特徵模型上是負面或中性的，但在最貼近論文原始情境（含學習式方向轉移層）"
         "的PdF_WT上，忠實重現的方法確實帶來正向效果，且遠勝先前PianoPlayer標註版本。",
         font=F_BODY, size=13, bold=True, color=DARK, line_spacing=1.32)

# --- Slide 10: 結論 --------------------------------------------------------
s = blank_slide(prs)
header_block(s, 10, "結論 \u00b7 CONCLUSION", "三個任務的答案，跟建議後續")
headers = ["任務", "狀態", "一句話結論"]
rows = [
    ["1. 特徵消融", "✅ 完成", "is_black、interval兩手一致最重要；duration_log/pitch_norm各自單手穩健，其餘為噪訊"],
    ["2. 35-fold溯源", "\u2705 完成", "PIG結構決定，非慣例；協定本身比固定切分寬鬆(+2~3pt)"],
    ["3. 擴增重現", "✅ 完成", "套用主力模型是負的(−0.82pt)；PdF_WT(含轉移層)上是正的(+0.30pt)，效果依模型架構而定"],
]
add_table(s, MARGIN_L, Emu(1900000), Emu(11000232), Emu(1750000), headers, rows,
          col_widths=[Emu(2200232), Emu(1300000), Emu(7500000)],
          header_size=10.5, body_size=11.5, first_col_bold=False)
add_card(s, MARGIN_L, Emu(3950000), Emu(11000232), Emu(2100000))
add_bullets(s, MARGIN_L + Emu(228600), Emu(4130000), Emu(10500000), Emu(1750000), [
    "三個任務都已有明確答案，含4項追加實驗。若還想繼續深挖（非必要）：",
    "把pitch_norm從左手模型正式移除，看實際部署的GM會不會提升。",
    "資料擴增在PdF_WT上出現正效果，可疊加(b)無篩選+(c)PdF_WT一起測試，看兩個正向因子加總效果會不會更明顯。",
], size=13, gap=Pt(6), color=DARK, bullet_color=GOLD)


for s in prs.slides:
    add_footer(s, "指導教授任務報告 \u00b7 Advisor Tasks Report")

out_path = r"C:\pianoplayer\Advisor_Tasks_Report_2026-09-23.pptx"
prs.save(out_path)
print("Saved:", out_path)

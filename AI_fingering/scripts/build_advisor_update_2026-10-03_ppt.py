"""產生 2026-10-03 指導教授進度說明簡報（.pptx）。

這份簡報是給指導教授看的「決策導向」摘要，不是逐實驗細節報告（細節見
docs/synthesis_and_ceiling_2026-10-02.md）。重點是：目前正式版本是什麼、
為什麼這個數字已經接近理論上限、以及我們對「要不要把規則接進影片系統」
這個問題做了什麼驗證並得出什麼結論。

視覺風格延續同系列簡報（米白底、Georgia大標、Consolas小標籤、鋼琴鍵裝飾條）。

用法：python build_advisor_update_2026-10-03_ppt.py
輸出：C:\\pianoplayer\\AI_Fingering_Advisor_Update_2026-10-03.pptx
"""

from __future__ import annotations

from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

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
TOTAL_SLIDES = 10


def new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def blank_slide(prs):
    layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(layout)
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_W, SLIDE_H)
    bg.fill.solid(); bg.fill.fore_color.rgb = BG; bg.line.fill.background(); bg.shadow.inherit = False
    return slide


def _set_run(run, font=F_BODY, size=11, bold=False, color=DARK, italic=False):
    run.font.name = font; run.font.size = Pt(size); run.font.bold = bold
    run.font.italic = italic; run.font.color.rgb = color


def add_text(slide, left, top, width, height, text, font=F_BODY, size=11, bold=False,
             color=DARK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=None, italic=False):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if line_spacing: p.line_spacing = line_spacing
        run = p.add_run(); run.text = line
        _set_run(run, font=font, size=size, bold=bold, color=color, italic=italic)
    return box


def add_eyebrow(slide, text, top=Emu(566928), left=MARGIN_L, width=Emu(9000000)):
    return add_text(slide, left, top, width, Emu(274320), text, font=F_EYEBROW, size=12.5, bold=True, color=GOLD)


def add_page_number(slide, n):
    return add_text(slide, Emu(10408615), Emu(585216), Emu(1188720), Emu(274320),
                     f"{n:02d} \u2014 {TOTAL_SLIDES:02d}", font=F_EYEBROW, size=11, color=FAINT, align=PP_ALIGN.RIGHT)


def add_footer(slide, text):
    return add_text(slide, MARGIN_L, Emu(6473952), Emu(9000000), Emu(274320), text, font=F_EYEBROW, size=9.5, color=FAINT)


def add_title(slide, text, top=Emu(841248), size=30, width=Emu(10789920), height=Emu(822960)):
    return add_text(slide, MARGIN_L, top, width, height, text, font=F_TITLE, size=size, bold=True, color=DARK)


def header_block(slide, page_no, eyebrow, title, title_size=28, title_top=Emu(841248)):
    add_eyebrow(slide, eyebrow); add_page_number(slide, page_no); add_title(slide, title, top=title_top, size=title_size)


def add_card(slide, left, top, width, height, fill=CARD):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    try: shp.adjustments[0] = 0.06
    except Exception: pass
    shp.fill.solid(); shp.fill.fore_color.rgb = fill; shp.line.fill.background(); shp.shadow.inherit = False
    return shp


def add_stat_card(slide, left, top, width, height, big, label, sub=None, big_color=DARK):
    add_card(slide, left, top, width, height)
    pad = Emu(182880)
    add_text(slide, left + pad, top + Emu(137160), width - 2 * pad, Emu(548640), big, font=F_TITLE, size=26, bold=True, color=big_color)
    add_text(slide, left + pad, top + Emu(685800), width - 2 * pad, Emu(365760), label, font=F_EYEBROW, size=9.5, bold=True, color=GOLD)
    if sub:
        add_text(slide, left + pad, top + height - Emu(548640), width - 2 * pad, Emu(502920), sub, font=F_BODY, size=9, color=MUTED, line_spacing=1.15)


def add_table(slide, left, top, width, height, headers, rows, col_widths=None,
              header_size=10.5, body_size=11, first_col_bold=True, row_colors=None):
    n_rows = len(rows) + 1; n_cols = len(headers)
    gframe = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    tbl = gframe.table
    tbl._tbl.find(qn("a:tblPr")).set("firstRow", "1"); tbl._tbl.find(qn("a:tblPr")).set("bandRow", "1")
    style_el = tbl._tbl.find(qn("a:tblPr")).find(qn("a:tableStyleId"))
    if style_el is None:
        style_el = tbl._tbl.find(qn("a:tblPr")).makeelement(qn("a:tableStyleId"), {})
        tbl._tbl.find(qn("a:tblPr")).append(style_el)
    style_el.text = NO_GRID_TABLE_STYLE
    if col_widths:
        for i, w in enumerate(col_widths): tbl.columns[i].width = w
    for ci, htext in enumerate(headers):
        cell = tbl.cell(0, ci); cell.fill.solid(); cell.fill.fore_color.rgb = BG; cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame; tf.word_wrap = True; p = tf.paragraphs[0]; run = p.add_run(); run.text = htext
        _set_run(run, font=F_EYEBROW, size=header_size, bold=True, color=FAINT)
    for ri, row in enumerate(rows):
        fill = CARD if ri % 2 == 0 else BG
        text_color_row = row_colors[ri] if row_colors else None
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci); cell.fill.solid(); cell.fill.fore_color.rgb = fill; cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame; tf.word_wrap = True; p = tf.paragraphs[0]; run = p.add_run(); run.text = str(val)
            bold = first_col_bold and ci == 0
            color = text_color_row if text_color_row else DARK
            _set_run(run, font=F_BODY, size=body_size, bold=bold, color=color)
    return gframe


def add_bullets(slide, left, top, width, height, items, size=13, gap=Pt(8), color=MUTED, bullet_color=GOLD):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame; tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = gap
        r1 = p.add_run(); r1.text = "\u2014  "; _set_run(r1, font=F_EYEBROW, size=size, bold=True, color=bullet_color)
        r2 = p.add_run(); r2.text = item; _set_run(r2, font=F_BODY, size=size, color=color)
    return box


def add_quote_card(slide, left, top, width, height, quote, cite):
    add_card(slide, left, top, width, height, fill=CARD)
    pad = Emu(228600)
    add_text(slide, left + pad, top + Emu(137160), Emu(365760), Emu(365760), "\u201C", font=F_TITLE, size=30, bold=True, color=GOLD)
    add_text(slide, left + pad + Emu(365760), top + Emu(182880), width - 2 * pad - Emu(365760),
             height - Emu(731520), quote, font=F_BODY, size=12.5, color=DARK, italic=True, line_spacing=1.3)
    add_text(slide, left + pad, top + height - Emu(411480), width - 2 * pad, Emu(320040), cite, font=F_EYEBROW, size=10, color=FAINT)


prs = new_deck()

# --- 1 標題 ---
s = blank_slide(prs)
add_text(s, MARGIN_L, Emu(1554480), Emu(9144000), Emu(365760), "指導教授進度說明 \u00b7 2026-10-03", font=F_EYEBROW, size=13, bold=True, color=GOLD)
add_text(s, MARGIN_L, Emu(1965960), Emu(10789920), Emu(1828800), "正式版本：69.0%，逼近人類天花板的96%", font=F_TITLE, size=40, bold=True, color=DARK)
add_text(s, MARGIN_L, Emu(3429000), Emu(9700000), Emu(1000000),
         "production checkpoint 已更新並通過三層驗證；另外做了一次「IFR規則在真實影片資料上"
         "到底有沒有用」的跨領域驗證，結論是不建議為了準確率接進影片系統。",
         font=F_BODY, size=17, color=MUTED, line_spacing=1.25)
key_y = Emu(4600000); white_w, white_h = Emu(566928), Emu(914400)
for i in range(18):
    k = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, MARGIN_L + i * white_w, key_y, white_w, white_h)
    k.fill.solid(); k.fill.fore_color.rgb = WHITE_KEY; k.line.fill.background(); k.shadow.inherit = False
for x in [1060704, 1627632, 2761488, 3328416, 3895344, 5029200, 5596128, 6729984, 7296912, 7863840, 8997696, 9564624]:
    k = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(x), key_y, Emu(201168), Emu(566928))
    k.fill.solid(); k.fill.fore_color.rgb = BLACK_KEY; k.line.fill.background(); k.shadow.inherit = False
add_text(s, MARGIN_L, Emu(5750000), Emu(10000000), Emu(320040),
         "checkpoints_bilstm_hybrid/ \u00b7 ensemble + 4維特徵子集 + 無篩選擴增 \u2014 2026-10-03",
         font=F_EYEBROW, size=11.5, color=FAINT)

# --- 2 摘要 ---
s = blank_slide(prs)
header_block(s, 1, "摘要 \u00b7 SUMMARY", "一句話：已逼近理論上限，且做了一次風險驗證")
card_w, card_h, gap = Emu(5420000), Emu(2750000), Emu(160000)
stats = [
    ("69.04%", "正式版本 GM（已部署）",
     "右手沿用10維無擴增模型，左手換成4維特徵+無篩選擴增，兩手皆用IFR hybrid解碼、"
     "各自3種子ensemble——比前一版（68.29%）再進步 +0.75pt，已通過三層存讀檔驗證。"),
    ("95.9%", "達人類標註者一致率上限的比例",
     "人類標註者彼此對同一首曲子的指法，一致率只有72.0%（指法本來就有多解）。"
     "69.04%已經是這個天花板的95.9%，剩餘進步空間非常窄。"),
]
for i, (big, label, sub) in enumerate(stats):
    add_stat_card(s, MARGIN_L + i * (card_w + gap), Emu(2050000), card_w, card_h, big, label, sub, big_color=GOOD)
add_text(s, MARGIN_L, Emu(5150000), Emu(10800000), Emu(1200000),
         "另外針對「要不要把IFR規則接進影片分析系統」這個問題，做了一次用真實影片資料的"
         "跨領域驗證（而不是直接假設PIG樂譜上測好的規則可以照搬）——結論：準確率沒有幫助，"
         "但能把「生理上不可能的指法建議」完全消除，詳見第7頁。",
         font=F_BODY, size=13, color=MUTED, line_spacing=1.3)

# --- 3 為什麼69%已經很好：人類天花板 ---
s = blank_slide(prs)
header_block(s, 2, "為什麼69% 已經很好 \u00b7 CEILING", "指法本身有多解，不是標準答案題")
add_quote_card(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(1600000),
    "PIG測試集裡，同一首曲子常由不同人各自標註指法。量測「人類標註者彼此的一致率」，"
    "結果只有72.0%——就連兩位人類音樂家，對同一首曲子該怎麼按指法也只有七成會一致。",
    "\u2014 docs/experiment_report.md Phase E（2026-07-22）")
headers = ["指標", "數字"]
rows = [
    ["人類標註者間一致率（天花板）", "72.0%"],
    ["目前正式版本 GM", "69.04%"],
    ["達天花板比例", "95.9%"],
]
row_colors = [FAINT, GOOD, GOOD]
add_table(s, MARGIN_L, Emu(3800000), Emu(7000000), Emu(1700000), headers, rows,
          col_widths=[Emu(5000232), Emu(2000000)], header_size=11, body_size=13, first_col_bold=False, row_colors=row_colors)
add_text(s, MARGIN_L, Emu(5750000), Emu(10800000), Emu(700000),
         "建議論文講法：模型已逼近此任務因指法選擇固有多解性而存在的理論上限，"
         "而非特徵工程或超參數調校不足。",
         font=F_BODY, size=13, bold=True, color=DARK, italic=True, line_spacing=1.3)

# --- 4 時間線 ---
s = blank_slide(prs)
header_block(s, 3, "時間線 \u00b7 TIMELINE", "一路做過的事：為什麼都只在 \u00b11pt 徘徊")
headers = ["日期", "實驗", "結果"]
rows = [
    ["08-12", "IFR 規則取代 PianoPlayer 解碼", "+1.5pt，HARD違規歸零"],
    ["09-23", "單特徵消融（含多種子）", "確認核心有效特徵，其餘多為噪訊"],
    ["10-01", "系統化特徵前向選擇 + 資料擴增遷移", "各自 +0.3~0.6pt"],
    ["10-01", "模型正則化（對照過擬合假說）", "負面：確認問題是特徵本身，非模型容量"],
    ["10-02", "3模型 Ensemble（正式版）", "68.29%，固定可重現"],
    ["10-02", "4維特徵+左手擴增疊加（意外發現）", "+0.75pt，分手拆解找出RH/LH方向不同"],
    ["10-03", "重新包裝並部署為新 production", "69.04%，三層驗證通過"],
]
add_table(s, MARGIN_L, Emu(1900000), Emu(11000232), Emu(3600000), headers, rows,
          col_widths=[Emu(1400232), Emu(5100000), Emu(4500000)], header_size=10.5, body_size=11.5, first_col_bold=False)
add_text(s, MARGIN_L, Emu(5750000), Emu(10800000), Emu(700000),
         "每一步貢獻都很小、且需要多種子才能確認方向——這正是「已接近72%天花板」"
         "會出現的訊號。",
         font=F_BODY, size=12.5, color=MUTED, italic=True)

# --- 5 正式配置 ---
s = blank_slide(prs)
header_block(s, 4, "正式配置 \u00b7 PRODUCTION", "右手維持、左手換新，兩手各自3模型ensemble")
headers = ["", "右手 RH", "左手 LH"]
rows = [
    ["特徵維度", "10維（全特徵）", "4維（is_black/interval/ioi_log/n_in_chord_norm）"],
    ["資料擴增", "無", "無篩選 Markov 擴增（+50首合成曲目）"],
    ["Ensemble", "3種子平均 softmax", "3種子平均 softmax"],
    ["解碼規則", "IFR hybrid Viterbi", "IFR hybrid Viterbi"],
    ["測試集 GM", "65.43%（不變）", "73.23%（新，+1.62pt）"],
]
add_table(s, MARGIN_L, Emu(1900000), Emu(11000232), Emu(3200000), headers, rows,
          col_widths=[Emu(2000232), Emu(4000000), Emu(5000000)], header_size=10.5, body_size=12, first_col_bold=True)
add_card(s, MARGIN_L, Emu(5350000), Emu(11000232), Emu(900000))
add_text(s, MARGIN_L + Emu(228600), Emu(5460000), Emu(10500000), Emu(700000),
         "部署方式：左手模型外層加一個固定權重的轉接層，對外仍接受完整10維輸入——"
         "下游程式（影片分析pipeline等）完全不用修改。舊版本備份於"
         "checkpoints_bilstm_hybrid_backup_2026-10-0{2,3}/，可隨時復原。",
         font=F_BODY, size=12, color=DARK, line_spacing=1.3)

# --- 6 任務D發現 ---
s = blank_slide(prs)
header_block(s, 5, "意外發現 \u00b7 FINDING", "4維特徵對左右手的效果方向相反")
headers = ["手", "10維版本", "4維版本", "\u0394"]
rows = [
    ["RH（皆無擴增）", "65.43%", "64.57%", "\u22120.86pt（負面）"],
    ["LH（皆有擴增）", "71.61%", "73.25%", "+1.64pt（正面）"],
]
row_colors = [WARN, GOOD]
add_table(s, MARGIN_L, Emu(1950000), Emu(9500000), Emu(1600000), headers, rows,
          col_widths=[Emu(3000232), Emu(2200000), Emu(2200000), Emu(2200000)], header_size=10.5, body_size=13,
          first_col_bold=True, row_colors=row_colors)
add_bullets(s, MARGIN_L, Emu(3900000), Emu(11000232), Emu(1600000), [
    "原本任務A的結論「兩手都用4維更穩定」，在跟正式production基準做公平對照後並不成立——"
    "4維的優勢其實只來自左手。",
    "用這個洞察重組：右手維持10維、左手換4維+擴增，GM來到69.04%（事後重組發現）、"
    "獨立重新驗證後確認69.04%無誤，才正式部署。",
], size=13, gap=Pt(10))
add_card(s, MARGIN_L, Emu(5700000), Emu(11000232), Emu(650000))
add_text(s, MARGIN_L + Emu(228600), Emu(5790000), Emu(10500000), Emu(500000),
         "方法學意義：系統化組合搜尋能發現單特徵消融看不到的交互作用與左右手不對稱性。",
         font=F_BODY, size=12, bold=True, color=GOLD)

# --- 7 跨領域驗證 ---
s = blank_slide(prs)
header_block(s, 6, "風險驗證 \u00b7 CROSS-DOMAIN", "IFR規則接進影片系統，值得嗎？")
add_text(s, MARGIN_L, Emu(1850000), Emu(11000232), Emu(700000),
         "影片分析pipeline目前用argmax（無規則），沒有套用IFR。在換上去之前，先拿107筆"
         "真實PianoVAM影片資料離線驗證：IFR規則（用PIG調好的參數）在真實影片上是加分還是扣分？",
         font=F_BODY, size=13, color=DARK, line_spacing=1.3)
headers = ["", "argmax（現況）", "IFR hybrid", "\u0394"]
rows = [
    ["右手 GM", "57.26%", "56.24%", "\u22121.02pt"],
    ["左手 GM", "57.04%", "57.80%", "+0.76pt"],
    ["整體 GM", "57.16%", "56.90%", "\u22120.26pt"],
    ["HARD 違規數（兩手合計）", "10,500", "0", "全數消除"],
]
row_colors = [WARN, GOOD, WARN, GOOD]
add_table(s, MARGIN_L, Emu(2750000), Emu(11000232), Emu(2300000), headers, rows,
          col_widths=[Emu(4000232), Emu(2333000), Emu(2333000), Emu(2334000)], header_size=10.5, body_size=12.5,
          first_col_bold=False, row_colors=row_colors)
add_card(s, MARGIN_L, Emu(5300000), Emu(11000232), Emu(950000))
add_text(s, MARGIN_L + Emu(228600), Emu(5410000), Emu(10500000), Emu(750000),
         "結論：準確率角度整體微幅負面（右手變差幅度大於左手變好），不建議為了準確率接入。"
         "但HARD違規（生理上不可能的指法）全數消除，若重視「不出包」而非分數，仍值得考慮。",
         font=F_BODY, size=12.5, bold=True, color=DARK, line_spacing=1.3)

# --- 8 資料限制：跨資料集數字不是系統準確率 ---
s = blank_slide(prs)
header_block(s, 7, "資料限制 · CAVEAT", "上一頁的 57.16%／56.90%，不能當成「系統準確率」")
add_text(s, MARGIN_L, Emu(1850000), Emu(11000232), Emu(900000),
         "上一頁兩種解碼方式比較用的「真實指法」，不是人工標註——是"
         "`pianovam_finger_prototype.py` 用 MediaPipe 手部骨架 + 鍵盤座標轉換 + "
         "水平位置命中（容忍0.6個白鍵寬）自己算出來的假標籤，這套幾何演算法"
         "本身從未被獨立驗證過準確度，PianoVAM官方的人工指法標籤目前也還沒釋出。",
         font=F_BODY, size=13, color=DARK, line_spacing=1.3)
headers = ["", "PIG（69.04%／68.29%）", "PianoVAM（57.16%／56.90%）"]
rows = [
    ["「真實指法」來源", "音樂家人工標註", "幾何演算法猜測（假標籤）"],
    ["來源可信度", "已知可信", "未經獨立驗證"],
    ["數字代表的意義", "模型 vs 正確答案", "模型 vs 演算法猜測"],
]
row_colors = [GOOD, WARN, WARN]
add_table(s, MARGIN_L, Emu(2950000), Emu(11000232), Emu(1900000), headers, rows,
          col_widths=[Emu(3000232), Emu(4000000), Emu(4000000)], header_size=10.5, body_size=12.5,
          first_col_bold=True, row_colors=row_colors)
add_card(s, MARGIN_L, Emu(5050000), Emu(11000232), Emu(1350000))
add_text(s, MARGIN_L + Emu(228600), Emu(5160000), Emu(10500000), Emu(1150000),
         "決定暫緩修正，不是忽略這個問題：(a) PianoVAM官方標籤尚未釋出，無法直接替換；"
         "(b) 自己找人標註一批小樣本也無法證明那份標註本身夠準確，等於只是換一個同樣"
         "未經驗證的真值，無法真正解決問題。兩個前提都不成立前，投入時間修正的效益不高，"
         "列為低優先度後續項目。本報告核心主張（PIG 69.04%，人工標註、逼近72%天花板）"
         "不受影響，但之後引用PianoVAM數字時必須附帶此說明。",
         font=F_BODY, size=12, bold=True, color=DARK, line_spacing=1.3)

# --- 9 結論與建議 ---
s = blank_slide(prs)
header_block(s, 8, "結論與建議 · RECOMMENDATION", "準確率這條線，建議到此為止")
add_bullets(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(2600000), [
    "正式版本（69.04%）已經是這個系列實驗測過最好、且有完整驗證的數字，相當於人類標註者"
    "一致率天花板（72.0%）的95.9%——已經是可以寫進論文、站得住腳的收尾論點。",
    "最近幾個系統化嘗試（特徵選擇、資料擴增、正則化、ensemble）的邊際效益都在1pt以內，"
    "報酬遞減已經很明顯，繼續在這條線上投入時間的效益會越來越低。",
    "影片pipeline是否接入IFR規則，已有數據支持「不建議為了準確率接入」的結論，"
    "若要接入應該是為了消除生理上不可能的指法，而不是衝分數。",
], size=14, gap=Pt(12))
add_card(s, MARGIN_L, Emu(4900000), Emu(11000232), Emu(1500000))
add_text(s, MARGIN_L + Emu(228600), Emu(5050000), Emu(10500000), Emu(1250000),
         "建議下一步：把研究精力轉向教授原本提的方向二——影片指法分析／個人化回饋"
         "（hand_span_estimator.py已有雛形）。這是目前唯一還有明顯未開發空間的方向，"
         "且跟準確率這條線互補、不受72%天花板限制。",
         font=F_BODY, size=13, bold=True, color=GOOD, line_spacing=1.35)

# --- 10 附錄 ---
s = blank_slide(prs)
header_block(s, 9, "附錄 · APPENDIX", "產出檔案與安全措施")
add_bullets(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(3200000), [
    "完整細節報告：docs/synthesis_and_ceiling_2026-10-02.md（任務A~D全部過程、數字、除錯記錄，"
    "含「已知限制追加」一節）",
    "正式checkpoint：checkpoints_bilstm_hybrid/{rh,lh}_bilstm_full.keras（已部署、三層驗證通過）",
    "舊版本備份：checkpoints_bilstm_hybrid_backup_2026-10-02/、_2026-10-03/（可隨時復原）",
    "跨領域驗證腳本：validate_ifr_on_pianovam.py、outputs_ifr_pianovam_validation/comparison.csv",
    "部署腳本：deploy_lh_feat4_ensemble.py（10維轉接層 + 3-tower ensemble的重新包裝與三層驗證）",
    "PianoVAM數字可信度完整討論：docs/video_fingering_system_plan_2026-09-20.md §10（2026-10-05追加）",
], size=13, gap=Pt(9))

for s in prs.slides:
    add_footer(s, "AI_fingering \u00b7 指導教授進度說明 \u00b7 2026-10-03")

out_path = r"C:\pianoplayer\AI_Fingering_Advisor_Update_2026-10-03.pptx"
prs.save(out_path)
print("Saved:", out_path)

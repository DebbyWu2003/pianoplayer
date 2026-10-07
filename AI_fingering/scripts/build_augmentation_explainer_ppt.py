"""產生「資料擴增方法說明」簡報（.pptx）——解釋production（69.04%）版本左手
模型用的「無篩選Markov合成擴增」具體做了什麼事，給指導教授看的說明簡報。

視覺風格延續同系列簡報（米白底、Georgia大標、Consolas小標籤、鋼琴鍵裝飾條），
色票/字體/輔助函式沿用同一套token。

內容取材自：
  - AI_fingering/augment_data_markov.py（擴增演算法本身）
  - AI_fingering/docs/feature_search_and_augmentation_v2_2026-10-01.md（任務B：
    無篩選擴增遷移到10維主力模型、左右手不對稱效果的數字）
  - AI_fingering/docs/advisor_tasks_report_2026-09-23.md（任務三(a)：「有篩選」
    版本在10維模型上是負面的，用來對照說明為什麼production選「無篩選」）
  - AI_fingering/docs/synthesis_and_ceiling_2026-10-02.md（最終69.04%組態）

用法：python build_augmentation_explainer_ppt.py
輸出：C:\\pianoplayer\\Data_Augmentation_Explainer_2026-10-05.pptx
"""

from __future__ import annotations

from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

# ---------------------------------------------------------------------------
# 色票 / 字體（跟前幾版簡報同一套 token）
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
TOTAL_SLIDES = 9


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


def add_numbered_steps(slide, left, top, width, items, size=13.5, gap=Pt(14), num_color=GOLD, text_color=DARK):
    box = slide.shapes.add_textbox(left, top, width, Emu(3000000))
    tf = box.text_frame; tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = gap
        r1 = p.add_run(); r1.text = f"{i+1}.  "; _set_run(r1, font=F_EYEBROW, size=size, bold=True, color=num_color)
        r2 = p.add_run(); r2.text = item; _set_run(r2, font=F_BODY, size=size, color=text_color)
    return box


prs = new_deck()

# --- 1 標題 ---
s = blank_slide(prs)
add_text(s, MARGIN_L, Emu(1554480), Emu(9144000), Emu(365760), "資料擴增方法說明 \u00b7 2026-10-05", font=F_EYEBROW, size=13, bold=True, color=GOLD)
add_text(s, MARGIN_L, Emu(1965960), Emu(10789920), Emu(1828800), "左手「無篩選 Markov 合成擴增」具體做了什麼", font=F_TITLE, size=36, bold=True, color=DARK)
add_text(s, MARGIN_L, Emu(3429000), Emu(9700000), Emu(1000000),
         "正式版本（69.04%）的左手模型，額外加了50段用統計方法生成的合成曲目一起訓練。"
         "這份簡報說明：這個擴增具體在做什麼、為什麼只對左手用、以及實際帶來多少幫助。",
         font=F_BODY, size=17, color=MUTED, line_spacing=1.25)
key_y = Emu(4600000); white_w, white_h = Emu(566928), Emu(914400)
for i in range(18):
    k = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, MARGIN_L + i * white_w, key_y, white_w, white_h)
    k.fill.solid(); k.fill.fore_color.rgb = WHITE_KEY; k.line.fill.background(); k.shadow.inherit = False
for x in [1060704, 1627632, 2761488, 3328416, 3895344, 5029200, 5596128, 6729984, 7296912, 7863840, 8997696, 9564624]:
    k = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(x), key_y, Emu(201168), Emu(566928))
    k.fill.solid(); k.fill.fore_color.rgb = BLACK_KEY; k.line.fill.background(); k.shadow.inherit = False
add_text(s, MARGIN_L, Emu(5750000), Emu(10000000), Emu(320040),
         "augment_data_markov.py \u00b7 Guan & Zhao (2022) 附錄方法重現 \u2014 2026-10-05",
         font=F_EYEBROW, size=11.5, color=FAINT)

# --- 2 為什麼需要資料擴增 ---
s = blank_slide(prs)
header_block(s, 1, "動機 \u00b7 WHY", "PIG訓練資料不大，左手罕見的指法轉移學得不夠扎實")
add_bullets(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(2400000), [
    "PIG訓練集固定134首曲子，相對深度學習模型的胃口並不算多。",
    "某些「手指轉移」模式（例如小指接某個特定和弦）在真實資料裡出現次數很少，"
    "模型看過的例子不夠，容易學不穩。",
    "左手的資料量/多樣性又比右手更吃緊（右手旋律線較規律，左手伴奏型態更分散），"
    "這個落差在後面任務B的結果裡會重新出現，是理解「為什麼只對左手擴增」的關鍵。",
    "解法：不是收集更多真實錄音（成本高），而是用統計方法，從既有的真實標註"
    "「學出」指法轉移的規律，再拿這個規律去生成額外的合成訓練例子。",
], size=14, gap=Pt(12))
add_card(s, MARGIN_L, Emu(4950000), Emu(11000232), Emu(1150000))
add_text(s, MARGIN_L + Emu(228600), Emu(5060000), Emu(10500000), Emu(950000),
         "方法出處：忠實重現 Guan & Zhao (2022) 論文附錄描述的生成方法，不是本專案自創——"
         "這樣才能跟論文報告的 +1.23pt 增益做對照。",
         font=F_BODY, size=13, bold=True, color=DARK, line_spacing=1.3)

# --- 3 核心方法 step1：統計真實轉移機率 ---
s = blank_slide(prs)
header_block(s, 2, "方法 Step 1 \u00b7 統計", "先從真實資料，統計出一張「轉移機率表」")
add_text(s, MARGIN_L, Emu(1850000), Emu(11000232), Emu(750000),
         "掃過PIG訓練集裡每一手真實的指法標註，對每個音符記錄：上一個音用第幾指、"
         "這個音跟上一個音的關係、下一個音實際用了第幾指、音高差了幾個半音。",
         font=F_BODY, size=13.5, color=DARK, line_spacing=1.3)
headers = ["音符關係類型", "判斷依據", "白話例子"]
rows = [
    ["rising / falling", "下一音音高比上一音高／低", "音階向上/向下爬"],
    ["same", "音高相同（同音重複）", "同一個音連續彈兩次"],
    ["chord_start", "下一音是新和弦的第一個音", "接到一個新和弦"],
    ["chord_member", "下一音是同一個和弦內的音", "同一個和弦內的其他音"],
]
add_table(s, MARGIN_L, Emu(2750000), Emu(11000232), Emu(2300000), headers, rows,
          col_widths=[Emu(2600232), Emu(4200000), Emu(4200000)], header_size=10.5, body_size=12.5,
          first_col_bold=True)
add_card(s, MARGIN_L, Emu(5300000), Emu(11000232), Emu(950000))
add_text(s, MARGIN_L + Emu(228600), Emu(5410000), Emu(10500000), Emu(750000),
         "把「上一指法 + 這四種關係類型」當條件，統計「下一指法、音高差多少」各出現幾次，"
         "就得到一張依真實資料調好權重的機率表——可以想成一顆「加權骰子」。",
         font=F_BODY, size=12.5, bold=True, color=DARK, line_spacing=1.3)

# --- 4 核心方法 step2：用機率表生成合成曲目 ---
s = blank_slide(prs)
header_block(s, 3, "方法 Step 2 \u00b7 生成", "拿這顆「加權骰子」，擲出全新的假曲目")
add_numbered_steps(s, MARGIN_L, Emu(1900000), Emu(11000232), [
    "從訓練集「每首曲子第一個音」的真實分布裡，隨機抽一個起始音高和起始指法。",
    "重複擲骰子：根據目前用的手指，擲出「下一步是上行/下行/同音/和弦」，"
    "再擲出「下一個音用第幾指、音高差幾個半音」，接龍產生下一個音符。",
    "重複步驟2，直到產生長度150～300個音符的一段序列。",
    "整段重複50次，就得到 50 段全新的「合成曲目」——不是真的音樂，是依照真實"
    "統計規律接龍出來的假練習曲，只加進訓練集，不會混進驗證集／測試集。",
], size=14, gap=Pt(13))
add_card(s, MARGIN_L, Emu(5450000), Emu(11000232), Emu(950000))
add_text(s, MARGIN_L + Emu(228600), Emu(5560000), Emu(10500000), Emu(750000),
         "規格沿用論文附錄：50段、每段150～300個音符、每個合成音符固定時值0.4秒、"
         "和弦內音符共用同一個onset時間。",
         font=F_BODY, size=12.5, bold=True, color=DARK, line_spacing=1.3)

# --- 5 關鍵設定：為什麼選「無篩選」 ---
s = blank_slide(prs)
header_block(s, 4, "關鍵設定 \u00b7 FILTER", "「無篩選」是什麼？為什麼不照論文原版加篩選")
add_text(s, MARGIN_L, Emu(1850000), Emu(11000232), Emu(900000),
         "論文原版做法：建骰子之前，先把「出現頻率低於5%的罕見轉移」丟掉，只留下常見"
         "套路。本專案測過兩個版本，在本專案真正使用的10維工程特徵模型上比較：",
         font=F_BODY, size=13.5, color=DARK, line_spacing=1.3)
headers = ["版本", "做法", "兩手合併GM變化", "採用？"]
rows = [
    ["有篩選（照論文）", "丟掉<5%的罕見轉移", "\u22120.82pt（負面）", "\u2717 不採用"],
    ["無篩選（production用）", "保留完整分布，含罕見轉移", "+0.27pt（正面）", "\u2713 採用"],
]
row_colors = [WARN, GOOD]
add_table(s, MARGIN_L, Emu(2900000), Emu(11000232), Emu(1700000), headers, rows,
          col_widths=[Emu(3200232), Emu(3600000), Emu(2400000), Emu(1800000)], header_size=10.5, body_size=12.5,
          first_col_bold=True, row_colors=row_colors)
add_card(s, MARGIN_L, Emu(4850000), Emu(11000232), Emu(1450000))
add_text(s, MARGIN_L + Emu(228600), Emu(4960000), Emu(10500000), Emu(1250000),
         "推測原因：罕見轉移雖然少見，但是真實存在、合理的彈法。篩掉它們會讓合成資料"
         "過度集中在「常見套路」，反而讓模型在解碼時的先驗分布失真；保留完整分布，"
         "合成資料的多樣性更貼近真實資料原本的樣貌。",
         font=F_BODY, size=12.5, bold=True, color=DARK, line_spacing=1.3)

# --- 6 為什麼只對左手用 ---
s = blank_slide(prs)
header_block(s, 5, "意外發現 \u00b7 LEFT-RIGHT", "同一個擴增方法，對左右手效果方向相反")
add_text(s, MARGIN_L, Emu(1850000), Emu(11000232), Emu(700000),
         "把「無篩選擴增」套進10維工程特徵主力模型，分手來看：",
         font=F_BODY, size=13.5, color=DARK, line_spacing=1.3)
headers = ["手", "無擴增基準", "+無篩選擴增", "\u0394"]
rows = [
    ["右手 RH", "65.44% \u00b1 0.30pt", "64.73% \u00b1 0.40pt", "\u22120.72pt（負面）"],
    ["左手 LH", "70.05% \u00b1 0.73pt", "71.46% \u00b1 1.00pt", "+1.40pt（正面）"],
]
row_colors = [WARN, GOOD]
add_table(s, MARGIN_L, Emu(2700000), Emu(11000232), Emu(1700000), headers, rows,
          col_widths=[Emu(2600232), Emu(2900000), Emu(2900000), Emu(2600000)], header_size=10.5, body_size=12.5,
          first_col_bold=True, row_colors=row_colors)
add_bullets(s, MARGIN_L, Emu(4650000), Emu(11000232), Emu(1600000), [
    "這個不對稱模式，先前在另一種完全不同的輸入表示法（pitch-difference token模型）"
    "上也重現過一次，不是單一架構的巧合，是跨架構一致的方向性結果。",
    "推測原因：左手資料量/轉移多樣性本來就比右手少，更依賴外部統計先驗補強，"
    "所以額外的合成轉移資訊對左手邊際價值較高；右手資料本來就夠豐富，"
    "合成資料反而稀釋了原本已經學得不錯的分布。",
    "結論：production版本只對左手套用這個擴增，右手維持無擴增。",
], size=13, gap=Pt(10))

# --- 7 這個方法在最終69.04%版本中的位置 ---
s = blank_slide(prs)
header_block(s, 6, "放進全貌 \u00b7 CONTEXT", "資料擴增只是69.04%版本的其中一塊拼圖")
headers = ["", "右手 RH", "左手 LH"]
rows = [
    ["特徵維度", "10維（全特徵）", "4維（is_black/interval/ioi_log/n_in_chord_norm）"],
    ["資料擴增", "無", "無篩選 Markov 擴增（本簡報主題）"],
    ["Ensemble", "3種子平均 softmax", "3種子平均 softmax"],
    ["解碼規則", "IFR hybrid Viterbi", "IFR hybrid Viterbi"],
    ["測試集 GM", "65.43%", "73.23%"],
]
add_table(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(3200000), headers, rows,
          col_widths=[Emu(2000232), Emu(4000000), Emu(5000000)], header_size=10.5, body_size=12, first_col_bold=True)
add_card(s, MARGIN_L, Emu(5350000), Emu(11000232), Emu(900000))
add_text(s, MARGIN_L + Emu(228600), Emu(5460000), Emu(10500000), Emu(700000),
         "兩手合併加權平均 GM = 69.04%。"
         "資料擴增是左手71.61%\u219273.23%這段進步裡的其中一個貢獻因素，另一個是換成4維特徵。",
         font=F_BODY, size=12, color=DARK, line_spacing=1.3)

# --- 8 結論 ---
s = blank_slide(prs)
header_block(s, 7, "結論 \u00b7 SUMMARY", "一句話：用統計規律生成假曲目，補強左手罕見轉移")
add_bullets(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(2800000), [
    "方法：從PIG真實訓練標註統計「指法轉移機率表」，再用它生成50段長150~300音符的"
    "合成曲目，只加進訓練集，重現Guan & Zhao (2022)論文附錄的方法。",
    "關鍵設定：關掉論文原版「頻率>5%才納入」的篩選，保留完整轉移分布——在本專案的"
    "10維主力模型上，這個「無篩選」版本比「有篩選」版本好（+0.27pt vs \u22120.82pt）。",
    "只對左手套用：同一個擴增對右手是負面的（\u22120.72pt），對左手是正面的"
    "（+1.40pt），方向性在兩種不同輸入表示法上都重現過，不是巧合。",
    "最終貢獻：是production版本（69.04%）左手達到73.23%的其中一個因素，"
    "跟換成4維特徵的效果疊加在一起。",
], size=13.5, gap=Pt(11))

# --- 9 附錄 ---
s = blank_slide(prs)
header_block(s, 8, "附錄 \u00b7 APPENDIX", "方法出處與產出檔案")
add_bullets(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(3000000), [
    "演算法實作：AI_fingering/augment_data_markov.py（含已知簡化決策的完整說明）",
    "論文出處：Guan & Zhao (2022, arXiv:2108.09058) 附錄「Generation method of "
    "augmented set」",
    "「有篩選」版本負面結果：docs/advisor_tasks_report_2026-09-23.md 任務三(a)",
    "「無篩選」遷移到10維模型、左右手不對稱效果：docs/feature_search_and_"
    "augmentation_v2_2026-10-01.md 任務B",
    "最終69.04%組態的完整過程：docs/synthesis_and_ceiling_2026-10-02.md",
], size=13, gap=Pt(10))

for s in prs.slides:
    add_footer(s, "AI_fingering \u00b7 資料擴增方法說明 \u00b7 2026-10-05")

out_path = r"C:\pianoplayer\Data_Augmentation_Explainer_2026-10-05.pptx"
prs.save(out_path)
print("Saved:", out_path)

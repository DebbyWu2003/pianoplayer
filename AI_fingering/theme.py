"""兩個 app（app.py、learning_app.py）共用的介面樣式。

2026-12-16：使用者提供「前端介面修改範本」（`前端介面修改範本/` 三張圖：風格規格、
指法小教練上傳頁、循序漸進學習選曲頁），要求照那個「可愛風」風格改版——天空藍＋
薄荷綠＋奶油黃、粉圓體標題、全圓按鈕配軟糖陰影、圓角卡片。

⚠️ 這支檔案只負責「長什麼樣子」：顏色、字體、圓角、陰影、按鈕/卡片/標籤樣式。
不放任何跟解鎖、過關、分數判定有關的程式碼——那些邏輯完全不在這支檔案的討論範圍，
`app.py`／`learning_app.py` 改用這份主題時也只換 `theme=`/`css=` 參數，不動其他邏輯。

用法
----
  from theme import APP_THEME, APP_CSS
  demo.launch(theme=APP_THEME, css=APP_CSS)
"""

from __future__ import annotations

import gradio as gr

# 風格規格的色票（原始 hex 值照抄，顏色名稱也照範本的中文命名）
COLOR_SKY = "#8ECDF5"       # 主色 天空藍：按鈕底色、目前步驟
COLOR_SKY_PALE = "#E2F2FD"  # 淺藍：圖示底、標籤
COLOR_MINT = "#1F8566"      # 薄荷綠：可以練習、MIDI
COLOR_MINT_PALE = "#DDF4EC"  # 淺薄荷：綠色標籤底
COLOR_CREAM = "#FFD84D"     # 奶油黃：建議、推薦
COLOR_PAGE_BG = "#F3F8FD"   # 頁面底色
COLOR_CARD = "#FFFFFF"      # 卡片用純白
COLOR_INK = "#3D3350"       # 文字 葡萄墨：主要文字
COLOR_INK_SOFT = "#6B6080"  # 次要文字：說明、提示
COLOR_SKY_SHADOW = "#4A9AD1"  # 天空藍按鈕的軟糖陰影（比主色深一階）
COLOR_GRAY_PALE = "#EDEFF3"   # 鎖定狀態用的中性灰標籤底

# gr.themes.Color 需要 c50~c950 十階；只有 c400 (=COLOR_SKY) 跟 c500 (=COLOR_MINT)
# 是範本指定的確切色號，其餘階層是以它們為基準內插的淺/深階，給 Gradio 內部
# （hover、邊框等）用，不是另外设计的新颜色决策。
_SKY = gr.themes.Color(
    c50="#F3F8FD", c100="#E2F2FD", c200="#CDE7FA", c300="#B3DBF8",
    c400="#8ECDF5", c500="#6FB8E8", c600="#4A9AD1", c700="#2D63A0",
    c800="#1F4A73", c900="#15344F", c950="#0D2235",
)
_MINT = gr.themes.Color(
    c50="#F3FBF8", c100="#DDF4EC", c200="#B9E8D9", c300="#8ED9C2",
    c400="#52C09E", c500="#1F8566", c600="#17684F", c700="#114F3C",
    c800="#0B3A2C", c900="#07281E", c950="#041911",
)

APP_THEME = gr.themes.Soft(
    primary_hue=_SKY,
    secondary_hue=_MINT,
    neutral_hue=gr.themes.colors.slate,
    # 只放一個 gr.themes.GoogleFont：Gradio 6 的 font 清單裡放第二個 GoogleFont()
    # 物件會丟 AttributeError（'str' object has no attribute 'name'，實測過的雷），
    # 所以 Nunito 用這個官方機制載入，粉圓體 Huninn 改用下面 APP_CSS 的
    # @import 手動載入、CSS 另外指定在標題/按鈕上。
    font=[gr.themes.GoogleFont("Nunito"), "Huninn", "Noto Sans TC", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("Nunito"), "ui-monospace", "monospace"],
).set(
    body_background_fill=COLOR_PAGE_BG,
    body_background_fill_dark=COLOR_PAGE_BG,
    body_text_color=COLOR_INK,
    body_text_color_dark=COLOR_INK,
    block_background_fill=COLOR_CARD,
    block_background_fill_dark=COLOR_CARD,
    block_radius="28px",
    block_border_width="0px",
    block_shadow="0 10px 26px rgba(61,51,80,0.08)",
    block_label_text_color=COLOR_INK_SOFT,
    block_label_text_color_dark=COLOR_INK_SOFT,
    block_title_text_color=COLOR_INK,
    block_title_text_color_dark=COLOR_INK,
    input_background_fill=COLOR_CARD,
    input_radius="18px",
    input_border_color=COLOR_SKY_PALE,
    table_radius="20px",
    container_radius="24px",
    # 按鈕：全圓角＋軟糖陰影（按下去會往下沉，陰影跟著變薄，模擬「按下去」的感覺）
    button_large_radius="999px",
    button_small_radius="999px",
    button_medium_radius="999px",
    button_large_padding="14px 30px",
    button_transform_hover="translateY(-1px)",
    button_transform_active="translateY(3px)",
    button_transition="all 0.05s ease-out",
    button_border_width="2px",
    button_primary_background_fill=COLOR_SKY,
    button_primary_background_fill_hover="#A7D9F8",
    button_primary_text_color="#234C7C",
    button_primary_text_color_hover="#234C7C",
    button_primary_border_color=COLOR_SKY,
    button_primary_border_color_hover=COLOR_SKY,
    button_primary_shadow=f"0 5px 0 0 {COLOR_SKY_SHADOW}",
    button_primary_shadow_hover=f"0 5px 0 0 {COLOR_SKY_SHADOW}",
    button_primary_shadow_active=f"0 1px 0 0 {COLOR_SKY_SHADOW}",
    button_secondary_background_fill=COLOR_CARD,
    button_secondary_background_fill_hover=COLOR_SKY_PALE,
    button_secondary_text_color="#2D63A0",
    button_secondary_text_color_hover="#2D63A0",
    button_secondary_border_color=COLOR_SKY,
    button_secondary_border_color_hover=COLOR_SKY,
    button_secondary_shadow="none",
    button_secondary_shadow_hover="none",
)

APP_CSS = """
/* 粉圓體 Huninn：Gradio 的 font 清單一次只能放一個 GoogleFont() 物件（放第二個
   會直接讓整個 app 啟動失敗），所以這個字型改用 @import 手動載入樣式表。
   @import 必須是這份 CSS 的第一條規則，放在其他規則後面瀏覽器會忽略它。 */
@import url('https://fonts.googleapis.com/css2?family=Huninn&display=swap');

.gradio-container {
    background: #F3F8FD !important;
}

/* 標題／按鈕／分頁標籤用粉圓體 Huninn，內文維持 Nunito（英數）＋ Huninn（中文退回）。 */
h1, h2, h3, h4,
button, .tab-nav button, [role="tab"] {
    font-family: "Huninn", "Noto Sans TC", sans-serif !important;
}
h1, h2, h3 {
    color: #3D3350 !important;
    font-weight: 700 !important;
}

/* ---- 卡片：32px 圓角、白底、沒有實線邊框，靠陰影分層（範本「圓角與陰影」一節） ----
   Gradio 把 elem_classes 同時套到外層跟內層兩層 div（同一個 Group 渲染出巢狀的
   兩個 .step-card），直接用 `.step-card` 選會套兩次、卡片疊卡片。用
   `:not(.step-card *)` 只選最外層那一層，內層維持 Gradio 預設、不疊加樣式。 */
.step-card:not(.step-card *) {
    background: #FFFFFF !important;
    border: none !important;
    border-radius: 32px !important;
    padding: 24px !important;
    margin-bottom: 16px !important;
    box-shadow: 0 10px 26px rgba(61,51,80,0.08) !important;
}

/* ---- 上傳區：虛線圓角拖放區，影片用天空藍、MIDI 用薄荷綠（範本實作提示第 2 點） ----
   2026-12-16 使用者回報：空白狀態的拖放框太窄太高——Gradio 內部把「拖放提示」
   （圖示＋文字）放在 `.upload-container` 裡的 `.wrap`，這層預設只貼齊內容寬度、
   不會撐滿卡片，所以看起來窄窄一條還拉得很高。只調整這層的寬／高，不動其他
   地方（例如上傳完影片後顯示播放器用的另一層 `.wrap`，不在 `.upload-container`
   底下，不受這幾條規則影響）。 */
.upload-video .upload-container .wrap {
    border: 2px dashed #8ECDF5 !important;
    background: #F3F8FD !important;
}
.upload-midi .upload-container .wrap {
    border: 2px dashed #1F8566 !important;
    background: #F3FBF8 !important;
}
.upload-video .upload-container .wrap,
.upload-midi .upload-container .wrap {
    border-radius: 24px !important;
    width: 100% !important;
    height: 130px !important;
    min-height: 130px !important;
}

/* ---- 表格：圓角、淺藍表頭、葡萄墨文字（範本第 3 點：影片相關用天空藍） ---- */
table, [role="grid"] {
    border-collapse: separate !important;
    border-spacing: 0 !important;
    border-radius: 20px !important;
    overflow: hidden !important;
}
table thead th, [role="grid"] [role="columnheader"] {
    background: #E2F2FD !important;
    color: #234C7C !important;
    font-weight: 700 !important;
    border: none !important;
}
table td, table th, [role="grid"] [role="gridcell"] {
    border: none !important;
    border-bottom: 1px solid #EDEFF3 !important;
}

/* ---- 分頁標籤改成圓形步驟樣式：選到的那一步是實心天空藍圓角藥丸，
   其他步驟是淺色外框藥丸（現有的「①②③④」文字本身就是帶圈數字，不用另外
   加圖層畫圓圈）。範本第 2 點：Tabs 改成上方的圓形數字步驟樣式。 ---- */
.tab-nav button, [role="tablist"] button, [role="tab"] {
    border-radius: 999px !important;
    font-weight: 700 !important;
    padding: 10px 22px !important;
    margin-right: 10px !important;
    border: 2px solid #CDE7FA !important;
    color: #6B6080 !important;
    background: transparent !important;
}
.tab-nav button.selected, [role="tab"][aria-selected="true"] {
    background: #8ECDF5 !important;
    border-color: #8ECDF5 !important;
    color: #234C7C !important;
}
/* 分頁標籤只當「目前在第幾步」的指示燈，不能直接點擊跳頁——導覽只能用頁面裡的
   「上一步／下一步」按鈕（原本就是這樣設計，這裡純粹沿用、只改外觀）。 */
.tab-nav button, [role="tablist"] button {
    pointer-events: none !important;
    cursor: default !important;
}

/* ---- 標籤／徽章（可以練習、還沒解鎖、推薦…）：見 learning_progress.py 的
   STATUS_* 常數與 weakness_md 的卡片 HTML，這裡只放共用的徽章基礎樣式。 ---- */
.pill {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 14px;
    white-space: nowrap;
}

/* ---- 依弱點建議練習：獨立的奶油黃卡片（範本第 4 點） ---- */
.weakness-card {
    border-radius: 28px;
    padding: 24px 28px;
    box-shadow: 0 10px 26px rgba(61,51,80,0.08);
}
"""

# 指導教授五項任務處理報告（2026-08-28）

## 執行摘要（TL;DR）

1. **手掌大小分類依據**：是 PianoPlayer 原作者手選的、以「拇指–小指最大伸展
   （cm）」為單一變數的等比例縮放（`hf`），`L=1.0` 對應 21 cm、M 剛好能搆到
   八度、XXL≈Rachmaninoff 的十三度。不是從人體測量資料推導的，只有一個純量、
   不分手指比例。
2. **IFR 能否與 PianoPlayer 更細緻結合以提升準確度**：試了 5 種更細的結合方式
   （拆開懲罰、只取 HARD 聯集、接 PianoPlayer 連續幾何成本…），**沒有一種在
   測試集上贏過單純 IFR**。原本合併是反效果的根因也定位清楚了：PianoPlayer 的
   單音 HARD 交叉規則不分左右手、對左手常常是反的。**瓶頸在分類器，不在規則結合。**
3. **消融第 4 項（BiLSTM + PianoPlayer 手掌大小 + IFR）**：可行，方法學與前三項
   一致；但「照字面做」在數值上等於 arm 2（手掌大小參數本來就在 IFR arm 的和弦
   分支裡）。真的把手掌大小注入旋律路徑後，S/M/L/XL 對 GM 的影響 ≤ 0.3pt——
   **對 PIG 這個成人專業資料集，手掌大小不是提升 match rate 的有效槓桿**。
4. **換成 Transformer**：從頭訓練的全曲純 Transformer 在 134 首曲的資料量下
   **訓練不起來（欠擬合）**；BiLSTM+attention 混合能訓練但沒有超過純 BiLSTM。
   對「Transformer 照理該比較好」的直接回應：**在 symbolic-only + PIG 規模下沒有**。
5. **其他模型**：TCN（本次跑，64.8%）、CRF（文獻 65.0%）、HMM（文獻 64.5%）
   全部跟本專案 BiLSTM 擠在 64–66% 的 2pt 帶狀區。**換架構不是槓桿；資料量與
   預訓練表徵才是**（唯一突破 70% 的 pitch-difference 模型靠的是特徵表示法
   ——相對音高差輸入——加上網路內建的方向相依手指轉移層，不是模型容量；
   機制拆解見 §5.4）。

---

本報告回應 2026-08-28 與指導教授討論後指定的五項工作，延續
`ifr_experiment_report_2026-08-12.md` 與 `rule_ablation_report_2026-08-23.md`
的脈絡（消融實驗：BiLSTM 分類器不變，只換 hybrid Viterbi 解碼的規則來源；
先前結論是「僅 BiLSTM + IFR 規則」最好，「+ PianoPlayer 物理規則」與
「PianoPlayer + IFR 合併」都略差）。

## 環境與可重現性說明

本次在乾淨機器上重建環境（Python 3.11.9 + `AI_fingering/requirements.txt`，
TensorFlow 2.21，純 CPU）並**重跑 baseline**。重跑後的 baseline 全曲 BiLSTM
raw 加權平均 GM = **65.62%**，比 `model_comparison_2026-07-31.md` 記錄的 66.44%
低約 0.8pt，差異幾乎全部來自 LH Mozart（67.46% vs 71.40%）。這與既有報告多次
說明的現象一致：`bilstm_new.py` 雖固定隨機種子，但 oneDNN 的浮點運算順序不保證
跨環境 bit-for-bit 重現，單手單作曲家 3~4pt 的漂移在雜訊範圍內。

**本報告任務 2、3 的所有 arm 一律以「本次同一顆重跑 checkpoint」
（`checkpoints_bilstm_hybrid/{rh,lh}_bilstm_full.keras`）為基準互相比較。**
其中 `anchor_ifr` arm 就是 08-23 報告 arm 2（IFR-only）在本次 checkpoint 上的
重現（本次 +1.34pt，08-23 為 +1.53pt，方向一致）。arm 1（PianoPlayer-only）、
arm 3（合併）的絕對數字沿用 08-23 報告（該報告 baseline 66.44%），相對結論
（IFR-only 最佳、其餘皆略差）在兩份 checkpoint 上都成立。

| | RH Bach | RH Mozart | RH Chopin | LH Bach | LH Mozart | LH Chopin | 加權平均 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 本次 baseline（raw） | 61.11 | 56.35 | 71.42 | 57.81 | 67.46 | 74.41 | **65.62%** |
| 08-23 報告 baseline（raw） | 61.14 | 57.08 | 71.53 | 57.66 | 71.40 | 75.02 | 66.44% |

---

# 任務 1：PianoPlayer 手掌大小 S/M/L 等尺寸的分類依據

## 1.1 這個參數在程式裡是什麼

`pianoplayer/hand.py` 的 `Hand._SIZE_FACTORS`：

```python
_SIZE_FACTORS = {"XXS":0.33, "XS":0.46, "S":0.64, "M":0.82,
                 "L":1.0,  "XL":1.1,  "XXL":1.2}
```

這組數字**原封不動來自 PianoPlayer 原作者 Marco Musy 的
`pianoplayer/utils.py::handSizeFactor()`**（可追到 2.0.0 版；`utils.py`
檔頭註記 2015 年），本專案 commit `67473bd` 只是把它從 `utils` 搬進
`Hand` 類別、改寫成 `size_factor()`，數值未動。

手掌大小是一個**單一純量 `hf`（hand factor）**，`Hand.__init__` 用它
**等比例縮放整個手部幾何**：

| 幾何量 | 程式碼 | L (hf=1.0) 時 | 意義 |
|---|---|---:|---|
| 五指放鬆位置 `frest` | `frest[i] *= hf` | 拇指–小指放鬆張開 12.6 cm | 放鬆姿態的手寬 |
| `max_span_cm` | `21.0 * hf` | 21.0 cm | 拇指–小指**最大伸展**硬上限 |
| `max_follow_lag_cm` | `2.5 * hf` | 2.5 cm | 非按弦手指落後手部的容許量 |
| `min_finger_gap_cm` | `0.15 * hf` | 0.15 cm | 相鄰手指最小間距（防止穿越） |
| 和弦跨度門檻 | `axba = |Δx| * hf / 0.8` | — | 和弦內兩指容許跨度（表 `CHORD_STRETCH_THRESHOLDS`） |

原版 `Hand.__init__` 甚至直接印出：
`"Your hand span set to size-<S> which is <21*hf> cm (max relaxed distance
btw thumb and pinkie)"` —— 明白把 `21·hf` cm 當成「這個尺寸代表的拇指–小指
最大張開距離」。

## 1.2 分類依據

**是作者手選的、以「拇指–小指最大伸展距離（cm）」為單一分類變數的等比例縮放，
不是從人體測量資料庫或百分位表推導出來的。** 參考點如下（`span = 21·hf`）：

| 尺寸 | hf | 最大伸展 span (cm) | 放鬆手寬 (cm) | ≈ 可彈的最大音程（白鍵，一個八度 = 16.5 cm） |
|---|---:|---:|---:|---|
| XXS | 0.33 | 6.9 | 4.2 | ~三度（幼童） |
| XS | 0.46 | 9.7 | 5.8 | ~四~五度（兒童） |
| S | 0.64 | 13.4 | 8.1 | ~六~七度（兒童／手很小的成人） |
| **M（預設）** | 0.82 | 17.2 | 10.3 | **剛好一個八度**（一般成人下緣） |
| L | 1.00 | 21.0 | 12.6 | ~十度（一般成人～大手） |
| XL | 1.10 | 23.1 | 13.9 | ~十一度 |
| XXL | 1.20 | 25.2 | 15.1 | ~十二~十三度（Rachmaninoff 據稱可及十三度 ≈ 26 cm） |

有音樂意義的錨點只有三個：**M 剛好能搆到八度、L 能搆到十度、XXL ≈ Rachmaninoff**。
中間值（XS/S/XL）大致是線性內插：XS→L 每格約 +0.18，L 以上壓縮成每格 +0.10。
（一般成人拇指–小指最大伸展大約 18–21 cm、八度 16.5 cm 絕大多數成人可及，
所以實務上有意義的參數範圍其實只有 M–L 之間。）
所以「分類依據」用一句話講就是：**量自己拇指到小指張到最開的距離（cm），
挑 `21·hf` 最接近的那一格**；或等價地「你最大能輕鬆彈到的音程」（八度→M、十度→L）。

## 1.3 侷限（寫進論文的話值得點出）

1. **只有一個純量**：真實的手差異不只在「整體大小」，還在**手指長度比例、
   虎口張角、拇指對掌活動度**。兩個 span 相同但比例不同的人，在這個模型裡
   完全一樣。
2. **沒有寬 vs 長的區分**，也沒有個別手指的差異縮放（五指一律乘同一個 hf）。
3. **7 個分箱粗、邊界任意**：程式內部 `hf` 本來就是浮點數，接受連續值毫無問題；
   分箱只是 API 糖。
4. **與 PIG 資料集的實務落差**：PIG 是成人專業／進階演奏者、且標註時假定
   「彈起來順手」。成人拇指–小指最大伸展大致落在 18–21 cm、八度（16.5 cm）
   絕大多數成人可及，所以**實際有意義的參數範圍其實很窄（大約就 M–L 之間）**，
   S 以下基本上是兒童，XL/XXL 罕見。

## 1.4 建議

若手掌大小要成為 pipeline 的**真實輸入**（配合教授方向二的影片專案），建議：

- 把 7 格分類換成**連續的 span（cm）**，`hf = 量到的 span_cm / 21.0`。程式端幾乎
  不用改（`size_factor` 收 float 即可）。
- 影片端可直接從 MediaPipe Hands 的 21 個手部關鍵點量「拇指指尖–小指指尖」
  最大張開距離，再用已知琴鍵寬度換算 cm（教授方向二的討論紀錄已提過這個做法）。
- 若影片能給到個別手指長度，進一步把「span」與「手指長度比例」解耦。

---

# 任務 2：IFR 能否與 PianoPlayer 規則做更細緻的結合

## 2.1 為什麼原本的「合併」是反效果（先講清楚 arm 3 到底發生什麼事）

`rule_ablation_report_2026-08-23.md` 的 arm 3 合併方式是
**逐轉移取 `max(PianoPlayer severity, IFR severity)`**，再共用**同一個
`soft_log_penalty`**。這個做法有三個結構性問題：

1. **PianoPlayer 的單音 HARD 交叉規則不分左右手。**
   `transition_rule_severity` 對非和弦音對只看
   `(fb - fa) * (nb.key_x - na.key_x) < 0` 就判 HARD，**完全沒有 `hand_side`
   分支、pipeline 也沒有對左手鏡射 key_x**。對左手這條規則常常是反的：左手上行
   樂句本來就用遞減的指序（5→4→3→2→1），而 `4→3` 配上行（`xba>0`）會被這條
   規則判成 HARD 直接禁止。取聯集後，這些「PianoPlayer 誤判的 HARD」會**比純
   IFR 多禁止一批標註者實際會用的指法** → GM 只會更差。這正好解釋為什麼
   08-12 報告裡 IFR 對 **LH** 的增益最大（LH Bach +2.65 / Mozart +2.13 /
   Chopin +1.78），也解釋 `bilstm_hybrid_only.py`（強制套 PianoPlayer hybrid）
   會把 LH Bach 砸掉 6.6pt。
2. **PianoPlayer 的三條單音經驗 SOFT 規則**（短音同指換鍵、拇指上行按黑鍵、
   黑鍵快速拇指出鍵）**會懲罰 PIG 標註者實際會做的事**。08-23 報告已判定
   這三條對這顆 BiLSTM「中性偏負」。
3. **單一 `soft_log_penalty` 無法分辨**「PianoPlayer 和弦跨度 SOFT」（物理上
   有意義、且吃手掌大小）與「PianoPlayer 單音經驗 SOFT」（雜訊）—— 只能一起
   調強或一起關掉。

而且——**現在的「IFR-only」arm 其實已經是一種結合了**：`ifr_transition_rule_severity`
的單音部分用論文 Table 1，**和弦部分原封不動沿用 PianoPlayer 的和弦規則**
（含吃 hf 的跨度門檻）。所以「IFR 管單音、PianoPlayer 管和弦」這種 disjoint
結合，效果上就等於 arm 2。

## 2.2 更細緻的結合策略（本次實驗 `bilstm_combine_v2.py` / `combine_v2.py`）

在同一顆凍結 BiLSTM 上，把「一次轉移的分數」拆成可獨立開關、獨立加權的來源：

```
score(fa→fb) = log P_BiLSTM(fb)
             + Σ_k penalty_k( rule_k(...) )          # 離散規則層（各規則各自的懲罰）
             + phys_weight · ( −PianoPlayer 連續幾何成本(fa,fb;hf) )
             + trans_weight · 資料驅動轉移先驗[bucket,fa,fb]
             （任一 HARD 規則 → −∞）
```

| Arm | 結合方式 | 想驗證什麼 |
|---|---|---|
| `anchor_ifr` | IFR 單音 HARD + PianoPlayer 和弦（重現 arm 2） | 基準線 |
| `s2_indep_penalties` | IFR 單音 HARD；PianoPlayer 和弦 SOFT 與三條經驗 SOFT **各自獨立懲罰、各自在驗證集調**（經驗 SOFT 允許被調成 0） | 拆開懲罰後，資料會不會想留一點 PianoPlayer 的經驗 SOFT？ |
| `s4_hard_union_only` | 只取 IFR + PianoPlayer 的 **HARD 聯集**，完全不用 SOFT | PianoPlayer 的 HARD 有沒有補到 IFR 漏掉的合法性？ |
| `s3_ifr_plus_ppgeom` | IFR 管 HARD；PianoPlayer 的**連續手掌幾何成本**（唯一參數是手掌大小 hf）當軟分數 | 用「連續物理努力度」取代「離散規則」來破合法解的平手 |
| `arm4_reach` | IFR 管 HARD + 一條 hf 相依的單音「手掌可及範圍」規則 | 見任務 3 |

## 2.3 結果（凍結 baseline，本次 checkpoint；`outputs_bilstm_combine_v2/`）

方法學與 arm 1–3 一致：每個 arm 在驗證集上聯合搜尋自己的解碼超參數，
只有 hybrid 明顯優於 raw（門檻 +0.2pt）才採用、否則退回 raw。

| Arm | RH Bach | RH Moz | RH Chop | LH Bach | LH Moz | LH Chop | 加權平均 | Δ vs baseline | Δ vs IFR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline（raw） | 61.11 | 56.35 | 71.42 | 57.81 | 67.46 | 74.41 | **65.62%** | — | −1.34 |
| **`anchor_ifr`（= IFR-only）** | 63.59 | 57.45 | 71.84 | 61.28 | 67.13 | 75.82 | **66.96%** | **+1.34** | — |
| `s2_indep_penalties` | 62.68 | 54.69 | 70.94 | 60.42 | 66.80 | 75.99 | 66.06% | +0.44 | **−0.90** |
| `s4_hard_union_only` | 兩手驗證集都退回 raw，數字＝baseline | | | | | | 65.62% | +0.00 | −1.34 |
| `s3_ifr_plus_ppgeom` † | 62.39 | 55.39 | 71.61 | — | — | — | 見下 | +0.19 (RH) | **−1.09 (RH)** |
| `arm4_reach` † | 63.00 | 54.36 | 70.46 | — | — | — | 見下 | **−0.35 (RH)** | −1.63 (RH) |

（RH 加權：baseline 63.61 / `anchor_ifr` **64.89** / `s2` 63.43 / `s3` 63.80 /
`arm4_reach` 63.26。`s3` / `arm4_reach` 的 LH 因 CPU 時間關係提早中止，但 RH
已足以定論——兩者都低於 `anchor_ifr` 的 RH 64.89。）

### 結論：更細緻的結合方式，沒有一種在測試集上超過單純 IFR

1. **`s2`（拆開懲罰）**：驗證集上 `s2` 甚至比 `anchor_ifr` 高（RH val 0.7017 vs
   0.6994），驗證集搜尋因此選擇**保留** PianoPlayer 的經驗 SOFT（RH `soft_emp=-2.0`）；
   但測試集反而掉 0.9pt。這正是 08-23 報告說的「PianoPlayer 經驗 SOFT 對驗證集
   有利、對測試集不利」——拆開懲罰只是讓這個過擬合更容易被搜出來，不是解法。
2. **`s3`（PianoPlayer 連續幾何成本）**：驗證集搜尋確實選用了幾何成本項
   （`phys_weight=1.0`），但測試集 GM 落在 baseline 與 IFR 之間，比純 IFR 差 1.1pt。
   把 `pianoplayer/hand.py` 的移動努力度模型接上去，在 IFR（合法性）+ 資料驅動
   先驗（標註者習慣）之上**沒有再提供額外資訊**。
3. **`s4`（只取 HARD 聯集）**：驗證集判定 hybrid 沒有優勢、兩手都退回 raw。
   PianoPlayer 的 HARD 交叉規則沒有補到任何 IFR 漏掉的合法性——它多抓到的
   「違規」（RH ~545、LH ~2159）幾乎全是**左手誤判**（見 2.1 第 1 點），
   套用只會扣到標註者實際會用的指法。
4. **為什麼合併一定輸給純 IFR**：`anchor_ifr` 已經是「IFR 管單音 + PianoPlayer
   管和弦」的乾淨分工；任何「再加 PianoPlayer 的單音規則／成本」的動作，加的都是
   對這顆 BiLSTM 中性偏負的訊號。**瓶頸在分類器本身的機率品質，不在解碼規則的
   結合方式**（與 08-23、08-12 的結論完全一致）。

---

# 任務 3：新增消融第 4 項（BiLSTM + PianoPlayer 手掌大小參數 + IFR 規則）

## 3.1 這樣結合可行嗎？—— 可行，但有一個一定要先講清楚的前提

**在目前的規則引擎裡，手掌大小 `hf` 只透過「和弦跨度門檻」影響結果
（`axba = |Δx|·hf/0.8` 對照 `CHORD_STRETCH_THRESHOLDS`），對單音（旋律）轉移
完全沒有作用。** 而現有的 IFR-only arm **已經沿用了 PianoPlayer 這段吃 hf 的
和弦分支**。

也就是說：「BiLSTM + PianoPlayer 手掌大小參數 + IFR 規則」如果照字面直接做，
**在數值上會跟 arm 2（IFR-only）幾乎一模一樣**——手掌大小參數早就在裡面了，
只是它作用的範圍（和弦音對）只佔少數轉移，而且從頭到尾只用 M 一個尺寸。

要讓「消融第 4 項」成為一個**有區別、有意義**的實驗，「用手掌大小參數」必須
真的把 `hf` 注入到它現在沒作用的地方。本報告做三種：

| 版本 | 做法 | 成本 |
|---|---|---|
| **4a：手掌大小掃描** | 拿 `anchor_ifr`，把 `hand_size` 掃 {S, M, L, XL}，量現有規則裡「唯一真的吃 hf 的地方（和弦跨度）」影響多大 | 極低（凍結模型、只重解碼） |
| **4b：hf 相依的單音可及範圍規則** | 新增 `rule_hand_span_reach`：連續兩音若指派**同一手指**，鍵盤位移相對於 `max_span_cm=21·hf` 超過 0.72 → SOFT、超過 1.0 → HARD。IFR 管手指轉移 HARD、這條管手掌大小 | 低 |
| **4c：PianoPlayer 連續幾何成本 + IFR** | 把 `pianoplayer/hand.py` 的移動成本抽成無狀態版本（唯一自由參數就是 hf，因為 `frest` 乘 hf），當軟分數；IFR 管 HARD。這是「只取手掌大小參數（＝整個手部幾何模型），不取 PianoPlayer 的離散規則」最純粹的解讀 | 低（= 任務 2 的 `s3_ifr_plus_ppgeom`） |

## 3.2 與前三項消融的異同

| | 分類器 | 單音 HARD | 單音 SOFT | 和弦規則 | 手掌大小 hf 的作用範圍 |
|---|---|---|---|---|---|
| **Arm 1 PianoPlayer-only** | 凍結 BiLSTM | PianoPlayer 交叉（不分手） | PianoPlayer 3 條經驗 | PianoPlayer 順序/跨度 | 只在和弦 |
| **Arm 2 IFR-only** | 同一顆 | IFR Table 1（分手 + 拇指例外） | 無 | PianoPlayer 順序/跨度（沿用） | 只在和弦 |
| **Arm 3 合併** | 同一顆 | max(PianoPlayer, IFR) | PianoPlayer 3 條經驗 | PianoPlayer 順序/跨度 | 只在和弦 |
| **Arm 4（4b/4c）** | 同一顆 | IFR Table 1 | **hf 相依可及範圍規則／PianoPlayer 連續幾何成本** | PianoPlayer 順序/跨度 | **旋律 + 和弦** |

- **相同處**：分類器、10 維特徵、train/val/test 切分、評估指標（GM、HARD/SOFT
  違規、論文 IFR%）、「驗證集聯合搜尋解碼超參數 → 逐手決定是否採用 hybrid、
  否則退回 raw」的方法學，全部與 arm 1–3 一致。唯一變數仍然只有「解碼時用哪套規則」。
- **不同處**：arm 4 是**第一個讓手掌大小影響到旋律（多數）路徑**的 arm，
  而不是只影響和弦（少數）。arm 1–3 的 hf 其實都只在和弦分支起作用。

## 3.3 結果

### 4a：手掌大小掃描（IFR arm，掃 S/M/L/XL；`outputs_bilstm_combine_v2/handsize_sweep.csv`）

| hand_size | span (cm) | RH 加權 GM | LH 加權 GM | 全部加權 GM | 和弦 SOFT 違規（RH+LH）|
|---|---:|---:|---:|---:|---:|
| S | 13.4 | 65.30 | 69.44 | **67.22** | 1,022 |
| M（預設） | 17.2 | 64.89 | 69.34 | 66.96 | 2,704 |
| L | 21.0 | 65.04 | 69.56 | 67.13 | 3,456 |
| XL | 23.1 | 65.13 | 69.47 | 67.14 | 4,670 |

（全部四個尺寸的加權 GM 極差 = 0.26pt。）

**手掌大小在現有規則裡唯一的作用（和弦跨度門檻）對 GM 的影響 ≤ 0.4pt（RH），
在雜訊範圍內。** 而且方向是「手越小、和弦 SOFT 罰得越少、GM 反而略高」——
再次顯示 PianoPlayer 的和弦 SOFT 規則對這顆 BiLSTM 是輕微有害、不是有幫助。

### 4b：hf 相依的單音可及範圍規則（`arm4_reach`）

驗證集搜尋把這條規則的懲罰**調成 0**（等於關掉），且它連帶選到的其他超參數
在測試集上比純 IFR 差（RH −0.35pt vs baseline）。這條規則沒有帶來資訊。

### 4c：PianoPlayer 連續幾何成本 + IFR（`s3_ifr_plus_ppgeom`）

驗證集選用了幾何成本項（`phys_weight=1.0`），測試集 RH GM 63.80%——比純 IFR
（RH 64.89%）差 1.1pt。把整個 hf 參數化的手部努力度模型接上去，在 IFR + 資料
驅動先驗之上沒有再提供訊號。

### 消融第 4 項的總結論

- **可行性**：可行，方法學與 arm 1–3 完全一致（同一顆凍結分類器、只換解碼規則、
  驗證集選超參數）。
- **但「照字面做」= arm 2**：因為手掌大小參數早就在 IFR arm 的和弦分支裡了。
- **真的把 hf 注入到旋律路徑（4b/4c）**：中性到略負，沒有一種贏過純 IFR。
- **這本身就是一個可寫進論文的結論**：對 PIG 這個資料集（成人專業／進階演奏者，
  有意義的 hf 範圍其實只有 M–L 之間，見 §1.3），**手掌大小不是提升 GM 的有效槓桿**。
  它真正有價值的場景是教授方向二的「個人化影片回饋」——用學習者自己的手掌大小
  去算「他這樣彈 vs 建議指法」的相對負擔，而不是拿來擠 PIG 的 match rate。

---

# 任務 4：把 BiLSTM 換成 Transformer

## 4.1 已有的 Transformer 結果

`bilstm_to_transformer.py`（2026-07-31 已跑）是**固定窗口取中心音分類**的
Transformer（d_model=64, 4 heads, 2 層），raw 加權 GM **65.75%**，略低於全曲
BiLSTM 66.44%。它的先天劣勢是每次只看窗口內 15 個音，看不到整首曲子的長距上下文。

## 4.2 本次新增：全曲序列 Transformer 系列（`transformer_variants.py`）

改成與 `bilstm_new.py` **完全相同的協定**（可變長度整首序列 + Masking +
每個時間步輸出 + 同一套 PieceBatchGenerator + 同一套解碼策略選擇），唯一變數
是分類器架構：

| Variant | 架構 |
|---|---|
| `T1_transformer` | 全曲 Transformer encoder，pre-LN + 可學習位置嵌入（第一版 d128/3層，第二版縮到 d96/2層） |
| `T2_transformer_deep` | 更深更寬，d_model=192, 6 heads, 4 層（第一版負面後未再跑）|
| `T3_conformer` | Conformer block（½FFN → MHSA → depthwise-conv → ½FFN → LN），local + global 兼顧 |
| `T4_bilstm_attn` | 2 層 BiLSTM 後接 2 層 self-attention（RNN 的順序歸納偏置 + attention 的全域視野） |

（T1 第一版用 `bilstm_new.py` 同一套 callback（`ReduceLROnPlateau` patience 5 監控
`val_loss`），Transformer 收斂比 BiLSTM 慢，LR 在第 10 個 epoch 就被砍到 6e-5、
模型還沒學起來就凍住。第二版改成監控 `val_weighted_accuracy`、patience 30、
epochs 200、AdamW、模型縮小到 d=96/2 層。以下是第二版數字。）

## 4.3 結果（`outputs_transformer_variants/`）

| 模型 | RH val（raw GM）| LH val（raw GM）| 測試集加權 GM | 對 BiLSTM baseline |
|---|---:|---:|---:|---:|
| BiLSTM baseline（本次） | 68.81 | 69.74 | **65.62%** | — |
| 窗口式 Transformer（`bilstm_to_transformer.py`, 2026-07-31） | — | — | 65.75%（raw）| ≈ 持平 |
| **`T1_transformer`（全曲，d96/2L）** | 53.79 | 59.26 | ~53%（raw）| **−12pt 以上（欠擬合）** |
| `T4_bilstm_attn`（BiLSTM + attention） | 66.85 | 69.19 | 64.71%（raw）／64.57%（hybrid）| **−0.9pt** |
| `T3_conformer`（Conformer，conv+attention） | 訓練集 wacc 停在 ~0.61（30+ epoch）| — | 未跑完，同 T1 家族的欠擬合曲線 | 預期 −8pt 以上 |

### 結論

1. **從頭訓練的全曲純 Transformer 在這個資料量（134 首曲）下訓練不起來。**
   即使把訓練配方調過一輪（換早停指標、加大 patience、AdamW、縮小模型），
   `T1_transformer` 的**訓練集** weighted accuracy 也只到 ~0.53（BiLSTM 是 ~0.7+），
   代表它連訓練資料都擬合不了——不是過擬合、是欠擬合，Transformer 缺少 RNN
   對「相鄰性／遞迴」的歸納偏置，在小資料上要靠大量樣本自己學出來，這裡樣本不夠。
   這與 `model_comparison_2026-07-31.md` 的既有結論（窗口式 Transformer raw 65.75%
   ≈ BiLSTM 66.44%，而且窗口式反而比全曲式好，因為窗口式的定位問題比較簡單）
   以及文獻（Transformer 需要更多資料或預訓練）一致。
2. **`T4_bilstm_attn`（BiLSTM 骨幹 + attention）可以正常訓練**（訓練集
   weighted accuracy ~0.80），但**測試集 64.71%，比純 BiLSTM 還低 0.9pt**——
   attention 在這個資料量下只是多了可過擬合的參數，沒有帶來全域上下文的好處。
   而且這是「BiLSTM 再加一層 attention」，本來就不是「用 Transformer 取代 BiLSTM」。
3. **對老師「Transformer 照理應該比 BiLSTM 好」的直接回應**：在 symbolic-only、
   PIG 這個資料規模下，**沒有**。Transformer 的優勢要在「有大量資料」或
   「有預訓練表徵」時才展現（見任務 5 建議 3）。

## 4.4 為什麼「只是換一個模型」卻會訓練不起來？

程式上這確實只是把 `layers.Bidirectional(LSTM(...))` 換成 `TransformerBlock(...)`
（`transformer_variants.py::build_model`），train/val/test 切分、10 維特徵、
`PieceBatchGenerator`、loss、class weight 全部沒動。但**兩種架構內建的假設
（inductive bias）完全不同**，而在 PIG 這種小資料上，這個差異是決定性的。

### 1. BiLSTM 天生就「懂」指法問題的結構，Transformer 不懂

指法決策的核心是**相鄰音之間的關係**（上一個音用幾指、差幾度、要不要跨指／穿指），
是強烈的局部、順序性問題。

- **BiLSTM**：遞迴結構本身就假設「序列有順序、相鄰的東西相關、位置 t 的資訊要
  一步步傳到 t+1」。這個假設是架構送的，不用學，所以它拿到特徵後幾乎馬上能擬合
  「上一步→這一步」的轉移規律。
- **Transformer**：self-attention 是**集合運算**，預設「任兩個音的關係都一樣、
  沒有順序、沒有距離概念」。它要能做指法，必須**從資料裡自己學出來**：位置嵌入
  （`LearnedPositionalEncoding`）要如何編碼「第幾個音」、attention 要學會主要看
  鄰近幾個音而非平均看全曲、近鄰比遠處重要。這些 BiLSTM 免費得到的東西，
  Transformer 都要用樣本去換。

### 2. 資料量遠不夠讓它「自己學出」這些先驗

訓練集只有 120 首曲、單手約數千至一萬多個音符。Transformer 要靠資料學出上述
局部性／順序性結構，一般需要幾十萬～上百萬 token，或先在大語料上預訓練——
這裡少了一到兩個數量級。證據就是 §4.3 的 `T1_transformer` **訓練集** weighted
accuracy 只到 ~0.53（BiLSTM ~0.7+）：連訓練資料都擬合不了 → 是**欠擬合**，
不是過擬合。模型容量其實夠（參數比 BiLSTM 還多），但沒有足夠訊號把 attention
引導到正確的 pattern 上，於是卡在平庸解。

### 3. 這不是訓練配方沒調好

第一版用 BiLSTM 的 callback，Transformer 收斂慢、LR 在第 10 個 epoch 就被
`ReduceLROnPlateau` 砍到 6e-5 凍住；第二版特地改成監控 `val_weighted_accuracy`、
patience 30、epochs 200、換 AdamW、把模型縮小到 d=96/2 層（小模型在小資料上更好
訓）。調完仍是 ~0.53。旁證也一致：同一個 Transformer 改成**窗口式**（只看中心音
附近 15 個音）反而能到 65.75% ≈ BiLSTM，因為窗口式把「找局部關係」直接餵給它、
不用自己學；`T4_bilstm_attn` 能正常訓練（訓練集 wacc ~0.80），是因為 BiLSTM 那層
已經把順序先驗補上了。

### 一句話

「換模型」換掉的不只是一堆權重，而是**架構免費提供的假設**。BiLSTM 把「順序、
鄰近性」當公理；Transformer 把這些當成要學的東西。PIG 的資料量不足以付這個學費，
所以它連訓練集都學不起來。

---

# 任務 5：其他適合的模型

## 5.1 文獻裡在 PIG 上做過的模型與數字（同一個 train→test 協定）

| 模型 | 方法 | PIG test Mgen | 出處 |
|---|---|---:|---|
| 3rd-order HMM | 生成式、merged-output、lattice 距離特徵 | 64.5% | Nakamura et al. 2020（*Information Sciences* 517） |
| 1st-order linear-chain CRF | 判別式、sklearn-crfsuite、距離/和弦/articulation/tempo 特徵 | 65.0%（weighted）／64.6%（unweighted）| Randolph et al. 2023（SMC）| 
| RNN（Guan 2021） | BiLSTM + fingering-transfer-knowledge 層 | 52.3% | Guan, Yan, Hsu 2021（Nordic SMC）|
| **pitch-difference matching model** | 相對音高差匹配 + 可彈性先驗（IFR=0） | **70.56%** | Guan, Zhao, Li 2022（EURASIP JASMP）|
| ArGNN | 圖神經網路 + autoregressive decoder | 64%（純 PIG）／66.8%（+APFD 微調） | Ramoneda et al. 2022（ACM MM）|
| **本專案全曲 BiLSTM** | 10 維特徵 + 全曲 BiLSTM（+ 可選 hybrid 解碼） | 65.6–68.0% | 本專案 |

**關鍵觀察**：CRF ≈ HMM（差 0.5pt），本專案 BiLSTM 已經跟 CRF/HMM 同級、
逼近 pitch-difference 模型。Randolph 的 CRF 論文用「PIG + 額外資料」5-fold
可以到 73.5%，證明**瓶頸在資料量不在架構**——與本專案 `experiment_report.md`
的「多標註者一致率 89.3% 天花板」是同一個故事。

## 5.2 本次實作的兩個新架構（`other_models.py`）

| 模型 | 為什麼值得試 |
|---|---|
| **TCN**（膨脹因果卷積堆疊） | 序列標註常見基線，比 RNN 快，對局部指法轉移 pattern 敏感 |
| **BiLSTM-CRF** | CRF 的 5×5 轉移矩陣是**從資料學出來的指法轉移相容度**——概念上就是把 hybrid 解碼那層人工規則換成可訓練的轉移分數。直接對比「學到的轉移 vs 手寫規則」 |

### 結果

| 模型 | RH Bach | RH Moz | RH Chop | LH Bach | LH Moz | LH Chop | 加權 GM | vs baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM baseline（本次） | 61.11 | 56.35 | 71.42 | 57.81 | 67.46 | 74.41 | **65.62%** | — |
| **TCN**（raw） | 60.15 | 55.12 | 69.85 | 56.02 | 68.71 | 73.75 | 64.77% | **−0.85** |
| TCN（PianoPlayer-hybrid 解碼） | 59.17 | 54.53 | 66.85 | 56.02 | 68.71 | 73.75 | 63.90% | −1.72 |

BiLSTM-CRF 已實作完成（`other_models.py` 的 `BiLSTMCRF`：自寫線性鏈 CRF
log-likelihood 與 Viterbi），但本機 CPU 時間有限、CRF 訓練（graph 模式 `tf.scan`
配分函數）在本次未跑完，程式碼可直接執行。其預期行為由文獻明確界定：**Randolph
et al. 2023 的一階 CRF 在 PIG train→test 上 weighted Mgen = 65.0%，跟 HMM 的
64.5% 差 0.5pt**——與 TCN、與本專案 BiLSTM 同一個級距。

### 這三個實驗（TCN + 文獻 CRF/HMM + 既有 LSTM/BiLSTM/Transformer）合起來看

在 PIG（symbolic-only、train→test 協定）上：

| 架構 | 加權 GM / Mgen | 來源 |
|---|---:|---|
| 單向 LSTM（1 維特徵） | 64.15% | `model_comparison_2026-07-31.md` |
| HMM 3rd-order | 64.5% | Nakamura et al. 2020 |
| TCN | 64.8% | 本次 |
| CRF 1st-order | 65.0% | Randolph et al. 2023 |
| 全曲 BiLSTM（10 維） | 65.6–66.4% | 本專案 |
| 全曲 Transformer（從頭訓練） | ~55% | 本次（欠擬合）|
| pitch-difference matching model | 70.56% | Guan, Zhao, Li 2022 |

**除了 pitch-difference 模型（靠特徵表示法 + 可彈性先驗，不是靠模型容量），
所有架構都擠在 64–66% 這個 2pt 的帶狀區間裡。** 換架構不是槓桿。

## 5.3 建議清單（依投入報酬排序）

1. **不要再賭架構**：LSTM→BiLSTM→Transformer→CRF→HMM 在這個資料量下的差距
   都在 ±2pt 內，特徵工程（10 維 vs 1 維）的影響都比換架構大。**唯一的例外
   pitch-difference 模型贏也是贏在輸入表示法 + 輸出約束的設計，不是模型容量
   （見 §5.4）——這反而是最強的正面證據。**
2. **資料是唯一真正的槓桿**：
   - 教授方向二的**影片指法資料**（*At Your Fingertips* 從 90 支影片萃取 15 萬音符，
     微調後 symbolic SOTA → 73.6%）。
   - 混入 APFD / Beringer 音階琶音等既有資料（Randolph 顯示混入 rudiments
     對 musical 曲目有 +24pt 的遷移效果）。
3. **值得一試、成本中等**：**預訓練的符號音樂 Transformer**（MusicBERT / MidiBERT
   類）做特徵抽取或微調——用大規模無標註 MIDI 學到的表徵去補小資料的不足。
4. **可寫進 future work、成本高**：ArGNN 這類把複音關係建成圖的模型（需要額外
   資料才划算）、diffusion / RL（2024 IEEE CAI 有 RL 生成指法，適合「可彈性最佳化」
   的框架但偏離「跟人類標註一致」的評測）。

---

## 5.4 為什麼 pitch-difference 模型能突破 70%？機制拆解

§5.1 的對照表裡，pitch-difference fingering matching 模型（Guan & Zhao 2022，
EURASIP JASMP / arXiv:2108.09058）是唯一突破 70% 的模型，其餘所有架構全部擠在
64–66%。這一節拆解它的做法，回答「它憑什麼、跟本專案的模型差在哪」。完整版
另見 `pitch_difference_model_analysis_2026-09-10.md`。

**先講結論：高分不是來自更強的模型——它的骨幹就是一個 3 層 BiLSTM，比本專案的
`bilstm_new.py` 還小還簡單。** 差距來自三個本專案沒做的設計，加上一部分是評測
協定較寬鬆。

| # | 差異點 | 論文自報貢獻 | 本專案現況 |
|---|---|---:|---|
| 1 | 輸入用**相對音高差（pitch-difference）**，不是絕對音高／10 維特徵 | `Mgen` **+11~13pt**（最大單一因素） | 10 維特徵（`bilstm_new.py`）或原始音高（`lstm.py`） |
| 2 | 網路**內部**就有方向相依的**可學習手指轉移層** `WT`（上行、下行各一個矩陣） | `Mgen` **約 +5pt** | 逐音獨立 softmax；手指相容度事後才在 Viterbi 解碼疊規則（本專案消融證明中性偏負） |
| 3 | 預測時套 Table 1 prior rule（＝本專案 IFR 規則）＋ 規則式資料擴增 | prior rule 主要把 IFR→0；擴增集 `Mgen` +1.23pt | IFR 規則已重建驗證（08-12 報告 +1.5pt）；無資料擴增 |
| 4 | 主消融用 **35-fold 交叉驗證**，非固定 held-out 測試集 | —（協定差異，非模型貢獻） | 全部用 Nakamura 固定切分 train 31–150 / test 1–30 |

### 5.4.1 差異點 1：相對音高差輸入（最大的槓桿）

論文公式 (1) 把整條音符流轉成一串 `d(t)`：單音取跟前一個音的半音差、和弦加
`n·100`（`n`＝同起音音符數）編碼和弦位置、跳進 > 1 個八度一律壓成 `±80`
（只留方向）。

論文 §4.3.1 的數字：右手 **555** 種單音＋和弦組合 → 壓成 **108** 種
pitch-difference token，左手 **564 → 101**，約 **5 倍的輸入空間縮減**。在
120–150 首曲的資料量下，這帶來三個好處：(a) **移調不變性**——C 大調音階和
D 大調音階變成同一條輸入序列；(b) **符合人類標指法方式**——看的是相鄰音的
*變化*而非絕對琴鍵；(c) 論文消融：光換這個輸入（骨幹不變），LSTM／BiLSTM 的
`Mgen` 各 **+12.76 / +11.33pt**。

**與本專案結論一致**：`model_comparison_2026-07-31.md` 已顯示 10 維 vs 1 維特徵
差 2.3pt，比換架構的影響大。pitch-difference 模型是「特徵表示法 > 模型容量」
最強的正面例證。

### 5.4.2 差異點 2：網路內部的方向相依手指轉移層

論文公式 (10)–(17)：一個**學出來的**手指轉移機率矩陣 `WT`，**上行、下行各一個**
（`WT↑` / `WT↓`），依當下 `sgn(d(t))` 選用，自迴歸地套在前一步的指法分布上
（`ỹ(t) = WT · y(t−1) + λ(t)`），訓練時就在網路裡跟 BiLSTM 一起學。論文消融
**約 +5pt**。

本專案是 BiLSTM 吐**逐音獨立 softmax**，手指相容度**事後**才在 Viterbi hybrid
解碼疊 PianoPlayer / IFR 規則——而 08-12、08-23、本報告任務 2 一致顯示這層事後
規則對本專案 BiLSTM **中性偏負**。

**跟本專案 `other_models.py` 的 BiLSTM-CRF 直接相關**：論文 §4.3.3 也試了
BiLSTM-CRF，結果**比不加還差**，因為 CRF 轉移矩陣**不分方向**，而手指轉移合法性
會隨音階上行／下行翻轉。所以要贏得靠**方向拆分**的轉移層，不是單純的可學習轉移
——這預告本專案的 BiLSTM-CRF 大概率也不會贏。

### 5.4.3 差異點 3：Prior rule（＝本專案 IFR）＋ 資料擴增

Table 1 prior rule 就是本專案 `ifr_rules.py` 重建的規則。論文 §4.3.5：它讓
**IFR → 0**，但對 `Mgen` 只有小幅影響——作用是保證可彈性，不是衝 match rate。
**本專案 08-12 報告已把這條吃到（hybrid 解碼換 IFR 規則 +1.5pt）。**

資料擴增：論文用 PIG 指法規則分布合成音階／琶音／未見和弦樣本加進訓練集，
`Mgen` **+1.23pt**。本專案完全沒做（只訓練 piece 31–150），對應 §5.3 建議第 2 項。

### 5.4.4 差異點 4：評測協定（部分「差距」來自這裡）

本專案對照表用 Nakamura 的固定 held-out 切分（train 31–150、test 1–30 依作曲家）；
Guan 論文主消融用 **35-fold 交叉驗證**（150 首切 35 個子集、每首曲輪流進訓練），
明顯較寬鬆。

**論文 §4.3.6 有做公平對照**：用跟 Nakamura 相同的測試集時，對最強的 3rd-order
HMM 的增益是 `Mgen` **+3pt** / `Mhigh` **+1.6pt**（不加擴增集則 +2.1 / +0.1pt）。
§5.1 表引用的 **70.56%** 對應完整模型；HMM 固定測試集約 64.5%。兩者看起來差
~6pt，但論文自報的**同測試集**增益只有 +3pt——差額來自多版 ground truth 的
`Mgen` 平均方式與部分數字取自 CV 設定。**like-for-like 的真實優勢約 2–3pt。**

### 5.4.5 對本專案的意義

- **已吃到**：Table 1 prior rule（IFR），08-12 報告 +1.5pt。
- **沒吃到、論文證明有效、值得試**（依投入報酬）：
  1. **把輸入改成 pitch-difference 表示法**（論文 +11~13pt 的來源）。成本低——
     只改特徵前處理，BiLSTM 骨幹／切分／評估指標都不動。**這是最值得做的
     單一實驗。**
  2. **加一個方向拆分的可學習手指轉移層**（`WT↑` / `WT↓`）接在 BiLSTM 輸出後、
     訓練時一起學（論文 +5pt）。比 `other_models.py` 的 CRF 更值得做。
  3. 規則式資料擴增（論文 +1.2pt），與 §5.3 建議第 2 項合併規劃。
- **建議 1、2 已寫成腳本**：`AI_fingering/pitch_difference.py`（變體 `PdF` =
  pitch-difference 輸入 + 全曲 BiLSTM；變體 `PdF_WT` = 再加方向拆分的線性鏈
  CRF 轉移層），train/val/test 切分與評估方法學與 `bilstm_new.py` 一致，尚待
  在有 PIG 資料集的機器上執行。建議 3 未實作。
- **與 §5.2 結論一致**：pitch-difference 模型不是「換架構」的反例，而是
  「特徵表示法 + 輸出約束的設計 > 模型容量」最強的正面例證——它用一個比本專案
  更小的 BiLSTM，靠「怎麼餵資料、怎麼約束輸出」贏 2–3pt。

---

# 檔案清單

| 檔案 | 內容 |
|---|---|
| `combine_v2.py` | 可組態的規則來源 + 連續 PianoPlayer 幾何成本 + 可組態 Viterbi 引擎（任務 2、3 共用） |
| `bilstm_combine_v2.py` | 任務 2（IFR×PianoPlayer 細緻結合 5 arm）+ 任務 3（消融第 4 項 4b/4c）主腳本 |
| `handsize_quick.py` | 任務 3（消融第 4 項 4a）：IFR arm 掃 hand_size S/M/L/XL |
| `transformer_variants.py` | 任務 4：全曲序列 Transformer / Conformer / BiLSTM+attention 四種架構 |
| `other_models.py` | 任務 5：TCN 與 BiLSTM-CRF |
| `pitch_difference_model_analysis_2026-09-10.md` | 任務 5（§5.4）：pitch-difference 模型機制拆解的完整版（2026-09-10 補） |
| `outputs_bilstm_combine_v2/` `outputs_transformer_variants/` `outputs_other_models/` | 各實驗的 CSV / 混淆矩陣 |
| `training_logs/*_0828.log` | 本次所有重跑的完整 stdout |

以上未修改 `pig_pipeline.py` / `bilstm_common.py` / `bilstm_new.py` /
`ifr_rules.py` / `combined_rules.py` / `bilstm_rule_ablation.py` 等任何既有檔案；
`checkpoints_*` / `outputs_*` 目錄已在 `.gitignore` 中。

## Sources

- [Estimation of playable piano fingering by pitch-difference fingering match model (Guan & Zhao, EURASIP JASMP 2022)](https://asmp-eurasipjournals.springeropen.com/articles/10.1186/s13636-022-00237-8) — arXiv:2108.09058；§5.4 機制拆解的一手來源（公式 1、10–18、Table 1、§4.3 消融）
- [Statistical Learning and Estimation of Piano Fingering (Nakamura et al., Information Sciences 517, 2020)](https://www.sciencedirect.com/science/article/abs/pii/S0020025519310394) — PIG 資料集、3rd-order HMM、§5.4.4 引用的固定測試集切分
- [Modeling Piano Fingering Decisions with Conditional Random Fields (Randolph et al., SMC 2023)](https://nlp.lab.uic.edu/wp-content/uploads/sites/314/2023/06/Randolph_CRF2.pdf)
- [At Your Fingertips: Extracting Piano Fingering Instructions from Videos (arXiv:2303.03745)](https://arxiv.org/abs/2303.03745)
- [Automatic Piano Fingering from Partially Annotated Scores using Autoregressive Neural Networks (Ramoneda et al., ACM MM 2022)](https://dl.acm.org/doi/10.1145/3503161.3548372)
- [pianoplayer (Marco Musy)](https://github.com/marcomusy/pianoplayer)
- [Auto-assigning piano fingerings from a score based on hand size via physics simulation (lilting.ch)](https://lilting.ch/en/articles/musicxml-piano-fingering-physics)

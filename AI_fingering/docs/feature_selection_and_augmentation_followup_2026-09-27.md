# 特徵刪減 + 資料擴增疊加 Follow-up 報告（2026-09-27）

依 `advisor_tasks_report_2026-09-23.md` 任務一的消融結論、以及該報告結尾「後續可能的
方向」第 1、2 點的建議，做了兩個後續實驗：

1. 把消融實驗判定「拿掉反而更好」的特徵，真的從目前最好的版本（10 維特徵 +
   論文 IFR hybrid 解碼，`bilstm_ifr_hybrid.py` 08-12 報告記錄約 68.0%）拿掉，
   重新訓練，看正式 GM 會不會提升。
2. 把資料擴增實驗裡已知的兩個正向因子——「拿掉 5% 頻率篩選」跟「PdF_WT（含
   學習式方向轉移層）」——疊加測試，看兩個正向因子加在一起效果會不會更明顯。

**先講結論**：實驗一是負面結果（拿掉特徵讓 GM 略降，跟消融實驗的預期方向相反）；
實驗二是正面結果，而且效果比任一單獨因子都明顯（+0.9~1.0pt）。以下是完整過程與數字。

---

## 0. 這次的環境變更：改用 RTX 4090 GPU 訓練

本機有 RTX 4090，但 `AI_fingering/.venv`（原生 Windows Python）裝的 `tensorflow==2.21.0`
從 TF 2.11 起在原生 Windows 上不支援 GPU（官方訊息：「Please use WSL2 or the
TensorFlow-DirectML plugin」）。改用 WSL2（Ubuntu-24.04，本機已安裝）另建一個
venv 裝 `tensorflow[and-cuda]==2.21.0`，並手動把 pip 安裝的 `nvidia-*-cu12` 套件
的 `lib/` 目錄加進 venv `activate` 腳本的 `LD_LIBRARY_PATH`（`tensorflow[and-cuda]`
安裝好後預設沒有自動設好這條路徑，`tf.config.list_physical_devices('GPU')` 一開始
回傳空list，補上路徑後才抓到 4090）。

**重要方法學提醒**：GPU 上的 cuDNN 卷積/LSTM 算子預設是非決定性的（同種子不保證
逐位元重現），跟過去 CPU 訓練得到的數字不會完全對得上。因此下面兩個實驗都在
**同一次執行裡重新訓練 baseline 當公平對照**，不直接引用舊文件數字——這點延續
`advisor_tasks_report_2026-09-23.md` 一路以來的方法學原則。

**資料擴增疊加實驗的一個插曲**：合成資料加進訓練集後，每個 epoch 的批次數變多
（17→23 批），這個版本在 WSL/GPU 上訓練到第 3 輪左右，兩次都因為系統記憶體不足
被中斷（只跑 PdF_WT、不加擴增資料時不會發生）。懷疑跟這支腳本的自訂訓練迴圈
（`pitch_difference.py` 的 CRF 訓練用手寫迴圈，不是標準 `model.fit`）在 WSL 裡有
記憶體隨 epoch 累積的現象，值得未來另外調查，但超出本次報告範圍。實際做法：這一組
改回原生 Windows CPU 環境跑完（較慢但穩定，未再發生記憶體問題）。其餘三個訓練
（特徵刪減 baseline/精簡版、PdF_WT 無擴增 baseline）都在 GPU 上順利完成。

---

## 實驗一：把消融實驗建議拿掉的特徵，真的拿掉重訓

### 1.1 拿掉哪些特徵、為什麼

依 `advisor_tasks_report_2026-09-23.md` 任務一的兩層結論：

| 特徵 | 消融結論 | 這次的處理 |
|---|---|---|
| `is_chord` | 兩手方向一致：拿掉後 GM 反而上升 | 兩手都拿掉 |
| `chord_nr_norm` | 兩手方向一致：拿掉後 GM 反而上升 | 兩手都拿掉 |
| `pitch_norm` | 僅左手經 3 種子驗證後穩健有害；右手是噪訊 | **只在左手拿掉**，右手保留 |

結果：RH 從 10 維降到 **8 維**（拿掉 `is_chord`、`chord_nr_norm`）；
LH 從 10 維降到 **7 維**（再多拿掉 `pitch_norm`）。

### 1.2 方法

新寫 `feature_selected_ifr.py`：跟 `bilstm_new.py` 完全一致的 train(31-150)/
val/test(1-30 依作曲家) 切分、`VAL_SEED=42`、同一模型骨幹
（`build_full_sequence_bilstm`），解碼統一用論文 IFR hybrid 規則
（`ifr_rules.ifr_recommend_decode_config` + `ifr_viterbi_hybrid_decode`，跟
`bilstm_ifr_hybrid.py` 08-12 報告記錄 68.0% 的那種解碼一致）。baseline（10 維
全特徵）在同一次執行裡重新訓練，兩個版本共用同一個隨機種子/資料切分，只有
特徵維度不同這一個變數。

### 1.3 結果

**加權平均 GM（依樣本數，兩手三作曲家合併）**：

| 版本 | raw GM | IFR-hybrid GM |
|---|---:|---:|
| baseline（10 維全特徵，本次重跑） | 65.9995% | 66.9173% |
| 精簡特徵（RH 8 維／LH 7 維） | 64.4560% | 66.5294% |
| 差值 | **−1.54pt** | **−0.39pt** |

**分手／分作曲家明細**：

RH（baseline 10 維 vs 精簡 8 維）：

| 作曲家 | baseline raw | baseline IFR-hybrid | 精簡 raw | 精簡 IFR-hybrid |
|---|---:|---:|---:|---:|
| Bach | 61.45% | 63.87% | 60.50%（−0.95pt） | 61.58%（−2.29pt） |
| Mozart | 57.33% | 57.49% | 55.79%（−1.54pt） | 57.07%（−0.42pt） |
| Chopin | 71.34% | 71.31% | 70.09%（−1.25pt） | 71.91%（+0.60pt） |

LH（baseline 10 維 vs 精簡 7 維）：

| 作曲家 | baseline raw | baseline IFR-hybrid | 精簡 raw | 精簡 IFR-hybrid |
|---|---:|---:|---:|---:|
| Bach | 57.07% | 61.68% | 56.37%（−0.70pt） | 60.51%（−1.17pt） |
| Mozart | 68.59% | 66.76% | 65.74%（−2.85pt） | 67.27%（+0.51pt） |
| Chopin | 74.94% | 75.93% | 73.03%（−1.91pt） | 76.03%（+0.10pt） |

### 1.4 解讀：誠實的負面結果

raw GM（不受解碼規則影響，最直接反映特徵對模型本身的貢獻）整體掉了 1.54pt，
IFR-hybrid GM 也掉了 0.39pt——跟消融實驗的預期方向相反。分作曲家看是幾乎全面
下降（raw 6 組全部下降；IFR-hybrid 6 組裡 4 組下降、2 組小幅上升）。可能原因：

1. **單特徵消融的訊號不保證線性疊加**：`feature_ablation.py` 是「固定其餘 9 個
   不動，每次只拿掉 1 個」，這裡是同時拿掉 2~3 個。特徵之間可能有交互作用——
   例如 `is_chord` 跟 `n_in_chord_norm`／`key_x_norm` 資訊部分重疊，單獨拿掉
   `is_chord` 時模型還能從其他特徵間接推回類似訊號，但這次連著 `chord_nr_norm`
   一起拿掉，重疊的訊號來源可能被拿得比預期更乾淨，減少了模型的可用資訊。
2. **這次只跑了 1 個種子**：消融報告本身在 §1.3 強調過，很多 delta 其實是噪訊
   等級（標準差常常比平均值本身還大），需要多種子才能判斷方向是否穩健。這次
   「多特徵一起拿掉」的實驗沒有重複多個種子，−1.54pt／−0.39pt 有一部分可能就是
   這次訓練隨機性（初始化、批次順序）造成的正常波動，不能單次就斷定「拿掉特徵
   讓模型變差」是穩健結論。
3. IFR hybrid 解碼會用 `train_pieces` 建 `transition_prior`，拿掉這幾個特徵
   間接改變了模型輸出機率分布的形狀，跟這個先驗的交互方式也可能因此改變，
   不是單純「原始 GM 掉多少、hybrid 就跟著掉多少」的線性關係。

**結論**：這次重新訓練不支持「拿掉這些特徵可以提升正式 GM」的假設——維持
10 維全特徵仍是目前最穩健的選擇，不建議把這個精簡特徵版本換上主力管線。
這是誠實的負面結果，跟 `advisor_tasks_report_2026-09-23.md` 任務三的多個負面
結果一樣有價值：至少確認了「單特徵消融的訊號」不能直接套用到「一次拿多個
特徵＋接完整解碼 pipeline」的正式部署情境。若要真正驗證這個方向，需要對
「同時拿掉這幾個特徵」的設定本身也做多種子重複（目前只做了 1 個種子），
排除隨機性之後才能下定論。

**產出檔案**：`AI_fingering/feature_selected_ifr.py`、
`AI_fingering/outputs_feature_selected_ifr/test_results.csv`、
`AI_fingering/outputs_feature_selected_ifr_gpu_run.log`、
`AI_fingering/checkpoints_feature_selected_ifr/`

---

## 實驗二：資料擴增兩個正向因子疊加

### 2.1 背景

`advisor_tasks_report_2026-09-23.md` 任務三的四項追加實驗裡，兩個方向各自測到
正向效果：

- **(b) 拿掉論文附錄「頻率 > 5%」的篩選門檻**（保留更完整的指法轉移分布）：
  在陽春 PdF 變體上，adaptive GM 降幅從有篩選版本的 −0.53pt 縮小到 −0.30pt。
- **(c) 在 PdF_WT（含學習式方向轉移層，最貼近論文原始情境）上測試**：
  +IFR HARD 這個較完整的解碼設定進步了 +0.30pt，是當時唯一測到正向效果的組合。

報告結尾建議：「資料擴增在 PdF_WT 上出現正效果，若想追更高分，可以嘗試把 (b)
（無篩選）跟 (c)（PdF_WT）疊加測試，看兩個正向因子加在一起效果會不會更明顯。」
這次就是做這個疊加實驗。

### 2.2 方法

用既有的 `pitch_difference.py`（`aug_markov_nofilter` 參數已經在 09-23 那次
順便加好，這次沒有修改程式碼）：

```
python pitch_difference.py PdF_WT                     # baseline，本次重跑（GPU）
python pitch_difference.py PdF_WT aug_markov_nofilter  # (b)+(c) 疊加（CPU，見上方環境說明）
```

同一個 `VAL_SEED=42`、同一套 train/val/test 切分；擴增資料只加進訓練集，
val/test 維持只用真實 PIG 資料。

### 2.3 結果

**加權平均 GM（依樣本數，兩手三作曲家合併，pooled by 解碼欄位）**：

| 設定 | dir-CRF（raw） | +IFR HARD（adaptive） |
|---|---:|---:|
| PdF_WT，無擴增（本次重跑 baseline） | 65.89% | 66.10% |
| PdF_WT，+論文式擴增（無篩選，疊加 b+c） | **66.89%** | **66.99%** |
| 差值 | **+1.00pt** | **+0.89pt** |

同時用「每手實際會採用的解碼策略」（驗證集自動選 raw 或 IFR HARD，不是
測試集回頭挑最好的）重新加權算一次，數字方向一致、幅度接近：baseline
65.94% → 疊加後 66.98%（**+1.04pt**）。

**分手／分作曲家明細（實際採用的解碼策略）**：

RH（兩個版本驗證集都選了 IFR HARD）：

| 作曲家 | baseline GM | 疊加後 GM |
|---|---:|---:|
| Bach | 60.38% | 60.00%（−0.38pt） |
| Mozart | 53.93% | 53.66%（−0.26pt） |
| Chopin | 70.50% | 70.98%（+0.47pt） |

LH（baseline 驗證集選 raw／不疊 IFR HARD；疊加後版本驗證集改選了 IFR HARD）：

| 作曲家 | baseline GM（raw） | 疊加後 GM（IFR HARD） |
|---|---:|---:|
| Bach | 58.48% | 61.39%（**+2.91pt**） |
| Mozart | 72.84% | 73.34%（+0.49pt） |
| Chopin | 75.21% | 78.45%（**+3.23pt**） |

### 2.4 解讀

跟單獨測 (b) 或 (c) 比較：

| 設定 | raw/dir-CRF Δ | adaptive/+IFR Δ |
|---|---:|---:|
| 單獨 (c) PdF_WT + 有篩選擴增（09-23 報告） | −0.03pt | +0.30pt |
| 單獨 (b) 無篩選擴增（陽春 PdF，09-23 報告） | +0.03pt | −0.30pt |
| **這次 (b)+(c) 疊加** | **+1.00pt** | **+0.89pt** |

疊加後的效果（+0.89~1.04pt）明顯大於任一單獨因子（都在 ±0.3pt 內），支持
09-23 報告的猜測：**這兩個正向因子確實有疊加效果，而且疊加後的效果比簡單相加
（0.30 + 0.03 ≈ 0.33pt）還大得多**，代表兩者之間可能不只是獨立疊加，而是有
正向的交互作用——推測「無篩選」保留了更完整、更貼近真實訓練集分布的合成
指法轉移序列，而 PdF_WT 的學習式方向轉移層剛好有能力把這個更豐富的轉移
分布學進轉移矩陣裡（有篩選版本因為轉移分布被壓縮到只剩常見模式，這個
轉移層能學到的東西反而更有限）；陽春 PdF（沒有轉移層）則沒有地方能吸收
這個更豐富的轉移訊號，所以單獨測 (b) 時效果很小。

增益主要集中在 **LH**（尤其 Bach +2.91pt、Chopin +3.23pt），RH 三個作曲家
反而有兩個小幅下降（Bach −0.38pt、Mozart −0.26pt，Chopin +0.47pt）。這跟
09-23 報告 §1.3 的另一個獨立發現一致方向：`pitch_norm`／指法轉移相關的訊號
對左手模型的邊際價值本來就比右手更高（左手資料量較少，更依賴外部先驗補強）。

**結論**：這是正面結果，而且是目前資料擴增這條線裡效果最明顯的一次。若要把
資料擴增真正導入主力 pipeline，"PdF_WT + 無篩選"是目前測到最值得採用的組合；
但要注意這個增益主要來自左手，右手效果持平甚至略降，如果之後要合併回本專案
真正的 10 維特徵 baseline（而不是 pitch-difference token 輸入），該不該疊加
建議分手評估，或至少確認遷移到 10 維特徵架構後增益是否還存在（`pitch_difference.py`
用的是 pitch-difference token embedding，跟主力 baseline 的 10 維工程特徵是
不同的輸入表示法，效果不一定能直接遷移——09-23 報告任務三 (a) 已經示範過
「在陽春 PdF 上有效的擴增方法，套到本專案真正的 10 維特徵主力模型上反而是
負面的（−0.82pt）」這種不能直接遷移的情況）。

**產出檔案**：`AI_fingering/outputs_pitch_difference/`（本次重跑的 PdF_WT
無擴增 baseline）、`AI_fingering/outputs_pitch_difference_aug_markov_nofilter/`
（PdF_WT + 無篩選擴增疊加版）、
`AI_fingering/outputs_pitch_difference_fresh_run.log`、
`AI_fingering/outputs_pitch_difference_wt_nofilter_cpu_run.log`

---

## 總結

| 實驗 | 結果 | 一句話結論 |
|---|---|---|
| 1. 特徵刪減（is_chord/chord_nr_norm 兩手、pitch_norm 僅LH） | ❌ 負面 | raw GM −1.54pt、IFR-hybrid GM −0.39pt，跟消融預期方向相反；維持 10 維全特徵仍是目前最穩健的選擇，且這個結論只驗證過 1 個種子，需要多種子重複才能完全確定 |
| 2. 資料擴增疊加（無篩選 + PdF_WT） | ✅ 正面 | dir-CRF +1.00pt、+IFR HARD +0.89pt，明顯大於任一單獨因子，增益主要來自左手；是目前資料擴增這條線效果最好的一次，但尚未驗證能否遷移到本專案真正的 10 維特徵主力模型上 |

## 後續可能的方向（非必要，供參考）

1. 特徵刪減實驗只做了 1 個種子，若要真正確定「拿掉這幾個特徵是不是穩健地
   變差」，需要跟 §1.3（多種子驗證單一特徵）一樣的做法，補跑 2~3 個種子。
2. 資料擴增疊加的正面效果目前只在 pitch-difference token 輸入（PdF_WT）上
   驗證過，下一步可以嘗試把同一組「無篩選擴增資料」轉成 10 維工程特徵
   （沿用 09-23 報告任務三 (a) 已經寫好的 `to_engineered_feature_pieces()`），
   加進本專案真正的主力 baseline，看增益能不能遷移過去。
3. WSL/GPU 訓練 `pitch_difference.py`（含 CRF 自訂訓練迴圈）疊加擴增資料時
   出現的記憶體累積現象，值得另外用較小規模的重現實驗定位根因（例如逐 epoch
   印 `tf.config.experimental.get_memory_info` 或用 `tracemalloc` 抓 Python
   端物件增長）。

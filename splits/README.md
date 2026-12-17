# FLSea VI：專題正式 split v1

版本識別：`flsea_vi_v5_sequence_v1`，資料來源固定為 **FLSea VI Kaggle version 5**。這是本專題的序列留出切分，不是 FLSea 作者公布的官方切分。

| 集合 | 可用 RGB／GT 對數 | 序列 |
|---|---:|---|
| [train.txt](train.txt) | 18,014 | Flatiron、U Canyon、全部 8 個 Red Sea 序列 |
| [val.txt](val.txt) | 951 | Tiny Canyon（已排除 7 張無有效 GT） |
| [test.txt](test.txt) | 1,520 | Horse Canyon |
| 合計 | 20,485 | 12 個序列；原始 20,493 對扣除 8 對 |

比例約 **87.94%／4.64%／7.42%**。以完整序列及疑似重疊場景不跨集合為優先，因此不強湊 80／10／10。Pier Path 另有 1 張無有效 GT，已從 train 排除。

## 給訓練與評估程式

每行兩個路徑，以一個空白分隔；全部相對於資料根目錄，沒有表頭：

```text
canyons/horse_canyon/imgs/<timestamp>.tiff canyons/horse_canyon/depth/<timestamp>_SeaErra_abs_depth.tif
```

`--data-root` 指向直接包含 `canyons/`、`red_sea/` 的資料夾。所有清單使用原始 RGB 與時間戳完全相同的 GT，不使用 Stereo 或增強 RGB。

評估工具可直接讀取，無須改格式：

```python
from evaluation.datasets import read_list
train_pairs = read_list("splits/train.txt", "data/flsea_vi")
val_pairs = read_list("splits/val.txt", "data/flsea_vi")
test_pairs = read_list("splits/test.txt", "data/flsea_vi")
```

同時提供等價的 [train.jsonl](train.jsonl)、[val.jsonl](val.jsonl)、[test.jsonl](test.jsonl)，每筆有 `sample_id`、`sequence`、`frame_id`、`image`、`depth`、`variant`、`split`、`overlap_group`，供需要序列與分組資訊的 dataloader 使用。時間戳保持字串，不轉浮點數。

- 訓練只讀 train；以 val AbsRel 選 checkpoint 與消融設定。
- test 僅用於固定方法的最終評估，不用它選模組、權重或超參數。
- 後續標註／未標註（L／U）子集只能從 train 再分；不能把 val／test 加進 pseudo-label 訓練。
- split 只決定樣本歸屬，不裁切影像、不修改 GT。FLSea loader 與評估統一使用 `max_depth=40.0`，見[資料交接與訓練接入說明](../docs/FLSEA_TEAM_HANDOFF.md)。

## 場景分組依據與限制

已閱讀 12 個序列的來源 `notes.txt`（其 SHA-256 已固定），並針對 4 個 Canyon 序列各均勻抽 32 張 RGB，以 SIFT 特徵及 homography RANSAC 篩查 6,144 組跨序列影像對，再人工檢視每組序列排名前兩組候選。

- **Flatiron 與 U Canyon 一起放 train**：候選影像出現疑似相同的特殊岩石排列，因此以同一重疊群組處理。
- **全部 Red Sea 一起放 train**：來源 notes 多次描述碼頭、管線、方塊與珊瑚桌等結構，採保守整組處理；不主張每兩段都必然重疊。
- **Horse Canyon 與 Tiny Canyon 各自完整留出**：來源分別記錄不同名稱與規模的峽谷；檢視的相似候選中有共通的可移動比例卡，尚未確認共同固定地形。Tiny Canyon 用於驗證，較大的 Horse Canyon 用於測試；此選擇沒有使用任何模型分數。

**限制：抽樣外觀檢查無法證明所有影格在地理空間完全不重疊。** 目前選用的 RGB／GT／notes 沒有共同座標系的相機軌跡可用於幾何驗證，因此這份切分應描述為「序列留出」，不可宣稱已證明地理獨立。若後續有具體重疊證據，須發布新版 split，並用同一新版重跑各線對照。

訓練含兩個海域，驗證及測試只含 Canyon 序列。因此本實驗衡量的是對留出峽谷序列的泛化，**無法代表對未見 Red Sea 場景的表現**，也不是只用一個海域訓練、另一海域測試的協定。

詳細設定及查核紀錄：[split_plan.json](../data_manifests/flsea_vi_v5/split_plan.json)、[split_review.json](../data_manifests/flsea_vi_v5/split_review.json)。來源背景見 [FLSea 論文](https://doi.org/10.1002/rob.70291)；分組判斷以本專題檢查紀錄為準，並非論文保證。

## 重現與查核

只需 Python 3.10+ 標準函式庫。在 repo 根目錄執行：

```text
python -m tools.flsea.build_splits --check
python -m tools.flsea.build_splits --check --data-root data/flsea_vi
```

第一行根據固定來源清單、排除清單及 split plan 重建預期內容，比對正式檔案、數量與 SHA-256，不需先下載影像。第二行額外確認全部 **40,970 個可用 RGB／GT 路徑**存在於資料根目錄；檔案內容校驗仍使用[完整 SHA-256 工具](../docs/FLSEA_DATA_DOWNLOAD.md)。

需要重建清單時執行 `python -m tools.flsea.build_splits`。輸出按序列及時間戳排序，不使用隨機抽影格，因此不需要 split seed。訓練 seed 不得改變這份切分。

[summary.json](summary.json) 記錄各集合、序列、分組數量，以及來源與清單雜湊；[SHA256SUMS](SHA256SUMS) 包含三份 TXT、三份 JSONL 與 summary 的逐檔 SHA-256。檢查涵蓋完整分配、不重複樣本、序列／已宣告群組不跨集合、跨集合無位元組相同的 RGB，以及排除清單確實生效。

已用實際資料確認全部 40,970 個路徑存在，組員的 `evaluation.datasets.read_list` 可讀取三份清單；另抽查各集合首／中／末共 9 對影像及 GT。更新 40 m 設定後已通過 13 項測試，並重跑評估工具的合成資料檢查與前 5 張 val GT 自我評估。詳見 [split_verification.json](../data_manifests/flsea_vi_v5/split_verification.json)；額外 37 對真實 TIFF 的範圍一致性檢查見 [depth_range_verification.json](../data_manifests/flsea_vi_v5/depth_range_verification.json)。

# C 線實驗規格與重現方式

兩個種子的訓練與正式測試均已完成。請見[報告第二章](C_REPORT.md)、[實驗紀錄表](c_study/experiments.csv)、[完整數值](c_study/results.json)、[投影片](c_study/FLSea_C.pptx)及[逐頁講稿](c_study/C_TALK.md)。

本實驗檢驗在 FLSea VI 的真實標註固定為 20% 時，使用其餘影像的教師預測能否改善留出序列的相對深度估計。依全組分工，這一組比較獨立於全部標註的整合版。

## 資料與分組

沿用 [FLSea VI v5](FLSEA_DATA_DOWNLOAD.md) 和 [專題 split v1](../splits/README.md)。訓練池共 18,014 張，只有這個集合會分成 L 和 U。各實驗與各個 seed 共用同一份分組。

| 集合 | 影像 | 可讀取的監督資訊 |
|---|---:|---|
| [L](../splits/c20/labeled.jsonl) | 3,603 | 原始公尺 GT 與有效像素遮罩 |
| [U](../splits/c20/unlabeled.jsonl) | 14,411 | 僅 RGB 與影格識別資訊，教師產生相對逆深度 |
| 驗證 | 951 | 僅評估，按共用規則實際計分 950 張 |
| 測試 | 1,520 | 所有方法與權重選定後才評估 |

對每個訓練序列，依時間戳排序後切成 100 幀區塊。固定 seed 42，使用區塊起點、序列名、seed 的 SHA-256 排序，按序取滿每個序列的 L 配額，最後一塊可以只取前段。配額按最大餘數法分配，總數為 18,014 × 20% 四捨五入至 3,603。切分不使用深度值或模型輸出。[每序列數量及清單雜湊](../splits/c20/summary.json)

這是模擬稀疏標註。L 與 U 來自相同的訓練序列，區塊邊界仍可能有相似畫面。清單驗證檢查已發布的相對路徑與影格 ID，不讀取 U 的深度像素。產生偽標籤時只讀取 U 原始 RGB。評估集不會加入 L 或 U。

## 訓練與差異

| 設定 | [只用 L](../configs/train/c_l20_392.json) | [L 加偽標籤 U](../configs/train/c_l20_u80_392.json) |
|---|---|---|
| 學生初始權重 | 官方 ViT-S | 相同官方 ViT-S，重新初始化 |
| 每輪取樣 | 對 L 重複無放回洗牌，取 18,014 個位置 | 將 3,603 張 L 和 14,411 張 U 混合洗牌 |
| 監督 | L 的有效深度取倒數 | L 同左，U 直接使用教師相對逆深度 |
| 更新預算 | 5 × 2,251 次 | 5 × 2,251 次 |

兩組均採 392 × 392 裁切、有效 batch 8、AdamW、編碼器學習率 5×10⁻⁶、解碼器 10 倍、weight decay 0.01、poly power 0.9、bf16 及 SSI + 2 × GM。每輪捨棄不足一個 batch 的 6 個取樣位置，兩組各更新 11,255 次。固定步數使 L 組會重看標註影像，混合組則看到更多不同影像。教師推論為額外成本。

每個訓練 seed（0、1）使用同一 seed 的 L 組最後一輪固定權重產生偽標籤。只有 L 的 GT 參與該次訓練更新。產生器拒絕未完成的教師、使用過偽標籤的教師或來源不符的清單。教師在保留長寬比的影像上執行 float32 推論。原始輸出的 0 可以是有效視差，未套用公尺 GT 的 40 m 遮罩。學生訓練時影像和偽標籤使用同一裁切位置，兩者不會各自取樣。全程不以 U 的 GT 對齊或過濾偽標籤。

驗證、測試和偽標籤共用[相對逆深度的儲存規則](../evaluation/evaluate.py)。模型輸出必須有限。若單張預測的最大絕對值超過 65,504，整張保留 float32，以免轉成 float16 時溢位。其餘使用 float16，讀回時一律轉成 float32。這個步驟不裁切或縮放預測值，兩組實驗與兩個 seed 均遵循同一規則。

[評估協定](../evaluation/README.md)使用有限且 0.001 < GT < 40 m 的像素。各圖在逆深度空間估計 scale 與 shift，再轉回公尺計分。選模以 Tiny Canyon 的 per-image AbsRel 最低為準。兩個 seed 兩種方法的選模紀錄全部固定後，才對 Horse Canyon 評估一次。報告列出每個 seed 以及兩個 seed 的平均，差值一律取混合組減 L 組。

## 從 repo 根目錄重現

安裝與運算裝置相容的 torch 和 torchvision，以及 [資料讀取套件](../requirements-flsea.txt)。準備 [官方 ViT-S 相對深度權重](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/blob/03876f8651c73a60fe4c2c48294e09fcb6838fcf/depth_anything_v2_vits.pth)，存為 `checkpoints/depth_anything_v2_vits.pth`。資料根目錄為 `data/flsea_vi`。

```bash
python -m tools.flsea.build_splits --check
python -m tools.flsea.label_budget --check
python -m unittest discover -s tests -v
python -m tools.flsea.check_c_metrics
python -m tools.flsea.smoke_c_pseudo
python -m training.train --config configs/train/c_l20_392.json --name C_zero_val --eval-only --split val --tag controls_val
python -m tools.flsea.c_results --zero-only
python -m tools.flsea.c_study
```

`c_study` 依序跑 seed 0 和 seed 1 的 L、教師快取與 L+U。每個 epoch 結束會寫出可續跑的 last.pth。再次執行會略過完整訓練、從可用的 epoch checkpoint 恢復。偽標籤依教師雜湊分開，會檢查檔案數量、形狀、有限值及 ID 覆蓋。訓練與驗證需要時間，不要同時啟動第二份相同工作。

```bash
python -m tools.flsea.c_study --final
python -m tools.flsea.c_results
```

加上 `--final` 可一次排完整流程。程式會先凍結 `outputs/C_selection.json`，才讀取最終測試影像。完成後執行 `c_results`，程式會比對訓練與測試設定，並核對共用實驗紀錄表的 seed、負責人、最佳輪次及驗證分數。

- `outputs/C_report/experiments.csv` 每次訓練一列，包含日期、負責人、設定檔、seed、驗證及測試指標、計分張數、權重相對位置、SHA-256 與一句驗證觀察。輪次從 1 開始，原始訓練日誌從 0 開始。
- `outputs/C_report/results.json` 提供逐組分數、各 seed 的配對差值及兩個 seed 的平均。差值以 L+U 減 L，AbsRel 和 RMSE 為負代表改善，δ1 為正代表改善。

完整的訓練環境日誌、影像、預測與權重保留在執行環境。

## 評估檢查與研究範圍

[完整驗證集的檢查紀錄](../data_manifests/flsea_vi_v5/c_controls.json)涵蓋 951 張影像，其中 1 張僅有 1 個有效像素。沿用團隊至少 10 個有效像素的門檻，所有下表數字使用同樣的 950 張。

| 輸入評估工具的預測 | AbsRel ↓ | RMSE（m）↓ | δ1 ↑ |
|---|---:|---:|---:|
| GT 本身，不對齊 | 0 | 0 | 1.0000 |
| GT 倒數，使用 lsq_disp | 2.14×10⁻⁸ | 4.20×10⁻⁸ | 1.0000 |
| L 的像素加權平均深度 3.0787 m | 1.3533 | 1.6002 | 0.0948 |
| 每張 val 的 GT 平均深度 | 0.3047 | 0.5020 | 0.5213 |
| [官方 ViT-S 零樣本，392，lsq_disp](../data_manifests/flsea_vi_v5/c_zero_val.json) | 0.1066 | 0.3737 | 0.8995 |

兩個常數對照均直接以公尺計算，不擬合 scale 與 shift。逐張平均使用 val GT，只是理想化的健全性檢查，不能當成可部署方法。同一張圖即使已知平均深度，處處預測常數仍會失去場景內的遠近關係。

零樣本列由 C 使用 D 的共用訓練入口與 E 的評估工具核對，適用於 Tiny Canyon 驗證集。預測先轉成 float16，再以 float32 讀回計分，與團隊儲存預測後重算的流程相同。這個數字不取代 E 的正式測試表。

[FLSea 論文表 5](https://doi.org/10.1002/rob.70291)報告 GLPDepth 從 NYU V2 改用 FLSea VI 訓練後，SI-log 從 0.2276 降至 0.1012，原文採 80／20 切分。[Cai 等人的表 1](https://www.cs.umd.edu/sites/default/files/scholarly_papers/Spring_2025_Cai%2C_Zijie_Scholalry_Paper.pdf#page=6)在 FLSea-Canyon 報告 ViT-S 的 AbsRel 0.3576、δ1 0.4463，該研究評估公尺深度、表中另註明該模型並非嚴格的公尺深度零樣本設定。本專題採序列留出與逐圖逆深度對齊，因此這些數字只用於確認指標定義和研究範圍，不能直接計算相對提升或宣稱重現原表。

[Depth Anything V2 原文](https://arxiv.org/abs/2406.09414)同時使用合成標註、更大的教師及大規模真實影像偽標籤。本專題固定教師與學生為 ViT-S，檢驗的問題限於既有水下訓練影像中，加入未標註部分的教師預測能否優於同預算的標註對照。兩個 seed 不能單獨建立統計顯著性，單一峽谷測試序列也無法代表所有水域。

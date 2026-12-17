# FLSea 資料交接

本文件對接 [evaluation/README.md](../evaluation/README.md) 的 GT、深度範圍、split 與資料版本需求。

## GT 單位與深度範圍

| 項目 | 設定／檢查結果 |
|---|---|
| GT 格式 | float32 TIFF，608 × 968 |
| 單位 | 公尺，`scale_to_m = 1.0` |
| 無效像素 | 0；讀取時另遮罩 NaN／Inf |
| 有效 GT 範圍 | 約 0.273098～38.897907 m |
| 正式訓練／評估範圍 | `min_depth = 0.001`、`max_depth = 40.0`，兩端不含 |
| 程式現況 | FLSea train／val／test loader 與評估 preset 共用 [configs/flsea.json](../configs/flsea.json) |

完整統計涵蓋 20,485 個可用樣本：舊 20 m 上限會排除約 **0.0678%** 的有效 GT 像素，現採 40 m 涵蓋目前全部有效深度。40 m 是本專題決定的上限，並非官方指定值。

loader 與評估工具已使用相同的有效像素函式，訓練請直接使用 loader 回傳的 `valid_mask`：

```python
valid = np.isfinite(gt_m) & (gt_m > 0.001) & (gt_m < 40.0)
```

超出範圍的 GT 排除計分。任務維持相對深度：模型輸出相對逆深度，以 `lsq_disp` 對齊評估；主結果採 `per_image`，以 val AbsRel 選 checkpoint。

40 m 是 GT 篩選與對齊後深度評估的界限，不是相對逆深度模型輸出的截斷值。先前用 20 m 算出的分數需要以 40 m 重新評估；若已存原始預測 `.npy`，可直接重算分數。若訓練時用過 20 m 遮罩，重算評估無法改變訓練過程，正式比較需要統一訓練設定。

## D 的訓練框架接入

已提供 [FLSea loader](../metric_depth/dataset/flsea.py)，雖放在既有 `metric_depth/dataset/` 目錄，仍可供本專題的相對深度模型使用。loader 讀正式 JSONL，回傳公尺 GT 與布林 `valid_mask`；訓練以最近鄰同步縮放 GT／mask 並裁切，驗證及測試保留原始 GT 網格。

在 repo 根目錄執行；所需套件見 [requirements-flsea.txt](../requirements-flsea.txt)：

```python
from dataclasses import asdict
from configs.flsea import FLSEA_DEPTH
from metric_depth.dataset.flsea import FLSea

data_root = "data/flsea_vi"
trainset = FLSea("splits/train.jsonl", data_root, "train", size=(392, 392))
valset = FLSea("splits/val.jsonl", data_root, "val", size=(392, 392))
testset = FLSea("splits/test.jsonl", data_root, "test", size=(518, 518))
depth_config_for_logging = asdict(FLSEA_DEPTH)
# batch["depth"]：公尺；batch["valid_mask"]：直接傳給 loss。
# A 的 loss 若需要逆深度 target，只在 valid_mask 內對 GT 取倒數。
```

[共用訓練框架](../training/README.md)已接入這份 loader 與評估 preset。請直接使用 `python -m training.train` 和 `configs/train/` 內的設定。原作者 `metric_depth/train.py`／`dist_train.sh` 用於 Hypersim、VKITTI 等資料集，保留其資料集預設。

### 驗證方式

```text
python -m unittest discover -s tests -v
python -m evaluation.sanity_check --list splits/val.txt --data-root data/flsea_vi --preset flsea
python -m tools.flsea.smoke_loader --manifest splits/train.jsonl --root data/flsea_vi --mode train
```

測試包含 20–40 m 深度納入、等於 0.001／40 m 排除、NaN／Inf 排除、三種 loader 模式與評估遮罩一致，以及一次合成資料的 masked loss 更新。先前的真實 TIFF 抽查見 [depth_range_verification.json](../data_manifests/flsea_vi_v5/depth_range_verification.json)。完整 val 的 GT 自我檢查及平均深度對照見 [c_controls.json](../data_manifests/flsea_vi_v5/c_controls.json)。val 清單共 951 張，其中 1 張只有 1 個有效像素，依共用評估函式的至少 10 個像素門檻，計分共 950 張。

另見 [C 線偽標籤對照](C_PSEUDO.md)與[固定 L／U 清單](../splits/c20/summary.json)。

## 正式 split

原始 RGB／GT 共 **20,493 對**；排除 8 張無有效 GT 的影像後，可用 **20,485 對**。正式專題切分 **`flsea_vi_v5_sequence_v1` 已交付**：

| 集合 | 對數 | 序列 |
|---|---:|---|
| [train.txt](../splits/train.txt) | 18,014 | Flatiron、U Canyon、8 個 Red Sea 序列 |
| [val.txt](../splits/val.txt) | 951 | Tiny Canyon |
| [test.txt](../splits/test.txt) | 1,520 | Horse Canyon |

依完整序列與保守場景分組產生清單，配合評估工具，每行為空白分隔的 RGB 與 GT 相對路徑：

```text
canyons/flatiron/imgs/<timestamp>.tiff canyons/flatiron/depth/<timestamp>_SeaErra_abs_depth.tif
```

已附 JSONL、各集合數量、序列／場景分組、排除清單與 split 檔案 SHA-256，詳見 [split 說明](../splits/README.md)。Flatiron／U Canyon 疑似重疊，整組保留在 train；Red Sea 亦整組保留在 train。已完成來源 notes 與抽樣外觀檢查，但尚無共同座標軌跡證明地理空間完全獨立。驗證／測試均為 Canyon 留出序列，不可宣稱未見 Red Sea 場景的泛化表現。

## 資料版本與完整性

- 固定使用 [FLSea VI](https://www.kaggle.com/datasets/viseaonlab/flsea-vi) 的 **Kaggle version 5**。
- 使用 12 個序列的原始 RGB（`imgs/`）與相同時間戳 GT；不含 Stereo 或增強版 RGB。
- 已完成所選 40,998 個檔案的 CRC 校驗並記錄逐檔 SHA-256。
- [下載與校驗說明](FLSEA_DATA_DOWNLOAD.md)、[來源版本紀錄](../data_manifests/flsea_vi_v5/source.json)、[逐檔 SHA-256](../data_manifests/flsea_vi_v5/SHA256SUMS) 與 [8 張排除清單](../data_manifests/flsea_vi_v5/excluded_samples.json) 已提供，供核對資料內容。
- 大型影像不提交至 Git；以固定來源版本、檔案校驗清單與正式 split 確保實驗使用相同資料。

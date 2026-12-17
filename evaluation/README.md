# evaluation/ — 評估、零樣本與定性圖工具

負責人：E（連）｜分支：`e/eval-vis`
**全組的分數都要用這裡的同一套計分方式**，避免各線數字對不起來。

---

## 1. 檔案一覽

| 檔案 | 做什麼 | 誰會用到 |
|---|---|---|
| `metrics.py` | 指標計算、無效像素遮罩、預測對齊（純 numpy，不需要 torch） | 所有人（可直接 import 進訓練程式） |
| `datasets.py` | 讀 split 清單、讀 RGB、把 GT 換成**公尺**（FLSea／C3VD／generic 預設） | C 確認單位；所有人 |
| `evaluate.py` | 讀「存好的預測 .npy」＋ GT → 算分，輸出 json/csv | 所有人：每次訓練完跑一次 |
| `zero_shot.py` | 用官方 DA V2 權重推論並算分（零樣本 baseline） | E |
| `qualitative.py` | 畫定性比較圖：RGB｜GT｜各方法｜誤差圖 | 所有人：報告用圖 |
| `sanity_check.py` | 驗證評估腳本正確（GT 當預測 → AbsRel=0、δ1=1 等） | 改了評估程式後必跑 |
| `failure_cases.py` | 從 `per_image.csv` 找最差／最好的圖、兩個方法的退步案例，並輸出可給 `qualitative.py` 的清單 | 所有人：分析與報告 |

---

## 2. 評估協定（目前的約定）

| 項目 | 設定 |
|---|---|
| 任務 | 相對深度 |
| 模型輸出 | DA V2 的**相對逆深度（視差）**：數字越大越近，不是公尺 |
| GT | 原始深度換成公尺，**不逐張正規化** |
| 無效像素 | `gt <= min_depth`、`gt >= max_depth`、NaN/Inf → 完全不計分 |
| 對齊 | `lsq_disp`（預設）：每張圖在**逆深度空間**用最小平方擬合 scale + shift，再轉回深度 |
| 主數字 | **per_image**：每張圖算完再平均（另附 dataset：全部像素一起算，僅供參考） |
| 另外列 | 各序列結果 `per_sequence.csv` |
| 指標 | AbsRel、SqRel、RMSE、RMSE_log、log10、SILog、δ1/δ2/δ3（報告主要看 AbsRel、RMSE、δ1） |
| 選 checkpoint | 用 **val** 的 AbsRel；**test 不能拿來調參或選模型** |

FLSea 已統一使用 [configs/flsea.json](../configs/flsea.json)：`scale_to_m=1.0`、`min_depth=0.001`、`max_depth=40.0`，有效範圍為 `0.001 < GT < 40`。train／val／test loader 與此評估 preset 共用設定與遮罩函式；[訓練接入說明](../docs/FLSEA_TEAM_HANDOFF.md#d-的訓練框架接入)提供用法。

舊 20 m 評估數字須用 40 m 重算；若已有原始預測 `.npy` 可直接重新評估。正式比較請使用預設 `--preset flsea`，不要以 `--max-depth 20` 覆寫。40 m 限制 GT 與對齊後的評估深度，不截斷原始相對逆深度輸出。

---

## 3. 資料格式約定

### Split 清單（C 已提供正式版）
正式清單與分組依據見 [splits/README.md](../splits/README.md)：train 18,014 對、val 951 對、test 1,520 對。使用全組相同的 `flsea_vi_v5_sequence_v1`，不要自行隨機重切。

每行一筆，路徑相對於 `--data-root`，空白分隔：
```
canyons/flatiron/imgs/16233051861828660.tiff canyons/flatiron/depth/16233051861828660_SeaErra_abs_depth.tif
```

### 預測檔（**所有人存預測都照這個規則**）
- 每張測試圖存一個 `.npy`，內容是模型**原始輸出**（逆深度，H×W，float16/32 都可）。
- 檔名 = `sample_key(rgb_path, data_root) + ".npy"`：相對路徑去副檔名、`/` 換成 `__`
  例：`canyons/flatiron/imgs/123.tiff` → `canyons__flatiron__imgs__123.npy`
- 解析度不同沒關係，評估時會自動 resize 回 GT 大小。
- 相對逆深度的尺度不固定。共用的 `storage_disparity` 函式會先檢查有限值，再依單張預測的絕對值上限選擇精度。超過 65,504 時整張保留 float32，其餘使用 float16。舊檔若已溢位，請用原權重重新推論到新目錄。

```python
from evaluation.evaluate import sample_key, storage_disparity
np.save(f"{pred_dir}/{sample_key(rgb_path, data_root)}.npy", storage_disparity(disp))
```

### 序列名稱
自動從 RGB 所在資料夾取得，並去掉最後的 `imgs/images/rgb` 層：
`canyons/flatiron/imgs/123.tiff` → 序列 `canyons/flatiron`

---

## 4. 環境

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install numpy matplotlib opencv-python tifffile pillow
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
權重（只有 `zero_shot.py` 需要，約 100 MB，不要 commit）：
```powershell
mkdir checkpoints
curl.exe -L -o checkpoints/depth_anything_v2_vits.pth "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth?download=true"
```

**所有指令都在 repo 根目錄執行**，用 `python -m evaluation.xxx` 的形式。

---

## 5. 常用指令

```powershell
# (1) 檢查評估腳本是否正確（合成資料 + 真實 GT 前 5 張）
.venv\Scripts\python -m evaluation.sanity_check --list splits/test.txt --data-root D:/data/FLSea

# (2) 零樣本（392 給消融比、518 給整合版比）
.venv\Scripts\python -m evaluation.zero_shot --encoder vits --input-size 392 --list splits/test.txt --data-root D:/data/FLSea --out outputs/zeroshot_vits_392

# (3) 評估你自己模型存好的預測
.venv\Scripts\python -m evaluation.evaluate --list splits/test.txt --data-root D:/data/FLSea --pred-dir outputs/<你的實驗>/pred --out outputs/<你的實驗>

# (4) 定性圖（--method 可重複，由左到右排列；清單用全組共用的 qual_samples.txt）
.venv\Scripts\python -m evaluation.qualitative --list evaluation/qual_samples.txt --data-root D:/data/FLSea --method "Zero-shot=outputs/zeroshot_vits_392/pred" --method "Baseline=outputs/baseline_392/pred" --out figs/zeroshot_vs_baseline.png
```

```powershell
# (5) 測試時解析度放大：用 D 的框架只做評估，改 data.input_size（見 training/README.md）
python -m training.train --config configs/train/baseline_vits_392.json --eval-only --ckpt outputs/baseline_vits_392/ckpt/best.pth --split val --set data.input_size=518 --save-pred

# (6) 失敗案例：最差 6 張 + 輸出清單；--compare 找 B 比 A 退步的圖
.venv\Scripts\python -m evaluation.failure_cases --eval-dir outputs/baseline_392 --list splits/test.txt --n 6
.venv\Scripts\python -m evaluation.failure_cases --eval-dir outputs/zeroshot_vits_392 --compare outputs/baseline_392
```
⚠️ 挑「要研究什麼」用 val；test 的失敗案例只用來在報告裡描述，不能拿來選模型或調參。

常用參數：`--preset flsea|c3vd|generic`（預設 flsea）、`--align lsq_disp|lsq_depth|median|none`、`--pred-type disparity|depth`。

### 在訓練程式裡直接呼叫
```python
from evaluation.evaluate import evaluate, write_results
from evaluation.datasets import PRESETS, read_list
pairs = read_list("splits/val.txt", data_root)
summary, rows = evaluate(pairs, data_root, PRESETS["flsea"],
                         pred_fn=lambda rgb, key: my_predict(rgb),   # 回傳 H×W 逆深度
                         pred_type="disparity", align="lsq_disp")
val_absrel = summary["per_image"]["abs_rel"]   # 用這個選 checkpoint
```

---

## 6. 輸出檔

| 檔案 | 內容 |
|---|---|
| `metrics.json` | `per_image`（主數字）、`dataset`、`per_sequence`、使用的設定 |
| `per_image.csv` | 每張圖的分數、所屬序列、對齊的 scale/shift、有效像素比例 → 找失敗案例用 |
| `per_sequence.csv` | 各序列平均分數 |
| `pred/*.npy` | （zero_shot 才有）原始預測，可重算分數或畫圖 |

填共用實驗紀錄表時：分數抄 `metrics.json` 的 `per_image`，權重檔位置一起填。

---

## 7. 待確認事項

- [x] FLSea GT 單位與 `max_depth`（C，公尺／`scale_to_m=1.0`／`max_depth=40.0`，已與訓練 loader 同步）
- [x] 正式 split 清單 `splits/{train,val,test}.txt`（C，`flsea_vi_v5_sequence_v1`；見 [split 說明](../splits/README.md)）
- [x] 固定 6 張定性圖 → `evaluation/qual_samples.txt`（E，全部取自 test 的 Horse Canyon，只依零樣本結果挑選，不用來選模型）。由上到下：
  1. 近距離礁石 2. 中距離（繩子、框架）3. 明亮沙地和岩壁 4. 混濁遠景（遠處被壓近）5. 昏暗岩縫（暗＝遠）6. 開放水域和魚（水域無 GT）
- [ ] 第 3 天 C 定稿評估腳本後，用定稿版重算零樣本（E）

# training/ — 共用訓練框架

負責人：D（蔡）｜分支：`d/train`
全組的訓練都從這裡跑：同一份 loader（C）、loss（A）、評估（E），只用 config 切換各線的設定。

---

## 1. 快速開始

```bash
# 環境：requirements-flsea.txt ＋ torch；權重放 checkpoints/depth_anything_v2_vits.pth
# 資料：照 docs/FLSEA_DATA_DOWNLOAD.md 下載、校驗，data/flsea_vi 指向資料根目錄

# 392 baseline（所有消融的比較基準）
python -m training.train --config configs/train/baseline_vits_392.json

# 改一個設定另跑一組（--name 決定輸出資料夾，不會蓋掉 baseline）
python -m training.train --config configs/train/baseline_vits_392.json \
    --set loss.preset=ssi_gm_edge --name A_L3_edge --set note='"加 edge loss"'

# 中斷後續跑（結果和不中斷逐位元相同）
python -m training.train --config configs/train/baseline_vits_392.json --resume

# 只評估：不給 --ckpt = 官方權重（零樣本）
python -m training.train --config configs/train/baseline_vits_392.json --eval-only --split val
python -m training.train --config configs/train/baseline_vits_392.json --eval-only \
    --ckpt outputs/baseline_vits_392/ckpt/best.pth --split test --save-pred
```

**簡短寫法（建議）**：`training/run.sh <392|518|設定檔> <實驗名稱> [key=value ...]`，會自動用對應的 baseline 設定、寫 note、把畫面存到 `outputs/<實驗名稱>.log`：

```bash
training/run.sh 392 A_L3_edge loss.preset='"ssi_gm_edge"'
training/run.sh 392 freeze_partial6_392 freeze.mode='"partial"' freeze.trainable_last_blocks=6
```

`--set` 可以改 config 裡任何欄位，值用 JSON 寫法：字串要加引號 `'"poly"'`，清單 `'["q","v"]'`。打錯欄位名稱會直接報錯。

## 2. 各線怎麼用

| 線 | 改哪些欄位 | 範例 |
|---|---|---|
| A loss | `loss.*`（直接傳給 `build_loss`） | `--set loss.preset='"ssi_gm_edge"' loss.w_edge=2.0` |
| B LoRA | `lora.enabled/r/alpha/targets/blocks/lr/dropout` | `--set lora.enabled=true lora.r=16 lora.alpha=32` |
| B SE | `se.enabled/reduction/lr`（**欄位已預留，模組待 B 接上** `training/model.py`） | — |
| C 偽標籤 | `data.train_manifest`、`data.epoch_samples`、`data.pseudo_dir` | [C 線實驗與重現方式](../docs/C_PSEUDO.md) |
| D 學習率 | `optim.encoder_lr`、`optim.decoder_lr_mult`、`optim.layer_decay`、`sched.*` | `--set optim.layer_decay=0.8` |
| E 凍結 | `freeze.mode`：`none`／`decoder_only`／`partial` | `--set freeze.mode='"partial"' freeze.trainable_last_blocks=4` |

可訓練參數量（ViT-S，實測）：全部微調 24,785,089｜只訓練解碼器 2,728,513｜partial 最後 4 個 block 9,830,209｜LoRA r=8 (q,v) 2,875,969。

## 3. 預設設定（第 4 天鎖定前可討論）

| 項目 | 設定 | 來源 |
|---|---|---|
| 模型 | DA V2 ViT-S 官方權重 | |
| loss | `ssi_gm`（L_ssi + 2·L_gm） | DA V2 論文；A 的 L2 |
| optimizer | AdamW，wd 0.01，編碼器 lr：**392 用 2e-6、518 用 5e-7**，解碼器 10× | DA V2 論文用 5e-6；在 FLSea 上實測較低的 lr 較好，且 518 需要比 392 更低（見下方「學習率實驗」） |
| 排程 | poly，power 0.9，無 warmup | DA V2 程式 |
| batch | 有效 batch 8；518 用 4×2 梯度累積（10 GB 顯卡放不下 8） | |
| epoch | 5 | 暫定 |
| 資料增強 | C 的 loader：resize 短邊到輸入大小＋隨機裁切成正方形 | |
| 混合精度 | bf16 | |
| 選 checkpoint | 每個 epoch 在 val 上評估，取 val per_image AbsRel 最低的存 `best.pth` | 評估協定 |

實測（RTX 3080 10 GB、bf16、假資料）：392 每步約 0.31 秒、顯存 5.0 GB；518（4×2 累積）每步約 0.63 秒、顯存 5.7 GB。

## 4. 輸出

```
outputs/<exp_name>/
  config.json        實際使用的完整 config
  env.json           機器、GPU、混合精度、torch 版本、git commit、執行指令
  train_log.jsonl    每 log_every 步：loss 各項、各組 lr、每步秒數、顯存峰值
  val_log.jsonl      每次 val 評估的全部指標
  ckpt/best.pth      val AbsRel 最佳的權重
  ckpt/last.pth      續跑用（含 optimizer／排程／亂數狀態）
  summary.json       最佳結果、參數量、速度、顯存
  eval_<split>_.../  --eval-only 的結果（metrics.json、per_image.csv、per_sequence.csv、pred/*.npy）
outputs/experiment_log.csv   每次訓練結束自動附加一列，貼到共用實驗紀錄表
```

## 5. 可重現性（已驗證）

- **同一 seed 跑兩次，log 與權重逐位元相同。** 做法：固定 seed、cuDNN 決定性模式、`CUBLAS_WORKSPACE_CONFIG`、每個 epoch 用 seed+epoch 重設資料順序與裁切。
  - DINOv2 位置編碼的 bicubic 插值在 CUDA 上沒有決定性的反向傳播，`training/determinism.py` 改用等價的矩陣乘法算梯度（forward 不變）。
  - A 的 loss 原本用 `torch.nanmedian`，bf16 下數值相同的像素很多，梯度每次落在不同像素；改成穩定排序取同一個中位數值。
- **續跑**：中斷後 `--resume`，結果和不中斷逐位元相同。
- **零樣本一致**。逐張預測沿用 E 的 `evaluation/zero_shot.py` 儲存規則。通常使用 float16，超過其有限範圍時整張保留 float32。訓練中的 val 和事後讀取 `pred/*.npy` 計分使用相同的數值。
- 不同 GPU／驅動之間不保證逐位元相同；比較表請註明機器。

## 6. 檢查指令

```bash
python -m training.make_fake_data                                   # 產生假資料
python -m training.train --config configs/train/smoke_fake.json     # 假資料跑通全流程
python -m training.determinism                                      # 插值梯度自我測試
python -m losses.sanity_check                                       # A 的 loss 測試
```

過擬合測試：`--set data.train_limit=4 data.val_on_train=true optim.epochs=800 optim.encoder_lr=2e-5 train.amp='"none"'`。

## 7. 注意

- **test 只在最後報告時跑一次**，不能拿來選模型或調參；選模型一律看 val。
- 訓練中的 val 評估用 fp32 推論，與零樣本評估同一條路徑。
- 正式消融不要設 `data.val_limit`、`train.max_steps`、`data.train_limit`。

## 學習率實驗（D，ViT-S，seed 0，5 epochs，val）

### 392（2026-12-13）

| encoder lr | 最佳 epoch | val AbsRel ⬇️ | RMSE ⬇️ | δ1 ⬆️ | 5 epoch 平均 AbsRel |
|---|---|---|---|---|---|
| 5e-6（論文） | 0 | 0.0856 | 0.2426 | 0.9272 | 0.0926 |
| **2e-6（採用）** | 3 | **0.0758** | **0.2234** | **0.9403** | **0.0789** |
| 1e-6 | 0 | 0.0787 | 0.2274 | 0.9376 | 0.0802 |

- 5e-6 在 epoch 0 之後明顯變差；2e-6、1e-6 每個 epoch 都比它好。
- 同一次訓練中，epoch 之間 val AbsRel 會上下跳約 ±0.003。單一 seed 下，差距小於約 0.005 不宜視為真的改善。
- 輸出尺度（`pred_median`）會隨訓練持續變大，lr 越小越慢（5e-6：2.9e13，2e-6：1.1e8，1e-6：2.2e5）。評估時超過 float16 上限的預測整張以 float32 保存（`evaluation.evaluate.storage_disparity`），不影響分數；表中數字是改用此規則前以「除以中位數再轉 float16」算的，兩者只差捨入誤差。
- 實驗名稱：`baseline_vits_392`（5e-6）、`lr_enc2e-6_392`、`lr_enc1e-6_392`。

### 518（2026-12-14）

| encoder lr | 最佳 epoch | val AbsRel ⬇️ | RMSE ⬇️ | δ1 ⬆️ | 5 epoch 平均 AbsRel | 最後的 `pred_median` |
|---|---|---|---|---|---|---|
| 2e-6 | 0 | 0.0822 | 0.2321 | 0.9322 | 0.0842 | 2.5e10 |
| 1e-6 | 0 | 0.0773 | 0.2219 | 0.9401 | 0.0810 | 5.0e6 |
| **5e-7（採用）** | 0 | **0.0722** | **0.2130** | **0.9462** | **0.0760** | 2.9e4 |
| 2.5e-7 | 0 | 0.0728 | 0.2174 | 0.9476 | 0.0749 | 884 |

- 518 用 2e-6 比 392 用 2e-6 差，所以 518 需要更低的 lr。從 2e-6 降到 5e-7 一路變好；再降到 2.5e-7 就不再明顯變好（最佳值差 0.0006、平均差 0.001，都在雜訊範圍內），因此採用 5e-7（依團隊規則以最佳 val AbsRel 選）。
- 518 的四種 lr 最佳值都出現在 epoch 0。連 2.5e-7 也一樣，代表這不只是 lr 太高：模型在第一個 epoch 內就取得大部分改善。
- 5e-7 的 518（0.0722）略好於 392 baseline（0.0758），差距在雜訊範圍內。
- 實驗名稱：`baseline_vits_518`（2e-6）、`lr_enc1e-6_518`、`lr_enc5e-7_518`、`lr_enc2.5e-7_518`。

### 交叉解析度檢查（val AbsRel）

| 模型 | 用 392 推論 | 用 518 推論 |
|---|---|---|
| 零樣本 | 0.1066 | 0.1039 |
| 392 訓練，lr 2e-6 | 0.0758 | 0.0757 |
| 518 訓練，lr 2e-6 | 0.0873 | 0.0822 |

- 518 推論本身沒有問題（零樣本 518 較好）；差異來自 518 的訓練。
- 同一個 seed 的資料順序相同，不同 lr 的訓練在同一個 epoch 會一起變好或變差（例如兩次 518 的 epoch 2 都約 0.087）。epoch 之間的跳動主要來自資料順序。

### 解碼器 lr 倍率與排程（392，2026-12-17）

以 392 baseline（encoder lr 2e-6、解碼器 10×、poly 0.9、無 warmup）為基準，一次只改一項。腳本：`training/d_lr_ablation.sh`。

| 實驗 | 改動 | 最佳 epoch | val AbsRel ⬇️ | RMSE ⬇️ | δ1 ⬆️ | 5 epoch 平均 AbsRel |
|---|---|---|---|---|---|---|
| `lr_enc2e-6_392`（基準） | — | 3 | **0.0758** | 0.2234 | 0.9403 | 0.0789 |
| `D_ratio5_392` | 解碼器 5× | 3 | **0.0757** | 0.2238 | 0.9435 | 0.0783 |
| `D_ratio20_392` | 解碼器 20× | 2 | 0.0827 | 0.2354 | 0.9281 | 0.0848 |
| `D_cosine_392` | cosine 排程 | 4 | 0.0788 | 0.2291 | 0.9370 | 0.0811 |
| `D_warmup_392` | warmup 500 步 | 3 | 0.0812 | 0.2315 | 0.9347 | 0.0823 |

- 5× 與 10× 差距 0.0001，在雜訊範圍內（約 ±0.005），維持 10×。
- 20× 每個 epoch 都較差，解碼器 lr 過大有害。
- cosine 與 warmup 都沒有幫助：lr 本來就小，warmup 只讓前期學得更慢。
- 結論：維持基準設定（10×、poly、無 warmup），整合實驗沿用。
- `D_ratio20_392` 中途中斷一次，從 epoch 2 結束的 checkpoint 續跑完成。

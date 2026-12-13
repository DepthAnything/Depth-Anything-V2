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
| optimizer | AdamW，wd 0.01，編碼器 lr 5e-6，解碼器 10× | DA V2 論文 |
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
- **零樣本一致**：`--eval-only` 不給權重時，預測檔與分數和 E 的 `evaluation/zero_shot.py` 逐位元相同。訓練中 val 的分數和事後用 `pred/*.npy` 重算的也相同（都用 float16 預測計分）。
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

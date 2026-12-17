# FLSea VI v5：下載與校驗

固定版本：[`viseaonlab/flsea-vi/versions/5`](https://www.kaggle.com/datasets/viseaonlab/flsea-vi/versions/5)。本專題使用原始 RGB、相同時間戳 GT 與序列 notes；不使用 Stereo 或增強版 RGB。

| 交付項目 | 檔案 |
|---|---|
| 來源版本、資料量與序列統計 | [source.json](../data_manifests/flsea_vi_v5/source.json) |
| 40,998 個檔案的 SHA-256 | [SHA256SUMS](../data_manifests/flsea_vi_v5/SHA256SUMS) |
| 8 張無有效 GT 的排除清單 | [excluded_samples.json](../data_manifests/flsea_vi_v5/excluded_samples.json) |
| Windows／Linux 校驗工具 | [verify_files.py](../tools/flsea/verify_files.py) |
| 完整資料校驗結果 | [verification.json](../data_manifests/flsea_vi_v5/verification.json) |
| 正式 train／val／test、數量與 split SHA-256 | [splits/README.md](../splits/README.md) |

以下命令在包含上述檔案的 repo 根目錄執行。資料版本以固定的 `/versions/5` 與逐檔雜湊為準。

## 1. 下載指定版本

下載範例使用 **Python 3.11+、kagglehub 1.0.3**；適用於 PowerShell 與 Linux shell：

```text
python -m pip install kagglehub==1.0.3
python -c "import kagglehub; kagglehub.dataset_download('viseaonlab/flsea-vi/versions/5', output_dir='data/flsea_vi')"
```

這會下載完整的 VI v5 來源，並解壓至 `data/flsea_vi`。完整 ZIP 約 90.12 GB，解壓後約 92.35 GB；同時保留 ZIP 與解壓資料時，建議預留 200 GB。本專題選取的檔案共約 58.53 GB。

也可從上方 **version 5** 頁面下載 ZIP 後解壓。使用 Python 3.10 時，可採此方式下載，再執行下一節的校驗工具。

資料根目錄下應直接包含 `canyons/` 與 `red_sea/`。若解壓工具另外建立了外層資料夾，`--data-root` 指向包含這兩個目錄的那一層。

下載方法依 [Kaggle 官方 kagglehub 文件](https://github.com/Kaggle/kagglehub#download-dataset)。若來源要求登入，請依官方認證流程處理；不要把 API token 或 `kaggle.json` 提交到 Git。

## 2. 核對全部檔案

校驗工具只需要 **Python 3.10+**，不需要安裝額外套件：

```text
python tools/flsea/verify_files.py --data-root data/flsea_vi --report outputs/flsea_vi_v5_verification.json
```

工具會逐檔計算 SHA-256，核對 repo 內的 `SHA256SUMS`；也會先確認清單自身的雜湊與 `source.json` 一致。標準清單涵蓋 **20,493 張 RGB、20,493 張配對 GT、12 個 notes，共 40,998 個檔案**。

成功時應有：

```json
{
  "status": "pass",
  "expected": 40998,
  "matched": 40998,
  "missing": 0,
  "mismatched": 0,
  "unreadable": 0,
  "outside_root": 0
}
```

退出碼：`0` 表示全部符合，`1` 表示缺檔、內容不符或無法讀取，`2` 表示清單／參數／報告輸出有問題。完整失敗項目列在 `--report` 指定的 JSON 中，檔名以相對路徑記錄。

完整來源內還有未選取的檔案，校驗工具會忽略它們。校驗通過確認的是本專題選取的資料內容，不代表所有來源檔案都被使用。

## 3. 套用排除清單

[`excluded_samples.json`](../data_manifests/flsea_vi_v5/excluded_samples.json) 每筆包含 `sample_id`、`image`、`depth` 與 `reason`。8 張影像的 GT 都沒有有限且大於 0 的像素，包含 Tiny Canyon 的 7 張與 Pier Path 的 1 張。

**保留原始檔案以供完整校驗，建立可用樣本清單時排除這 8 對。** 不需要刪除 TIFF，也不要補洞後把它們當成有效 GT。

- 原始精確配對：20,493 對。
- 排除：8 對。
- 可用：20,485 對。

排除清單用於資料可用性篩選；[正式專題 split v1](../splits/README.md) 已套用這 8 筆排除，分成 train 18,014 對、val 951 對、test 1,520 對。直接使用已提交的 split，不要自行隨機重切。

## 4. 已執行的驗證

- 固定版本下載：以 kagglehub 1.0.3 實際下載 1 張 RGB、1 張 GT 與 1 個 notes，三者 SHA-256 均與清單一致。
- 完整資料：使用同一支 `verify_files.py` 核對全部選取檔案，結果見上方 `verification.json`。
- 排除清單：重新讀取 8 張 GT，有限且大於 0 的像素數均為 0。
- 工具測試：涵蓋正常檔案、缺檔、內容被改動、無效清單、重複項目與越界路徑。

此處沒有重新下載完整的 90 GB ZIP；固定版本下載方式以真實單檔測試，完整校驗則使用已取得的全量資料。

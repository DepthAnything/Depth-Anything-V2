#!/usr/bin/env bash
# 簡短啟動訓練。用法：
#   training/run.sh <392|518|設定檔路徑> <實驗名稱> [key=value ...]
# 例：
#   training/run.sh 518 lr_enc5e-7_518 optim.encoder_lr=5e-7
#   training/run.sh 392 freeze_partial6_392 freeze.mode='"partial"' freeze.trainable_last_blocks=6
# 輸出：outputs/<實驗名稱>/，畫面同時存到 outputs/<實驗名稱>.log。
# note 沒有指定時，自動寫成「<設定檔> + 改了哪些設定」。
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 2 ]; then
    sed -n '2,8p' "$0"
    exit 1
fi

case "$1" in
    392|518) cfg="configs/train/baseline_vits_$1.json" ;;
    *)       cfg="$1" ;;
esac
name="$2"
shift 2

# 預設用目前環境的 python；可用 PYTHON=/路徑/python 指定。
PY="${PYTHON:-python}"
if ! "$PY" -c "import torch" 2>/dev/null && [ -x /home/yen/dl-work/.venv/bin/python ]; then
    PY=/home/yen/dl-work/.venv/bin/python
fi
# 以 -- 開頭的參數（例如 --resume）直接交給 train.py，其餘當成 --set 的 key=value。
sets=(); flags=(); has_note=0
for s in "$@"; do
    case "$s" in
        --*)    flags+=("$s") ;;
        note=*) has_note=1; sets+=("$s") ;;
        *)      sets+=("$s") ;;
    esac
done
if [ $has_note -eq 0 ]; then
    args="${sets[*]}"; sets+=("note=\"$(basename "$cfg" .json) ${args//\"/}\"")
fi

# 續跑時接在舊的 log 後面，不覆蓋
tee_opt=()
for f in "${flags[@]}"; do [ "$f" = "--resume" ] && tee_opt=(-a); done

mkdir -p outputs
"$PY" -W ignore -m training.train --config "$cfg" --name "$name" "${flags[@]}" --set "${sets[@]}" 2>&1 | tee "${tee_opt[@]}" "outputs/$name.log"

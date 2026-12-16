#!/usr/bin/env bash
# D 的 lr ablation：392 上連續跑 4 組，每組只改一項，其他和 baseline_vits_392.json 相同。
# 用法（在 tmux 裡）：
#   training/d_lr_ablation.sh
# 特性：
#   - 已經跑完的組（有 summary.json）會自動跳過，中斷後重跑同一行指令就會接著跑剩下的
#   - 某一組出錯不會中斷整批，最後會列出每組成功或失敗
#   - 每組的畫面輸出存在 outputs/<實驗名稱>.log
# 測試用：BASE=<設定檔> EXTRA="train.max_steps=2" SUFFIX=_test training/d_lr_ablation.sh
set -uo pipefail
cd "$(dirname "$0")/.."

BASE="${BASE:-392}"
EXTRA="${EXTRA:-}"
SUFFIX="${SUFFIX:-}"

# 名稱|要改的設定（空格分隔）
RUNS=(
  "D_ratio5_392|optim.decoder_lr_mult=5"
  "D_ratio20_392|optim.decoder_lr_mult=20"
  "D_cosine_392|sched.type=\"cosine\""
  "D_warmup_392|sched.warmup_steps=500"
)

# 讀出 output_root，用來判斷哪些組已經跑完
case "$BASE" in 392|518) cfg="configs/train/baseline_vits_$BASE.json" ;; *) cfg="$BASE" ;; esac
root=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('output_root','outputs'))" "$cfg")

declare -a STATUS
start_all=$(date +%s)
for item in "${RUNS[@]}"; do
  name="${item%%|*}$SUFFIX"
  sets="${item#*|}"
  if [ -f "$root/$name/summary.json" ]; then
    echo "=== 跳過 $name（已經有 summary.json）"
    STATUS+=("$name  已完成（跳過）")
    continue
  fi
  echo "=== $(date '+%m/%d %H:%M') 開始 $name：$sets $EXTRA"
  t0=$(date +%s)
  # 沒有 summary.json 但資料夾存在 = 上次中途停掉，加 --resume 從 last.pth 接著跑
  resume=""
  [ -f "$root/$name/ckpt/last.pth" ] && resume="--resume"
  # shellcheck disable=SC2086
  if bash training/run.sh "$BASE" "$name" $sets $EXTRA $resume ; then
    STATUS+=("$name  成功（$(( ($(date +%s) - t0) / 60 )) 分鐘）")
  else
    STATUS+=("$name  失敗，看 outputs/$name.log")
  fi
done

echo
echo "=== 全部結束，共 $(( ($(date +%s) - start_all) / 60 )) 分鐘"
printf '  %s\n' "${STATUS[@]}"

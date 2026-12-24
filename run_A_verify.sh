#!/usr/bin/env bash
# A 的本地驗證：用「目前的」lbm_func.py 跑兩個案例，結果存成 lbm_A_<標籤>_nu<ν>.npz（放在 repo 根目錄）。
# 用法（在 repo）：bash run_A_verify.sh orig       # 補丁「未套用」時跑
#                  bash run_A_verify.sh patched    # 補丁「已套用」時跑
# 案例：粗網格 94×74（入口 1..60 節點）、ν=0.1（Re≈91，跑 30 s）與 ν=0.01（Re≈914，跑 25 s）。
# 估計耗時（你的機器約 5.5 ms／步）：ν=0.1 約 4 分鐘、ν=0.01 約 3.5 分鐘，一次共約 8 分鐘。
cd "${REPO:-/mnt/c/junior-1/VMlab/OpenHOMELBM}" || { echo "找不到 repo，請設 REPO=..."; exit 1; }
TAG=${1:-}; [ "$TAG" = "orig" ] || [ "$TAG" = "patched" ] || { echo "用法：bash run_A_verify.sh orig|patched"; exit 1; }
ST=$(python patch_outflow_only.py status); echo "$ST"
case "$TAG" in
  orig)    echo "$ST" | grep -q "未套用" || { echo "⚠ 標籤是 orig，但補丁已套用。請先 python patch_outflow_only.py revert"; exit 1; } ;;
  patched) echo "$ST" | grep -q "已套用" || { echo "⚠ 標籤是 patched，但補丁還沒套用。請先 python patch_outflow_only.py apply"; exit 1; } ;;
esac
for spec in "0.1 30" "0.01 25"; do
  set -- $spec; nu=$1; tmax=$2; name="lbm_A_${TAG}_nu${nu}"
  echo "══ $name（ν=$nu，跑到 ${tmax} s）"
  python tools/lbm_hotaisle.py --n-inlet 60 --inlet-extra 0.5 --nu "$nu" --max-time-s "$tmax" --window 2000 --out "$name" 2>&1 | grep -E "【收斂|最接近穩態|最大速度"
done

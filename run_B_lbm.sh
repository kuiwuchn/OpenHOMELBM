#!/usr/bin/env bash
# B：LBM 部分（在 OpenHOMELBM 的 repo 裡跑，要有 tools/lbm_hotaisle.py）。
# 用法：bash run_B_lbm.sh coarse    # 粗網格 94×74，Re 23 與 46（估計各約 1～2 分鐘）
#       bash run_B_lbm.sh fine      # 細網格 187×147（估計約 7 分鐘與 16 分鐘；建議放著跑）
#       bash run_B_lbm.sh all       # 兩個都跑
# 每個案例的完整輸出存在 lbm_B_logs/<名稱>.log，結果存在 <名稱>.npz（放在目前資料夾）；名稱結尾 _R2 ＝入口節點 1..n 的一致規則。
cd "${REPO:-/mnt/c/junior-1/VMlab/OpenHOMELBM}" || { echo "找不到 repo，請設 REPO=..."; exit 1; }
MAXT=${MAXT:-40}; NUS=${NUS:-"0.4 0.2"}; mkdir -p lbm_B_logs
run() {   # run <網格標籤 c|f> <入口高度 2.2 m 分幾格> <ν>：Δx = 2.2/格數（精確值），入口範圍 = 節點 1..格數（入口通量剛好 2.2 m × 2.68 m/s）
  local tag=$1 n=$2 nu=$3 name="lbm_nu${3}_${1}_R2"
  echo "══ LBM $name（入口 $n 格，ν=$nu）"
  python tools/lbm_hotaisle.py --n-inlet "$n" --inlet-extra 0.5 --nu "$nu" --max-time-s "$MAXT" --window 2000 --out "$name" 2>&1 | tee "lbm_B_logs/$name.log" | grep -E "LBM 切面|【收斂|最接近穩態|最大速度|通量"
}
case "${1:-coarse}" in
  coarse) for nu in $NUS; do run c 60 "$nu"; done ;;
  fine)   for nu in $NUS; do run f 120 "$nu"; done ;;
  all)    for nu in $NUS; do run c 60 "$nu"; done; for nu in $NUS; do run f 120 "$nu"; done ;;
  *) echo "用法：bash run_B_lbm.sh coarse|fine|all"; exit 1 ;;
esac

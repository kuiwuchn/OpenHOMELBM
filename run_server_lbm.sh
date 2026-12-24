#!/usr/bin/env bash
# 機箱實驗（第二版：機箱在地板上，水平 2.0 m × 高 2.2 m，置中）：LBM 部分（在 OpenHOMELBM 的 repo 裡跑）。
# 用法：bash run_server_lbm.sh coarse   # 粗網格 Δx=0.04055 m（85×67 節點），ν=0.4、0.2、0.1
#       bash run_server_lbm.sh fine     # 細網格 Δx=0.020275 m（169×133 節點），ν=0.4、0.2（建議放著跑）
#       bash run_server_lbm.sh all      # 全部
# 條件：通道 3.4062×2.6763 m（＝84×66 個粗格）；入口＝粗 54、細 108 個節點（都是 2.19 m，少約 0.45%；--inlet-extra 0）；機箱 x 0.7031～2.7031 m、z 0～2.2 m（底邊在地板）；入口 2.2 m；U_LBM=0.03；
#       出口＝固定密度＋只准流出（需要已套用 patch_outflow_only.py）。
# 結果存成 lbm_srv2_c_nu<ν>.npz（粗）與 lbm_srv2_f_nu<ν>.npz（細）；每個案例的完整輸出在 lbm_srv2_logs/。
cd "${REPO:-/mnt/c/junior-1/VMlab/OpenHOMELBM}" || { echo "找不到 repo，請設 REPO=..."; exit 1; }
ST=$(python patch_outflow_only.py status); echo "$ST"; echo "$ST" | grep -q "已套用" || { echo "⚠ 「只准流出」補丁還沒套用，這組實驗的預期結果是在套用的情況下得到的。請先 python patch_outflow_only.py apply"; exit 1; }
MAXT=${MAXT:-40}; mkdir -p lbm_srv2_logs
RECT="0.70310,2.70310,0,2.2"
run() {   # run <c|f> <Δx> <視窗步數> <ν>
  local tag=$1 dx=$2 win=$3 nu=$4 name="lbm_srv2_${1}_nu${4}"
  echo "══ LBM $name（Δx=$dx、收斂視窗 $win 步、ν=$nu）"
  python tools/lbm_hotaisle.py --dx "$dx" --inlet-extra 0 --exact-coords --server-rect "$RECT" --u-lbm 0.03 --nu "$nu" --max-time-s "$MAXT" --window "$win" --out "$name" > "lbm_srv2_logs/$name.log" 2>&1
  local rc=$?
  grep -E "機箱（指定）|LBM 切面|【收斂|最接近穩態|最大速度" "lbm_srv2_logs/$name.log"
  [ $rc -ne 0 ] && { echo "⚠ 失敗（結束碼 $rc），log 最後 15 行："; tail -n 15 "lbm_srv2_logs/$name.log"; }
}
NUS_C=${NUS_C:-"0.4 0.2 0.1"}; NUS_F=${NUS_F:-"0.4 0.2"}
case "${1:-coarse}" in
  coarse) for nu in $NUS_C; do run c 0.04055 3000 "$nu"; done ;;
  fine)   for nu in $NUS_F; do run f 0.020275 6000 "$nu"; done ;;
  all)    for nu in $NUS_C; do run c 0.04055 3000 "$nu"; done; for nu in $NUS_F; do run f 0.020275 6000 "$nu"; done ;;
  *) echo "用法：bash run_server_lbm.sh coarse|fine|all"; exit 1 ;;
esac

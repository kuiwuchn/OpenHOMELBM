#!/usr/bin/env bash
# 機箱實驗（地板上 2.0×2.2 m）從頭到尾一次跑完：OpenFOAM 三個穩態案例 → LBM 粗網格三個、細網格兩個 → 比較。
# 用法：先進入 (dreamer) 環境，然後： bash run_server_all.sh
#   DRY=1 bash run_server_all.sh     只印出會執行的指令，不執行
#   SKIP_FINE=1 bash run_server_all.sh   先不跑細網格（約省 15 分鐘）
# 路徑預設（不一樣就在指令前面加）：REPO=/mnt/c/junior-1/VMlab/OpenHOMELBM  OFRUN=~/OpenFOAM/luminer-14/run  OFENV=/opt/openfoam14/etc/bashrc
# 需要的檔案：OFRUN 裡有 run_hotaisle_case.sh、make_foam_case.py、analyze_hotaisle.py、compare_server.sh；REPO 裡有 run_server_lbm.sh、patch_outflow_only.py（已套用）、tools/lbm_hotaisle.py、tools/compare_hotaisle.py
# 估計總耗時（以你之前的速度推算，沒量過）：OpenFOAM 約 6～9 分鐘、LBM 粗網格約 4 分鐘、細網格約 14～16 分鐘。
REPO=${REPO:-/mnt/c/junior-1/VMlab/OpenHOMELBM}; OFRUN=${OFRUN:-$HOME/OpenFOAM/luminer-14/run}; OFENV=${OFENV:-/opt/openfoam14/etc/bashrc}
run() { echo "▶ $*"; [ "${DRY:-0}" = "1" ] || "$@"; }
T0=$(date +%s); stamp() { echo "── $1（已過 $(( ($(date +%s) - T0) / 60 )) 分鐘）"; }
echo "▶ run_server_all.sh 開始 $(date +%T)"
if [ -z "${WM_PROJECT_DIR:-}" ] && [ "${DRY:-0}" != "1" ]; then
  if [ "${AUTO_SOURCE:-0}" = "1" ] && [ -f "$OFENV" ]; then echo "載入 OpenFOAM 環境 $OFENV …（在 WSL 可能要等一兩分鐘，沒有輸出是正常的）"; source "$OFENV"
  else echo "⚠ 這個終端機還沒載入 OpenFOAM 環境。請先自己執行： source $OFENV"; echo "  （在你的 WSL 上這一步可能要等一兩分鐘，等到出現提示字元再回來跑這個腳本；不要在腳本裡載入，會看起來像卡住）"; exit 1; fi
fi
cd "$OFRUN" || { echo "找不到 $OFRUN"; exit 1; }
for nu in 0.4 0.2 0.1; do
  stamp "OpenFOAM ν=$nu"
  GEN_ARGS="--width 3.40620 --height 2.67630 --inlet-height 2.2 --obstacles 0.70310,2.70310,0,2.2" NU=$nu DIV=linearUpwind run bash run_hotaisle_case.sh steady 0.01 10000 foundation hs_srv2_nu$nu 2>&1 | grep -E "Mesh OK|結束碼|converged|失敗|找不到"
done
cd "$REPO" || { echo "找不到 $REPO"; exit 1; }
stamp "LBM 粗網格"; REPO="$REPO" run bash run_server_lbm.sh coarse
[ "${SKIP_FINE:-0}" = "1" ] || { stamp "LBM 細網格"; REPO="$REPO" run bash run_server_lbm.sh fine; }
stamp "比較"; cd "$OFRUN" && REPO="$REPO" OFRUN="$OFRUN" run bash compare_server.sh
echo "完成。請把 $OFRUN/server_results.txt 整份貼回來，另外貼上面印出的 OpenFOAM 疊代次數與 LBM 的【收斂】【最大速度】行。"

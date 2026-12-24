#!/usr/bin/env bash
# 耗時量測（機箱案例）：先檢查電腦速度是否正常，再量測，最後再檢查一次速度有沒有中途變慢。
# 請先：接上電源、Windows 電源模式設「最佳效能」、關掉其他吃資源的程式，進入 (dreamer) 環境。
# 用法： bash run_timing_server.sh
#   WITH_TRANSIENT=1 bash run_timing_server.sh   另外量 OpenFOAM 暫態（格距 0.02 m、跑到 4.1 s），做同樣「走物理時間」的比較（多約 2～4 分鐘，沒量過）
#   FORCE=1 bash run_timing_server.sh            速度檢查沒過也照跑（結果會標「不可信」）
#   QUICK=1 bash run_timing_server.sh            只驗證流程（每個案例都縮很短，數字不能用）
# 路徑預設（不一樣就在指令前面加）：REPO=/mnt/c/junior-1/VMlab/OpenHOMELBM  OFRUN=~/OpenFOAM/luminer-14/run  OFENV=/opt/openfoam14/etc/bashrc
# 速度檢查的參考（你之前接電源時量到的）：LBM 5.28～5.41 ms／步（94×74 節點）；OpenFOAM 穩態 13～14 s（Re 23 細網格 586 次疊代）；比參考慢超過 20% 就視為偏慢。
# 估計總耗時（正常速度下，沒量過）：約 20～25 分鐘。
REPO=${REPO:-/mnt/c/junior-1/VMlab/OpenHOMELBM}; OFRUN=${OFRUN:-$HOME/OpenFOAM/luminer-14/run}; OFENV=${OFENV:-/opt/openfoam14/etc/bashrc}
DIALECT=${DIALECT:-foundation}; LBM_REF=${LBM_REF:-5.4}; OF_REF=${OF_REF:-14}; TOLR=${TOLR:-1.20}; OUT=${OUT:-$OFRUN/timing_server.txt}
if [ "${QUICK:-0}" = "1" ]; then LBM_T="0.3"; OF_IT=60; WIN_C=300; WIN_F=600; else LBM_T="40"; OF_IT=10000; WIN_C=3000; WIN_F=6000; fi
if [ -z "${WM_PROJECT_DIR:-}" ]; then [ -f "$OFENV" ] && source "$OFENV" || { echo "⚠ 找不到 $OFENV，請先自己載入 OpenFOAM 環境"; exit 1; }; fi
GEN='--width 3.40620 --height 2.67630 --inlet-height 2.2 --obstacles 0.70310,2.70310,0,2.2'
RECT="0.70310,2.70310,0,2.2"; : > "$OUT"; say() { echo "$@" | tee -a "$OUT"; }
lbm_ms() { grep -o "（[0-9.]*  *ms／步）\|（[0-9.]* ms／步）" "$1" | tail -1 | grep -o "[0-9.]*"; }
speed_check() {   # 回傳「LBM 每步 ms」「OpenFOAM 秒」兩個數字到 SPD_L、SPD_O
  ( cd "$REPO" && python tools/lbm_hotaisle.py --n-inlet 60 --inlet-extra 0.5 --nu 0.1 --max-time-s 1.37 --window 2000 --out bench_speed > bench_speed.log 2>&1 ); SPD_L=$(lbm_ms "$REPO/bench_speed.log")
  ( cd "$OFRUN" && rm -rf hs_speedcheck && NU=0.4 DIV=linearUpwind bash run_hotaisle_case.sh steady 0.01875 10000 $DIALECT hs_speedcheck > hs_speedcheck.out 2>&1 ); SPD_O=$(grep -o "耗時 [0-9]* 秒" "$OFRUN/hs_speedcheck.out" | head -1 | grep -o "[0-9]*")
  [ -n "$SPD_L" ] && [ -n "$SPD_O" ] || { say "⚠ 速度檢查沒有取得數字（LBM：${SPD_L:-無}、OpenFOAM：${SPD_O:-無}）；看 $REPO/bench_speed.log 與 $OFRUN/hs_speedcheck.out"; return 2; }
  python - "$SPD_L" "$SPD_O" "$LBM_REF" "$OF_REF" "$TOLR" << 'PY'
import sys; l,o,lr,orf,t=map(float,sys.argv[1:6]); ok=l<=lr*t and o<=orf*t
print(f"  LBM {l:.2f} ms／步（參考 {lr}）、OpenFOAM {o:.0f} s（參考 {orf:.0f}）→ {'正常' if ok else '偏慢'}"); sys.exit(0 if ok else 1)
PY
}
say "══ 速度檢查（量測前）"; speed_check > "$OUT.tmp" 2>&1; PRE=$?; tee -a "$OUT" < "$OUT.tmp"; PRE_L=$SPD_L; PRE_O=$SPD_O
if [ "$PRE" != "0" ] && [ "${FORCE:-0}" != "1" ] && [ "${QUICK:-0}" != "1" ]; then say "電腦速度偏慢，先不量測。請確認接上電源、電源模式是「最佳效能」、關掉其他程式，等一兩分鐘後重跑；仍要硬跑請加 FORCE=1。"; exit 1; fi
say ""; say "══ 量測"; mkdir -p "$REPO/timing_logs"; ROWS=()
lbm_case() {   # lbm_case <名稱> <Δx> <視窗> <ν>
  local nm=$1 dx=$2 win=$3 nu=$4; ( cd "$REPO" && python tools/lbm_hotaisle.py --dx "$dx" --inlet-extra 0 --exact-coords --server-rect "$RECT" --u-lbm 0.03 --nu "$nu" --max-time-s "$LBM_T" --window "$win" --out "timing_$nm" > "timing_logs/$nm.log" 2>&1 )
  local steps=$(grep -o "：[0-9]* 步（" "$REPO/timing_logs/$nm.log" | tail -1 | grep -o "[0-9]*"); local wall=$(grep -o "耗時 [0-9.]* 秒" "$REPO/timing_logs/$nm.log" | tail -1 | grep -o "[0-9.]*"); local ms=$(lbm_ms "$REPO/timing_logs/$nm.log")
  ROWS+=("LBM $nm|$steps 步|$wall|$ms ms／步"); say "  LBM $nm：$steps 步，$wall s，$ms ms／步"
}
measure() {
for nu in 0.4 0.2 0.1; do lbm_case "粗網格 ν=$nu" 0.04055 $WIN_C $nu; done
for nu in 0.4 0.2; do lbm_case "細網格 ν=$nu" 0.020275 $WIN_F $nu; done
of_case() {   # of_case <名稱> <ν> <格距> <模式> <結束> <資料夾>
  local nm=$1 nu=$2 dx=$3 mode=$4 endv=$5 dir=$6; ( cd "$OFRUN" && rm -rf "$dir" && GEN_ARGS="$GEN" NU=$nu DIV=linearUpwind bash run_hotaisle_case.sh $mode $dx $endv $DIALECT "$dir" > "$dir.timing.out" 2>&1 )
  local wall=$(grep -o "耗時 [0-9]* 秒" "$OFRUN/$dir.timing.out" | head -1 | grep -o "[0-9]*"); local its=$(grep -o "converged in [0-9]* iterations" "$OFRUN/$dir.timing.out" | head -1 | grep -o "[0-9]*"); local clk=$(grep -o "ClockTime = [0-9]* s" "$OFRUN/$dir"/log.* 2>/dev/null | tail -1 | grep -o "[0-9]* s")
  ROWS+=("OpenFOAM $nm|${its:-—} 次疊代|$wall|ClockTime ${clk:-—}"); say "  OpenFOAM $nm：${its:-—} 次疊代，$wall s（log 的 ClockTime ${clk:-—}）"
}
for nu in 0.4 0.2 0.1; do of_case "穩態 ν=$nu（格距 0.01 m，47120 格）" $nu 0.01 steady $OF_IT hs_timing_srv2_nu$nu; done
of_case "穩態 ν=0.4（格距 0.02 m，流體格數和 LBM 細網格的流體節點相近）" 0.4 0.02 steady $OF_IT hs_timing_srv2_dx02_nu0.4
[ "${WITH_TRANSIENT:-0}" = "1" ] && of_case "暫態 ν=0.4（格距 0.02 m，跑到 4.1 s）" 0.4 0.02 transient 4.1 hs_timing_srv2_tr_nu0.4
}
[ "${ONLY_CHECK:-0}" = "1" ] || measure
say ""; say "══ 速度檢查（量測後）"; speed_check > "$OUT.tmp" 2>&1; POST=$?; tee -a "$OUT" < "$OUT.tmp"; rm -f "$OUT.tmp"
RES=$(python - "$PRE_L" "$PRE_O" "$SPD_L" "$SPD_O" << 'PY'
import sys; a,b,c,d=map(float,sys.argv[1:5]); r1=c/a; r2=d/b
print("可信" if max(r1,r2)<=1.15 and min(r1,r2)>=0.87 else f"不可信（量測前後速度差：LBM ×{r1:.2f}、OpenFOAM ×{r2:.2f}）")
PY
)
[ "${PRE}" != "0" ] && RES="不可信（量測前電腦就偏慢；速度檢查要先過才算數）"
say ""; say "══ 彙整（${RES}）"; printf "%s\n" "${ROWS[@]}" | tee -a "$OUT"; say ""; say "請把 $OUT 整份貼回來。"

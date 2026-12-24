#!/usr/bin/env bash
# E1.5.5 影片素材：完整重跑（LBM n = 60、入口 60 節點、不夾制、KEEP 0.8；OpenFOAM 同 Δt、同格距），兩邊每 100 步存一次整個場，
# 最後畫出影片與圖片。所有參數都是 E1.5.5 實驗用過的值。
# 用法：
#   1. 先 source 你平常用的 OpenFOAM 14 環境（讓 blockMesh、foamRun 找得到）
#   2. cd 到你平常放 tools/、make_foam_case.py、foam_dynamic.py、hs_common.py 的資料夾（也就是跑過 E1.5.5 的那個資料夾）
#   3. 把本檔與 make_e155_viz.py 放進同一個資料夾，然後：  bash run_e155_movie.sh
#   只想重做影片（資料已經有）：  SKIP_RUN=1 bash run_e155_movie.sh
set -e
DT=6.84079602e-4        # 兩邊共同的時間步長（s）
END=6.84079602          # 10000 步
DX=0.03666666667        # 2.2 / 60（m）
LBM_OUT=al_lbm_ie5_movie
FOAM_OUT=al_foam_movie

if [ "${SKIP_RUN:-0}" != "1" ]; then
  # ── 1. LBM（約和 E1.5.5 同樣的時間；每 10 步記探針，每 100 步存整個場）──
  HOME_OUTFLOW_ONLY=1 HOME_BULK_KEEP=0.8 python tools/lbm_hotaisle.py \
      --n-inlet 60 --inlet-extra 0.5 --exact-coords --u-lbm 0.05 --nu 0.01 \
      --ramp-type smoothstep --ramp-s 1.0 --max-time-s "$END" --tol 0 --window 2000 \
      --series-every 10 --snap-every 100 --out "$LBM_OUT"

  # ── 2. OpenFOAM（暫態，Δt 與 LBM 相同，每 100 步寫一次 U、p）──
  cd ~/OpenFOAM/luminer-14/run
  python make_foam_case.py --out "$FOAM_OUT" --mode transient --dx "$DX" --end-time "$END" \
      --dialect foundation --div-scheme linearUpwind --nu 0.01
  python foam_dynamic.py "$FOAM_OUT" --ramp-s 1.0 --dt "$DT" --end-time "$END" --every 10 --write-steps 100 \
      --probes "1.6868,1.3193;0.8434,1.3193;1.6868,2.4186;0.33,1.0627"
  ( cd "$FOAM_OUT" && blockMesh > log.blockMesh 2>&1 && foamRun > log.foamRun 2>&1 )
fi

# ── 3. 影片與圖片 ──
cd ~/OpenFOAM/luminer-14/run
python make_e155_viz.py --lbm "${LBM_OUT}_snaps.npz" --foam "$FOAM_OUT" --out e155_movie \
    --fps 20 --arrow-step 4 --png-times 0.68,1.37,2.05,3.42,6.84
echo "完成。影片：e155_movie.mp4；圖片：e155_movie_t*.png"

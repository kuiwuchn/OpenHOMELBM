#!/usr/bin/env bash
# 暖啟動與入口升速形狀的實驗（在 repo 根目錄跑；需要「只准流出」補丁已套用）。
# 用法： bash run_ramp_test.sh e1     暖啟動：機箱、細網格、ν=0.4，從零開始 vs 粗網格結果內插（需要 lbm_srv2_c_nu0.4.npz）；約 10～12 分鐘
#       bash run_ramp_test.sh e2     升速形狀：無機箱、粗網格、ν=0.1（Re≈91），線性 1 s／4 s 與 smoothstep 1 s／4 s；約 10～15 分鐘
#       bash run_ramp_test.sh e4     更慢的 smoothstep 升速（8 s 與 16 s），ν=0.05、0.01，各跑到 34 s／42 s；約 25～30 分鐘
#       bash run_ramp_test.sh e5     「達標後繼續跑」：smoothstep 8 s／16 s 在 ν=0.05、smoothstep 8 s 在 ν=0.01 都不因收斂而停止，跑滿 42 s，看後段會不會長大（--tol 0）；約 17 分鐘
#       bash run_ramp_test.sh e6     不穩定是壓力波（LBM 的可壓縮性）還是真實流動？ν=0.01、smoothstep 8 s、跑滿 42 s，U_LBM=0.05 對 0.1（壓力波速差 2 倍），各量最後 4000 步的振盪週期；約 8～10 分鐘
#       bash run_ramp_test.sh e3     同上但 ν=0.05、0.01（Re≈183、914），線性 1 s 與 smoothstep 4 s；約 15～20 分鐘；另外機箱 ν=0.1 的 smoothstep 4 s
# 結果檔：e1_*.npz、e2_*.npz、e3_*.npz；每個的完整輸出在 ramp_logs/。最後印出彙整表（--foam 想算全場差的話，先用 summarize_ramp.py 另外指定）。
cd "${REPO:-/mnt/c/junior-1/VMlab/OpenHOMELBM}" || { echo "找不到 repo，請設 REPO=..."; exit 1; }
ST=$(python patch_outflow_only.py status); echo "$ST"; echo "$ST" | grep -q "已套用" || { echo "⚠ 「只准流出」補丁還沒套用（python patch_outflow_only.py apply）"; exit 1; }
mkdir -p ramp_logs; RECT="0.70310,2.70310,0,2.2"
run() { local name=$1; shift; echo "▶ $name  [$(date +%T)]（每個案例要幾分鐘，沒有進度條；另開終端機 tail -f $(pwd)/ramp_logs/$name.log 可以看進度，有 --trace 的案例才有）"; python tools/lbm_hotaisle.py "$@" --out "$name" > "ramp_logs/$name.log" 2>&1; grep -E "暖啟動|【收斂|最大速度" "ramp_logs/$name.log"; }
case "${1:-}" in
  e1) [ -f lbm_srv2_c_nu0.4.npz ] || { echo "⚠ 找不到 lbm_srv2_c_nu0.4.npz（先 bash run_server_lbm.sh coarse）"; exit 1; }
      S="--dx 0.020275 --inlet-extra 0 --exact-coords --server-rect $RECT --u-lbm 0.03 --nu 0.4 --max-time-s 40 --window 3000"
      run e1_zero $S; run e1_warm $S --init-from lbm_srv2_c_nu0.4.npz
      python summarize_ramp.py e1_zero.npz:從零開始 e1_warm.npz:暖啟動 --times 6 9 12 15 ;;
  e2) for spec in "lin1 ramp 1" "lin4 ramp 4" "sm1 smoothstep 1" "sm4 smoothstep 4"; do set -- $spec; run e2_$1 --n-inlet 60 --inlet-extra 0.5 --nu 0.1 --max-time-s 25 --window 2000 --ramp-type $2 --ramp-s $3 --trace; done
      python summarize_ramp.py e2_lin1.npz:線性1s e2_lin4.npz:線性4s e2_sm1.npz:smoothstep1s e2_sm4.npz:smoothstep4s ;;
  e3) for nu in 0.05 0.01; do for spec in "lin1 ramp 1" "sm4 smoothstep 4"; do set -- $spec; run e3_nu${nu}_$1 --n-inlet 60 --inlet-extra 0.5 --nu $nu --max-time-s 25 --window 2000 --ramp-type $2 --ramp-s $3 --trace; done; done
      run e3_srv_sm4 --dx 0.04055 --inlet-extra 0 --exact-coords --server-rect $RECT --u-lbm 0.03 --nu 0.1 --max-time-s 40 --window 3000 --ramp-type smoothstep --ramp-s 4
      for nu in 0.05 0.01; do echo "── ν=$nu"; python summarize_ramp.py e3_nu${nu}_lin1.npz:線性1s e3_nu${nu}_sm4.npz:smoothstep4s; done
      echo "── 機箱 ν=0.1（線性 1 s 的基準是先前的 lbm_srv2_c_nu0.1.npz）"; python summarize_ramp.py lbm_srv2_c_nu0.1.npz:線性1s e3_srv_sm4.npz:smoothstep4s ;;
  e4) for nu in 0.05 0.01; do for spec in "sm8 8 34" "sm16 16 42"; do set -- $spec; run e4_nu${nu}_$1 --n-inlet 60 --inlet-extra 0.5 --nu $nu --max-time-s $3 --window 2000 --ramp-type smoothstep --ramp-s $2 --trace; done; done
      for nu in 0.05 0.01; do args=(); for spec in "e3_nu${nu}_lin1:線性1s" "e3_nu${nu}_sm4:sm4s" "e4_nu${nu}_sm8:sm8s" "e4_nu${nu}_sm16:sm16s"; do f=${spec%%:*}; [ -f "$f.npz" ] && args+=("$f.npz:${spec##*:}"); done
        echo "── ν=$nu（e3 的線性 1 s、sm4s 若還沒跑就不會列出）"; python summarize_ramp.py "${args[@]}" --times 5 10 15 20 25 30 35 40; done ;;
  e5) for spec in "nu0.05_sm8 0.05 8" "nu0.05_sm16 0.05 16" "nu0.01_sm8 0.01 8"; do set -- $spec; run e5_$1 --n-inlet 60 --inlet-extra 0.5 --nu $2 --max-time-s 42 --window 2000 --ramp-type smoothstep --ramp-s $3 --tol 0 --trace; done
      python summarize_ramp.py e5_nu0.05_sm8.npz:ν0.05_sm8 e5_nu0.05_sm16.npz:ν0.05_sm16 e5_nu0.01_sm8.npz:ν0.01_sm8 --times 10 15 20 25 30 35 40 ;;
  e6) for spec in "u05 0.05" "u10 0.1"; do set -- $spec; run e6_nu0.01_$1 --n-inlet 60 --inlet-extra 0.5 --nu 0.01 --max-time-s 42 --window 2000 --ramp-type smoothstep --ramp-s 8 --tol 0 --u-lbm $2 --trace --probe-steps 4000; done
      for k in u05 u10; do echo "── U_LBM 的案例 $k：振盪診斷（週期的單位是步和秒）"; grep -E "振盪診斷|對照" ramp_logs/e6_nu0.01_$k.log; done
      python summarize_ramp.py e6_nu0.01_u05.npz:U_LBM=0.05 e6_nu0.01_u10.npz:U_LBM=0.1 --times 10 15 20 25 30 35 40 ;;
  *) echo "用法：bash run_ramp_test.sh e1|e2|e3|e4|e5|e6"; exit 1 ;;
esac
#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════
#  run_my_tests.sh ─ 我在自己的機器上跑過的測試（對應簡報 H2 ①「驗證狀態」）
#
#  用法（在 (dreamer) 環境、任何資料夾都可以）：
#     bash run_my_tests.sh list          只列出清單（不執行）
#     bash run_my_tests.sh fast          單元測試（不需要長時間模擬）
#     bash run_my_tests.sh sim           求解器模擬測試
#     bash run_my_tests.sh env           真實環境測試
#     bash run_my_tests.sh repro         牆位置量化的兩個重現腳本
#     bash run_my_tests.sh all           全部
#     bash run_my_tests.sh sim2d physical_config      指定幾個（用下面表格的「名稱」）
#
#  可用環境變數：
#     REPO=/mnt/c/junior-1/VMlab/OpenHOMELBM          repo 根目錄（預設就是這個）
#     REF_U=...csv REF_V=...csv                        方腔流 N=65、U=0.1 的舊結果 CSV（給 sim2d 的 t1 比對）
#
#  每個測試的完整輸出存在  <REPO>/test_logs/<時間>/<名稱>.log ，最後印出彙總表。
#
#  ── 我的機器上跑過、通過的（共 193 項檢查；部分是先前跑的）──────────────
#   名稱               預期項數   驗證什麼
#   boundary_spec         28      時間函數（七種都有手算值）、分段驗證、秒換步數
#   geometry_tools        36      形狀、多邊形、遮罩圖、SVG、STL
#   physical_config       82      單位與邊界換算、幾何解析、錯誤與警告（要給環境檔路徑）
#   boundaries_sim        18      自由滑移、ramp、移動牆、七種增益、物理 json→導出→sim2d 整條鏈
#   bc_segments            4      分段＝舊寫法、旋轉對稱、固定壓力守恆、零梯度不守恆
#   env_boundaries         9      真實環境：節點型別、時間函數、擾動、質量守恆
#   env_geometry          11      真實環境：座標、機箱＋自訂形狀、L 形房間
#   sim2d                  5      方腔流位元相同、Poiseuille、10 機箱、無 MuJoCo、圓柱
#   bench_culling          ─      剔除修正前後的速度（我量到約 1.88 倍，結果位元相同）
#   wall_position          ─      牆位置量化：單一長方形（0.40303／0.42117／0.40322）
#   server_alignment       ─      牆位置量化：我的機箱（0.15306／0.21815／0.21815，+42.53%）
#
#  ── 只在測試環境跑過、我的機器還沒跑（見檔案最下面的選用指令）──────────
#   密度漂移（diagnose_run.py）、Poiseuille 的 H=16/64 與階數、收斂指標 R、
#   C 的階數與外推（用我的 OpenFOAM／LBM 方腔流結果計算）。
#   注意：C 的 OpenFOAM v14 與 LBM 方腔流（N=33/65/129）的跑法不在這個檔案裡，
#   請依當時的指令紀錄補上。
# ════════════════════════════════════════════════════════════════════
set -u
REPO="${REPO:-/mnt/c/junior-1/VMlab/OpenHOMELBM}"
PHYS="configs/realtime_2d/datacenter2d_phys.jsonc"
ENVF="envs/lbm_datacenter/datacenter/datacenter_lbm_env.py"
REF_U="${REF_U:-}"; REF_V="${REF_V:-}"

ALL="boundary_spec geometry_tools physical_config boundaries_sim bc_segments env_boundaries env_geometry sim2d bench_culling wall_position server_alignment"
declare -A GROUP=( [fast]="boundary_spec geometry_tools physical_config"
                   [sim]="boundaries_sim bc_segments sim2d bench_culling"
                   [env]="env_boundaries env_geometry"
                   [repro]="wall_position server_alignment"
                   [all]="$ALL" )
declare -A EXPECT=( [boundary_spec]=28 [geometry_tools]=36 [physical_config]=82 [boundaries_sim]=18 [bc_segments]=4
                    [env_boundaries]=9 [env_geometry]=11 [sim2d]=5 [bench_culling]=- [wall_position]=- [server_alignment]=- )
declare -A NOTE=( [boundary_spec]="單元測試"
                  [geometry_tools]="單元測試"
                  [physical_config]="要給環境檔與設定檔路徑；不給路徑只會跑 80 項並印 [SKIP]"
                  [boundaries_sim]="需先套用 apply_E_patches.py 與 apply_E2_patches.py；t5 要找得到設定檔"
                  [bc_segments]="預設每個模擬 10000 步，要幾分鐘"
                  [env_boundaries]="--frames 1600 ＝ 8000 步（每幀 5 個 LBM 步）；預設 600 幀 ＝ 3000 步"
                  [env_geometry]="預設 1200 幀 ＝ 6000 步（L 形房間範例）"
                  [sim2d]="沒給 REF_U 時，t1 只確認「能跑」，不比對位元相同"
                  [bench_culling]="需先套用修補 D；比較剔除修正前後的毫秒／步"
                  [wall_position]="約 30 秒～2 分鐘"
                  [server_alignment]="每個位移約 2.5 分鐘（共 3 個）；太慢可加 --warm 3000 --avg 1500" )

cmd_for() {   # 印出要執行的指令（每個參數一行，方便 mapfile）
  case "$1" in
    boundary_spec)    printf '%s\n' python tools/test_boundary_spec.py ;;
    geometry_tools)   printf '%s\n' python tools/test_geometry_tools.py ;;
    physical_config)  printf '%s\n' python tools/test_physical_config.py "$ENVF" "$PHYS" ;;
    boundaries_sim)   printf '%s\n' python tools/test_boundaries_sim.py --phys "$PHYS" ;;
    bc_segments)      printf '%s\n' python tools/test_bc_segments.py ;;
    env_boundaries)   printf '%s\n' python tools/test_env_boundaries.py --frames 1600 ;;
    env_geometry)     printf '%s\n' python tools/test_env_geometry.py ;;
    sim2d)            printf '%s\n' python tools/test_sim2d.py ; [ -n "$REF_U" ] && printf '%s\n' --ref-u "$REF_U" ; [ -n "$REF_V" ] && printf '%s\n' --ref-v "$REF_V" ;;
    bench_culling)    printf '%s\n' python tools/bench_culling.py ;;
    wall_position)    printf '%s\n' python tools/check_wall_position.py ;;
    server_alignment) printf '%s\n' python tools/check_server_alignment.py --phys "$PHYS" ;;
    *) return 1 ;;
  esac
}

show_list() {
  printf '%-18s %-8s %s\n' 名稱 預期項數 指令
  for n in $ALL; do
    mapfile -t C < <(cmd_for "$n"); printf '%-18s %-8s %s\n' "$n" "${EXPECT[$n]}" "${C[*]}"
    printf '%-18s %-8s   ↳ %s\n' "" "" "${NOTE[$n]}"
  done
}

run_one() {
  local n="$1" log="$LOGDIR/$1.log"
  mapfile -t C < <(cmd_for "$n") || { echo "未知的測試名稱：$n"; return 1; }
  echo; echo "══ $n   （預期 ${EXPECT[$n]} 項）"; echo "   ${C[*]}"
  local t0; t0=$(date +%s)
  local rc
  if [[ "${EXPECT[$n]}" == "-" ]]; then
    "${C[@]}" 2>&1 | tee "$log" | grep -v -E '^(Gym|Please upgrade|Users of|See the migration|Warp|   |Module )'
    rc=${PIPESTATUS[0]}
  else
    "${C[@]}" 2>&1 | tee "$log" | grep --line-buffered -E '^\[(PASS|FAIL|SKIP|INFO)\]|Traceback|Error'
    rc=${PIPESTATUS[0]}
  fi
  local t1; t1=$(date +%s)
  local p f s; p=$(grep -c '^\[PASS\]' "$log"); f=$(grep -c '^\[FAIL\]' "$log"); s=$(grep -c '^\[SKIP\]' "$log")
  ROWS+=("$(printf '%-18s %-8s %-6s %-6s %-6s %-6s %s' "$n" "${EXPECT[$n]}" "$p" "$f" "$s" "$((t1-t0))s" "rc=$rc")")
}

main() {
  if [[ "${1:-list}" == "list" ]]; then show_list; exit 0; fi
  cd "$REPO" 2>/dev/null || { echo "找不到 repo：$REPO（請設 REPO=...）"; exit 1; }
  LOGDIR="test_logs/$(date +%Y%m%d_%H%M%S)"; mkdir -p "$LOGDIR"
  ROWS=(); local targets=()
  for a in "$@"; do
    if [[ -n "${GROUP[$a]:-}" ]]; then targets+=(${GROUP[$a]}); else targets+=("$a"); fi
  done
  for n in "${targets[@]}"; do run_one "$n"; done
  echo; echo "════════════════ 彙總（輸出存在 $REPO/$LOGDIR）════════════════"
  printf '%-18s %-8s %-6s %-6s %-6s %-6s %s\n' 名稱 預期 PASS FAIL SKIP 耗時 結束碼
  printf '%s\n' "${ROWS[@]}"
  echo "判讀：PASS 要等於預期；FAIL 必須是 0；SKIP 不為 0 代表有項目沒跑到（看該 log 裡 [SKIP] 的原因）。"
}
main "$@"

# ────────────────────────────────────────────────────────────────────
#  選用（只在測試環境跑過；你的機器還沒跑，要重現時才用，不會被上面的群組執行）
#
#  密度漂移：單一機箱、整條右邊零梯度出口，每 10000 步印一次密度範圍
#     python tools/diagnose_run.py --config configs/realtime_2d/datacenter2d_from_phys.json \
#            --ncols 1 --nrows 1 --steps 40000 --log 10000
#  同一組設定改成固定壓力出口（對照）
#     python tools/diagnose_run.py --config configs/realtime_2d/datacenter2d_from_phys.json \
#            --ncols 1 --nrows 1 --steps 40000 --log 10000 --right-pressure
#  （80000 步與 20 個機箱的數字是先前實驗的終值；要重現請把 --steps 改成 80000、
#    --ncols 改成 20，時間會長很多）
# ────────────────────────────────────────────────────────────────────

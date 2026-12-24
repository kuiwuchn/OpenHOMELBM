#!/usr/bin/env python3
"""起動 Couette 流的網格收斂：聲速縮放 vs 擴散縮放（對解析解）。放在 repo 根目錄，和 couette_lbm.py 同層。
聲速縮放：U_LBM 固定（Ma 不變），加密時 nu_LBM 隨 H 變大。
擴散縮放：nu_LBM 固定，加密時 U_LBM 隨 1/H 變小（Ma 同比例縮小）。
用法：python couette_scaling.py            （約 10～60 秒）
      python couette_scaling.py --diag      （再跑最細網格到穩態，看誤差底部；約 2～5 分鐘）
全部格子單位；誤差＝中央一排節點的速度對解析解的 RMS 差 ÷ U。
"""
import argparse, math, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from couette_lbm import run

ap = argparse.ArgumentParser(); ap.add_argument("--diag", action="store_true"); a = ap.parse_args()
td = [0.05, 0.1, 0.2]; t0 = time.time()
for label, cfg in (("聲速縮放（U_LBM=0.05 固定，nu_LBM 隨 H 變大）", [(21, 0.1, 0.05), (41, 0.2, 0.05), (81, 0.4, 0.05)]),
                   ("擴散縮放（nu_LBM=0.1 固定，U_LBM 隨 1/H 變小）", [(21, 0.1, 0.05), (41, 0.1, 0.025), (81, 0.1, 0.0125)])):
    print("\n══", label); rows = [run(ny, nu, U, td, quiet=True) for ny, nu, U in cfg]
    for k, T in enumerate(td):
        e = [r[k][2] for r in rows]; o = [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]
        print(f"  td={T:4.2f}: 誤差 H=20/40/80 = " + " / ".join(f"{x:.2e}" for x in e) + "；階數 = " + ", ".join(f"{v:.2f}" for v in o), flush=True)
if a.diag:
    print("\n══ 診斷：H=80、nu_LBM=0.1，兩種 U_LBM，誤差隨時間（看誤差底部是否與信號大小成正比）")
    for U in (0.0125, 0.05): run(81, 0.1, U, [0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
print(f"\n耗時 {time.time()-t0:.0f} s")

#!/usr/bin/env python3
"""T1.2 的因子分離：起動 Couette（沒有外力），分開 Ma 與 τ。放在 repo 根目錄，和 couette_lbm.py 同層。
--mode ma     ：固定網格與 τ，只改 U_LBM（Ma = √3·U_LBM）→ 看誤差有沒有隨 Ma 變
--mode refine ：固定 τ 與 U_LBM（Ma 與 τ 都不變），只加密網格 → 看階數
--mode both   ：兩個都做（預設）
用法：python couette_factor.py --mode both          （約 2～4 分鐘）
全部格子單位；誤差＝中央一排節點的速度對解析解的 RMS 差 ÷ U。td = ν_LBM·t/H²。
"""
import argparse, math, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from couette_lbm import run
ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["ma", "refine", "both"], default="both")
ap.add_argument("--td", type=float, nargs="+", default=[0.05, 0.1, 0.2])
ap.add_argument("--ma-ny", type=int, nargs="+", default=[21, 41]); ap.add_argument("--ma-tau", type=float, nargs="+", default=[0.8, 1.0, 1.5]); ap.add_argument("--ma-u", type=float, nargs="+", default=[0.0125, 0.025, 0.05, 0.1])
ap.add_argument("--ref-ny", type=int, nargs="+", default=[11, 21, 41, 81]); ap.add_argument("--ref-tau", type=float, nargs="+", default=[1.0, 0.8, 1.5]); ap.add_argument("--ref-u", type=float, default=0.05)
a = ap.parse_args()
if a.mode in ("ma", "both"):
    print("── 檢查 1：Ma 有沒有影響（固定網格與 τ，只改 U_LBM；相對誤差，依序是 td = " + " / ".join(f"{t:g}" for t in a.td) + "）")
    for ny in a.ma_ny:
        for tau in a.ma_tau:
            nu = (tau - 0.5) / 3; cells = []
            for U in a.ma_u:
                r = run(ny, nu, U, a.td, quiet=True); cells.append(f"U={U:<7g}" + "/".join(f"{x[2]:.1e}" for x in r))
            print(f"  ny={ny} τ={tau:g}：  " + "   ".join(cells), flush=True)
if a.mode in ("refine", "both"):
    print(f"\n── 檢查 2：固定 τ 與 U_LBM = {a.ref_u:g}（Ma 與 τ 都不變），只加密網格；相對誤差與階數")
    for tau in a.ref_tau:
        nu = (tau - 0.5) / 3; res = {ny: run(ny, nu, a.ref_u, a.td, quiet=True) for ny in a.ref_ny}
        for k, T in enumerate(a.td[:2]):
            e = [res[ny][k][2] for ny in a.ref_ny]; o = [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]
            print(f"  τ={tau:g} td={T:g}：誤差 " + " / ".join(f"{x:.2e}" for x in e) + "；階數 " + ", ".join(f"{x:.2f}" for x in o), flush=True)

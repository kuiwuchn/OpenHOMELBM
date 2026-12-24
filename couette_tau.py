#!/usr/bin/env python3
"""起動 Couette（沒有外力）在不同 τ 的誤差。放在 repo 根目錄，和 couette_lbm.py 同層。
目的：分辨「τ 相關的滑移」是壁面造成還是外力項造成：這個案例完全沒有外力。
用法：python couette_tau.py --ny 21 41 --tau 0.6 0.8 1.0 1.2 1.5 --td 0.05 0.1 0.2 0.5 1.0
輸出：每個 ny、τ 在各個 td 的誤差（對 U 的相對 RMS）。U_LBM 固定 0.05。
"""
import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from couette_lbm import run
ap = argparse.ArgumentParser()
ap.add_argument("--ny", type=int, nargs="+", default=[21, 41]); ap.add_argument("--tau", type=float, nargs="+", default=[0.6, 0.8, 1.0, 1.2, 1.5])
ap.add_argument("--td", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.5, 1.0]); ap.add_argument("--u", type=float, default=0.05)
a = ap.parse_args()
for ny in a.ny:
    print(f"── 起動 Couette，ny={ny}，U_LBM={a.u}（沒有外力）──   td： " + "  ".join(f"{t:>8g}" for t in a.td))
    for tau in a.tau:
        r = run(ny, (tau - 0.5) / 3, a.u, a.td, quiet=True)
        print(f"  τ={tau:<4g}          誤差： " + "  ".join(f"{x[2]:8.2e}" for x in r), flush=True)

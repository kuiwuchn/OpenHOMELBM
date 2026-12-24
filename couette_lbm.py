#!/usr/bin/env python3
"""起動 Couette 流（有時間相依的精確解）：LBM 對解析解。放在 repo 根目錄（和 run_*.sh 同層）。
下板（y=0）在 t=0 突然以速度 U 移動，上板（y=H）不動，初始靜止。解析解（級數）：
  u(y,t) = U(1 - y/H) - sum_{n>=1} 2U/(n*pi) * sin(n*pi*y/H) * exp(-nu*n^2*pi^2*t/H^2)
左右兩邊用零梯度（沿 x 均勻的解，零梯度剛好成立），所以不需要週期邊界。壁面在最外一圈節點上，所以 H = ny - 1。
用法：python couette_lbm.py --ny 41 --nu 0.1 --u 0.05 --td 0.05 0.1 0.2 0.5      （td = nu*t/H^2，無因次時間）
輸出：每個 td 的誤差 = 中央一排節點的速度對解析解的 RMS 差 ÷ U。全部是格子單位。
"""
import argparse, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from envs.lbm_datacenter.sim2d import LBM2D

def exact(y, H, nu, U, t, nterm=400):
    n = np.arange(1, nterm + 1)[:, None]
    return U * (1 - y / H) - np.sum(2 * U / (n * np.pi) * np.sin(n * np.pi * y / H) * np.exp(-nu * n**2 * np.pi**2 * t / H**2), axis=0)

def run(ny, nu, U, td_list, nx=8, quiet=False):
    H = ny - 1
    sim = LBM2D(nx, ny, nu, bc_type=(1, 0, 1, 0), bc_value=[(0, 0), (0, 0), (0, 0), (U, 0)])    # [左, 上, 右, 下]
    y = np.arange(ny, dtype=float); out = []; done = 0
    for td in td_list:
        t_target = int(round(td * H**2 / nu)); sim.step(t_target - done); done = t_target
        u = sim.fields()["u"][:, :, 0]
        prof = u[nx // 2, :]; ref = exact(y, H, nu, U, done)
        err = float(np.sqrt(np.mean((prof - ref) ** 2)) / U)
        xvar = float(np.max(np.abs(u[nx // 2, :] - u[2, :])) / U)          # 沿 x 是否均勻（用靠近左邊的一排比）
        out.append((td, done, err, xvar))
        if not quiet: print(f"  ny={ny:3d} nu={nu:.4f} U={U:.4f} td={td:5.2f} 步數={done:6d}  誤差(對U)={err:.3e}  x方向變化={xvar:.1e}", flush=True)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ny", type=int, default=41); ap.add_argument("--nu", type=float, default=0.1); ap.add_argument("--u", type=float, default=0.05)
    ap.add_argument("--td", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.5]); ap.add_argument("--nx", type=int, default=8)
    a = ap.parse_args(); t0 = time.time(); run(a.ny, a.nu, a.u, a.td, a.nx); print(f"耗時 {time.time()-t0:.1f} s")

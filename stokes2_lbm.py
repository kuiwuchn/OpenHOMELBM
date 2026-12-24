#!/usr/bin/env python3
"""T1.2 的 LBM 振盪壁測試（Stokes 第二問題）。放在 repo 根目錄，和 couette_lbm.py 同層。
下板速度 U·sin(ωt)，上板不動；精確解（半無限空間）u = U·e^(−y/δ)·sin(ωt − y/δ)，δ = √(2ν/ω)。取 δ = delta_frac·H，所以上板的影響約 e^(−1/delta_frac)。
壁面速度每一步用 set_boundary_velocity 更新（這就是之後動態入口用的機制）。跑 --periods 個週期後，量最後一個週期。（起動暫態每 10 個週期只衰減約 e^−3.1，所以預設 30 個週期。）
用法：
  python stokes2_lbm.py --ny 41 81 --tau 0.6 1.0 1.5                      # τ 與網格
  python stokes2_lbm.py --ny 81 --tau 1.0 --offset-scan                   # 掃「輸出對應的時間」的偏移（半步 vs 一步）
全部格子單位；誤差＝最後一個週期內、y ≤ 4δ 的速度對精確解的 RMS 差 ÷ (U/√2)。
"""
import argparse, math, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from envs.lbm_datacenter.sim2d import LBM2D

def go(ny, tau, U, nx, delta_frac, periods, wall_shift, offsets):
    nu = (tau - 0.5) / 3.0; H = ny - 1; delta = delta_frac * H; w = 2 * nu / delta**2; T = 2 * math.pi / w
    sim = LBM2D(nx, ny, nu, bc_type=(1, 0, 1, 0), bc_value=[(0, 0)] * 4); y = np.arange(ny, dtype=float)      # [左, 上, 右, 下]
    nsteps = int(round(periods * T)); Tn = int(round(T)); keep = []; t0 = time.time()
    for n in range(1, nsteps + 1):
        sim.set_boundary_velocity("bottom", U * math.sin(w * (n - 1 + wall_shift)), 0.0); sim.step(1)
        if n > nsteps - Tn and (n % max(1, Tn // 8) == 0): keep.append((n, sim.fields()["u"][:, :, 0][nx // 2, :].astype(np.float64)))
    m = y <= 4 * delta
    def err(s): return float(np.mean([np.sqrt(np.mean((u[m] - U * np.exp(-y[m] / delta) * np.sin(w * (n + s) - y[m] / delta))**2)) / (U / math.sqrt(2)) for n, u in keep]))
    return T, nsteps, {s: err(s) for s in offsets}, time.time() - t0

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ny", type=int, nargs="+", default=[41, 81]); ap.add_argument("--tau", type=float, nargs="+", default=[0.6, 1.0, 1.5]); ap.add_argument("--u", type=float, default=0.05)
    ap.add_argument("--nx", type=int, default=8); ap.add_argument("--delta-frac", type=float, default=0.1); ap.add_argument("--periods", type=int, default=30, help="跑幾個週期；起動暫態約以 exp(−3.1) 每 10 個週期衰減，10 個週期不夠（會留下約 1.4e-3 的誤差），預設 30")
    ap.add_argument("--wall-shift", type=float, default=1.0, help="壁面速度用時間 n−1+shift 更新；預設 1：壁面速度與輸出用同一個時間標籤 n（本機與測試環境的掃描都支持這個約定）；0 會多出一步的時間偏移"); ap.add_argument("--offset-scan", action="store_true")
    a = ap.parse_args(); offs = [-1.0, -0.5, 0.0, 0.5, 1.0] if a.offset_scan else [0.0]
    print(f"Stokes 第二問題；U_LBM={a.u}；δ/H={a.delta_frac}；{a.periods} 個週期；壁面速度用時間 n−1+{a.wall_shift:g}")
    rows = {}
    for tau in a.tau:
        for ny in a.ny:
            T, ns, e, dt = go(ny, tau, a.u, a.nx, a.delta_frac, a.periods, a.wall_shift, offs); rows.setdefault(tau, []).append((ny, e[0.0]))
            print(f"  ny={ny:3d} τ={tau:<4g} 週期 {T:6.0f} 步，共 {ns:6d} 步  " + ("  ".join(f"輸出當成時間 n{s:+.1f}：{v:.2e}" for s, v in e.items()) if a.offset_scan else f"相對誤差 {e[0.0]:.2e}") + f"   耗時 {dt:.0f}s", flush=True)
    print("\n階數（δ/H 固定，網格加密）：")
    for tau, lst in rows.items():
        if len(lst) > 1: print(f"  τ={tau:g}：" + "  ".join(f"ny {lst[i][0]}→{lst[i+1][0]}: {math.log2(lst[i][1]/lst[i+1][1]):.2f}" for i in range(len(lst) - 1)))

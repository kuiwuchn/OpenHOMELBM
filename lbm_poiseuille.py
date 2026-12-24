#!/usr/bin/env python3
"""T1.1 的 LBM 穩態測試（對精確解）。放在 repo 根目錄（和 couette_lbm.py 同層）。
兩個案例（都是沿 x 均勻、上下壁無滑移、左右零梯度；全部格子單位）：
  uniform：均勻外力 G 推動的 Poiseuille 流，精確解 u = G/(2ν)·y(H−y)，G = 8νU_max/H²
  sine   ：隨 y 變化的外力 f = f0·sin(πy/H)，精確解 u = f0·H²/(νπ²)·sin(πy/H)，f0 = U_max·ν·π²/H²
壁面在最外一圈節點上，所以 H = ny − 1。ν = (τ − 0.5)/3。
誤差 = 中央一排節點的速度對精確解的相對 L2 差。穩態判斷：相鄰兩段的相對變化 < --tol，或到 --max-steps。
用法範例：
  python lbm_poiseuille.py --kind uniform --ny 11 21 41 81 --tau 1.0 --umax 0.025 0.05 0.1     # 誤差底部
  python lbm_poiseuille.py --kind uniform --ny 21 --tau 0.6 1.0 1.5 --umax 0.05                 # 掃 τ
  python lbm_poiseuille.py --kind sine --ny 11 21 41 --tau 1.0 --umax 0.05                      # 階數
"""
import argparse, itertools, math, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from envs.lbm_datacenter.sim2d import LBM2D

def run(ny, tau, umax, kind, nx=8, chunk=5000, max_steps=400000, tol=1e-7):
    nu = (tau - 0.5) / 3.0; H = ny - 1; y = np.arange(ny, dtype=float)
    sim = LBM2D(nx, ny, nu, bc_type=(1, 0, 1, 0), bc_value=[(0, 0), (0, 0), (0, 0), (0, 0)])   # [左, 上, 右, 下]
    if kind == "uniform":
        G = 8 * nu * umax / H**2; sim.set_body_force(G, 0.0); ue = G / (2 * nu) * y * (H - y)
    else:
        f0 = umax * nu * math.pi**2 / H**2; sim.force_x.assign(np.tile((f0 * np.sin(math.pi * y / H)).astype(np.float32)[None, :], (nx, 1)))
        ue = f0 * H**2 / (nu * math.pi**2) * np.sin(math.pi * y / H)
    prev = None; steps = 0; t0 = time.time(); hist = []; conv = False
    while steps < max_steps:
        sim.step(chunk); steps += chunk
        u = sim.fields()["u"][:, :, 0]; col = u[nx // 2, :].astype(np.float64)
        hist.append(np.linalg.norm(col - ue) / np.linalg.norm(ue))
        if prev is not None and np.linalg.norm(col - prev) / np.linalg.norm(col) < tol: conv = True; break
        prev = col
    xvar = float(np.max(np.abs(u[nx // 2, :] - u[2, :])) / umax)
    e_in = (col - ue)[1:-1]; off = float(e_in.mean() / umax * 1e3); dev = float(np.max(np.abs(e_in - e_in.mean())) / umax * 1e3)
    pred = float((tau - 1) * (8 * umax / H**2) / umax * 1e3) if kind == "uniform" else float("nan")     # (τ−1)·G/ν ÷ U_max，均勻外力才有
    return dict(steps=steps, err=hist[-1], conv=conv, time=time.time() - t0, xvar=xvar, hist=hist, off=off, dev=dev, pred=pred)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["uniform", "sine"], default="uniform"); ap.add_argument("--ny", type=int, nargs="+", default=[21, 41])
    ap.add_argument("--tau", type=float, nargs="+", default=[1.0]); ap.add_argument("--umax", type=float, nargs="+", default=[0.05])
    ap.add_argument("--nx", type=int, default=8); ap.add_argument("--chunk", type=int, default=5000); ap.add_argument("--max-steps", type=int, default=400000)
    ap.add_argument("--tol", type=float, default=1e-6); ap.add_argument("--hist", action="store_true", help="另外印出誤差隨步數的歷史（看有沒有漂移）")
    a = ap.parse_args(); t0 = time.time()
    print(f"案例={a.kind}；nx={a.nx}；穩態判斷 tol={a.tol:g}（每 {a.chunk} 步比一次），上限 {a.max_steps} 步")
    print("  ny  τ     U_max   步數    穩態?  相對誤差    絕對誤差    x方向變化   耗時   內部節點平均偏移   偏離常數   預測(τ−1)G/ν   （後三欄單位 ×10⁻³ U_max）")
    rows = {}
    for tau, umax in itertools.product(a.tau, a.umax):
        for ny in a.ny:
            r = run(ny, tau, umax, a.kind, a.nx, a.chunk, a.max_steps, a.tol); rows.setdefault((tau, umax), []).append((ny, r["err"]))
            print(f"{ny:4d}  {tau:<4.2f}  {umax:<6g}  {r['steps']:6d}  {'是' if r['conv'] else '否'}     {r['err']:.3e}  {r['err']*umax:.2e}   {r['xvar']:.1e}    {r['time']:.0f}s    {r['off']:+8.2f}         {r['dev']:6.2f}     {('%+8.2f' % r['pred']) if r['pred']==r['pred'] else '    —   '}", flush=True)
            if a.hist: print("      誤差歷史：", " ".join(f"{h:.1e}" for h in r["hist"][:: max(1, len(r['hist']) // 8)]))
    print("\n階數 p = log2(粗誤差/細誤差)（只有在誤差高於『誤差底部』時才有意義）：")
    for (tau, umax), lst in rows.items():
        if len(lst) > 1: print(f"  τ={tau:g}, U_max={umax:g}：", "  ".join(f"ny {lst[i][0]}→{lst[i+1][0]}: {math.log2(lst[i][1]/lst[i+1][1]):.2f}" for i in range(len(lst) - 1)))
    print(f"\n總耗時 {time.time()-t0:.0f} s")
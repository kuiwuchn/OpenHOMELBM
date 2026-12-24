#!/usr/bin/env python3
"""質量守恆檢查：比較入口與水平線上的「速度通量」∫u·n 與「質量通量」∫ρu·n（每公尺深度，物理單位）。
用法：python tools/mass_check.py a.npz [b.npz ...] [--use best] [--zline 2.3 2.5]
入口＝左右邊界列、z 在 0～2.2 m 的節點（和 lbm_hotaisle.py 的 infl_L / infl_R 同樣用 Σ·Δx）。
"""
import argparse, os, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("npz", nargs="+"); ap.add_argument("--use", choices=["final", "best"], default="best"); ap.add_argument("--zline", type=float, nargs="+", default=[2.3, 2.5])
a = ap.parse_args(); print("═" * 78)
for f in a.npz:
    d = np.load(f); u = d["u_best"] if a.use == "best" else d["u"]; rho = d["rho_best"] if a.use == "best" else d["rho"]; X, Z = d["X"], d["Z"]; dx = float(d["dx"])
    m = (Z > 0) & (Z <= 2.2 + 1e-9)
    inl_u = u[0, m, 0].sum() * dx + (-u[-1, m, 0]).sum() * dx; inl_r = (rho[0, m] * u[0, m, 0]).sum() * dx + (-(rho[-1, m] * u[-1, m, 0])).sum() * dx
    print(f"{os.path.basename(f)}：Δx={dx:.5f}，ρ 範圍 {rho.min():.4f}～{rho.max():.4f}，入口邊界列平均 ρ {0.5*(rho[0, m].mean()+rho[-1, m].mean()):.4f}")
    print(f"  入口總通量：速度 ∫u {inl_u:.4f}　質量 ∫ρu {inl_r:.4f}")
    for zv in a.zline:
        j = int(np.argmin(np.abs(Z - zv))); fu = u[:, j, 1].sum() * dx; fr = (rho[:, j] * u[:, j, 1]).sum() * dx
        print(f"  z={Z[j]:.3f}：速度 ∫u {fu:.4f}（對入口 {100*(fu/inl_u-1):+.2f}%）　質量 ∫ρu {fr:.4f}（對入口 {100*(fr/inl_r-1):+.2f}%）　該線平均 ρ {rho[:, j].mean():.4f}")
print("═" * 78)

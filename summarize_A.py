#!/usr/bin/env python3
"""把 run_A_verify.sh 跑出的 .npz 整理成一張固定格式的表（請整段貼回來）。
用法（在 repo）：python summarize_A.py lbm_A_orig_nu0.1.npz lbm_A_patched_nu0.1.npz lbm_A_orig_nu0.01.npz lbm_A_patched_nu0.01.npz
"""
import sys, numpy as np
print(f"{'檔案':28s} {'收斂':4s} {'步數':>6s} {'最小收斂指標（第幾步，幾秒）':>30s} {'最終最大速度':>10s} {'最終密度範圍':>14s} {'平均密度 5s→最後':>18s}")
for f in sys.argv[1:]:
    d = np.load(f); tr = d["trace"]; u = d["u"]; rho = d["rho"]; dt = float(d["dt"])
    i5 = int(np.argmin(abs(tr[:, 1] - 5.0)))
    print(f"{f.replace('.npz', ''):28s} {'是' if bool(d['converged']) else '否':4s} {int(d['steps']):6d} {float(d['best_R']):10.2e}（{int(d['best_step'])} 步，{int(d['best_step']) * dt:5.1f} s） {np.hypot(u[..., 0], u[..., 1]).max():10.2f} {rho.min():6.3f}～{rho.max():6.3f} {tr[i5, 5]:8.4f}→{tr[-1, 5]:8.4f}")

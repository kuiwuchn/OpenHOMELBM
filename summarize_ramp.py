#!/usr/bin/env python3
"""把幾個 LBM 結果（.npz）整理成一張表：收斂與否、步數、最小收斂指標、最大速度、指定時間點的收斂指標、對 OpenFOAM 的全場差。
用法：python summarize_ramp.py e2_lin1.npz:線性1s e2_sm4.npz:smoothstep4s [--foam <OpenFOAM 案例資料夾>] [--times 5 10 15 20]
放在 repo 根目錄（會呼叫 tools/compare_hotaisle.py）。--foam 沒給就不算全場差。
"""
import argparse, pathlib, re, subprocess, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+", help="檔案:標籤"); ap.add_argument("--foam", default=""); ap.add_argument("--times", type=float, nargs="+", default=[5, 10, 15, 20]); ap.add_argument("--use", default="best")
a = ap.parse_args(); here = pathlib.Path(__file__).resolve().parent
head = f"{'標籤':16s} {'收斂':5s} {'步數':>6s} {'最小指標':>9s} {'最大速度':>8s} "; head += "".join(f"{'R@'+format(t,'g')+'s':>9s}" for t in a.times) + (f" {'全場差':>7s}" if a.foam else ""); print(head)
for r in a.runs:
    f, _, lab = r.partition(":"); d = np.load(f); R = d["R_hist"]; lab = lab or f
    umax = float(np.hypot(d["u_best"][..., 0], d["u_best"][..., 1]).max()) if "u_best" in d.files else float("nan")
    row = f"{lab:16s} {'達標' if bool(d['converged']) else '未達標':5s} {int(d['steps']):6d} {float(d['best_R']):9.2e} {umax:8.3f} "
    for t in a.times:
        row += f"{R[np.argmin(abs(R[:, 1] - t)), 2]:9.1e}" if len(R) and abs(R[np.argmin(abs(R[:, 1] - t)), 1] - t) < 1.0 else f"{'—':>9s}"
    if a.foam:
        out = subprocess.run([sys.executable, str(here / "tools" / "compare_hotaisle.py"), "--lbm", f, "--foam", a.foam, "--use", a.use], capture_output=True, text=True).stdout
        m = re.search(r"= ([0-9.]+)%", out); row += f" {m.group(1) + '%' if m else '？':>7s}"
    print(row)
print("（R@t＝最接近該物理時間的收斂指標；—＝該時間附近沒有量測，例如已經收斂停止）")

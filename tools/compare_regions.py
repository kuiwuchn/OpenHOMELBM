#!/usr/bin/env python3
"""分區比較 LBM 與 OpenFOAM（無機箱）：把全場誤差拆成「下方」「上方轉角區」「上方中央」。
用法：python tools/compare_regions.py --lbm a.npz b.npz [...] --foam <OpenFOAM案例> [--use best] [--zsplit 2.0] [--xedge 0.9]
內插與誤差定義和 compare_hotaisle.py 相同（內部節點，‖u_LBM − u_OF‖ / ‖u_OF‖）。
多個 npz 時，依序（建議由粗到細）列出每區的誤差，並算相鄰兩個之間的表觀階數。
"""
import argparse, os, pathlib, re, sys
import numpy as np
from scipy.interpolate import griddata
TRAP = getattr(np, "trapezoid", None) or np.trapz

ap = argparse.ArgumentParser()
ap.add_argument("--lbm", nargs="+", required=True); ap.add_argument("--foam", required=True)
ap.add_argument("--use", choices=["final", "best", "avg"], default="best")
ap.add_argument("--bands", default="0,0.5,1.0,1.5,2.0,2.2,2.4,2.6,9"); ap.add_argument("--fluxz", default="0.5,1.0,2.0,2.3,2.5")
ap.add_argument("--zsplit", type=float, default=2.0); ap.add_argument("--xedge", type=float, default=0.9)
a = ap.parse_args(); foam = pathlib.Path(a.foam).expanduser()

def read_U(path):
    t = open(path, encoding="utf-8", errors="ignore").read()
    m = re.search(r"internalField\s+nonuniform List<vector>\s*\n(\d+)\s*\n\(", t)
    if not m: sys.exit(f"{path}：不是 nonuniform ASCII 格式")
    n = int(m.group(1)); return np.array([[float(x) for x in v.split()] for v in re.findall(r"\(([^)]*)\)", t[m.end():])[:n]])

def cells(case):
    t = (case / "system" / "blockMeshDict").read_text(encoding="utf-8", errors="ignore")
    vs = re.search(r"vertices\s*\((.*?)\n\)\s*;", t, re.S); verts = [tuple(float(x) for x in m.split()) for m in re.findall(r"\(([^()]*)\)", vs.group(1))]
    P = []
    for m in re.finditer(r"hex\s*\(([^)]*)\)\s*\((\d+)\s+(\d+)\s+(\d+)\)", t):
        v = [int(x) for x in m.group(1).split()]; nx, ny = int(m.group(2)), int(m.group(3))
        xs = verts[v[0]][0] + (np.arange(nx) + 0.5) * (verts[v[1]][0] - verts[v[0]][0]) / nx; ys = verts[v[0]][1] + (np.arange(ny) + 0.5) * (verts[v[3]][1] - verts[v[0]][1]) / ny
        X, Y = np.meshgrid(xs, ys); P.append(np.c_[X.ravel(), Y.ravel()])
    return np.vstack(P)

dirs = sorted([d for d in os.listdir(foam) if re.fullmatch(r"[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)?", d) and d != "0"], key=float)
if not dirs: sys.exit("OpenFOAM 案例找不到時間資料夾")
UO = read_U(foam / dirs[-1] / "U")[:, :2]; PO = cells(foam)
if len(UO) != len(PO): sys.exit(f"OpenFOAM 格數 {len(UO)} ≠ blockMeshDict 重建的 {len(PO)}")
def of_at(P_, c):
    v = griddata(PO, UO[:, c], P_, method="linear"); bad = np.isnan(v)
    if bad.any(): v[bad] = griddata(PO, UO[:, c], P_[bad], method="nearest")
    return v

names = ["全部內部", f"下方 z<{a.zsplit}", f"上方 z≥{a.zsplit}", f"上方轉角區 (x<{a.xedge} 或 x>W−{a.xedge})", "上方中央"]
rows = []; extras = []
for f in a.lbm:
    d = np.load(f); key = "u_best" if a.use == "best" else ("u_avg" if a.use == "avg" else "u")
    UL = d[key]; X, Z = d["X"], d["Z"]; nx, ny = len(X), len(Z)
    XX, ZZ = np.meshgrid(X, Z, indexing="ij"); pts = np.c_[XX.ravel(), ZZ.ravel()]
    UOn = np.stack([of_at(pts, 0).reshape(nx, ny), of_at(pts, 1).reshape(nx, ny)], axis=-1)
    inner = np.zeros((nx, ny), bool); inner[1:-1, 1:-1] = True
    if "server_rect" in d.files and len(d["server_rect"]) == 4: sys.exit(f"{f}：這個 LBM 有機箱，這支腳本只處理無機箱")
    Wd = float(X[-1]); up = ZZ >= a.zsplit; corner = up & ((XX < a.xedge) | (XX > Wd - a.xedge))
    masks = [inner, inner & ~up, inner & up, inner & corner, inner & up & ~corner]
    dU2 = ((UL - UOn) ** 2).sum(-1); O2 = (UOn ** 2).sum(-1); tot = dU2[inner].sum()
    be = [float(x) for x in a.bands.split(",")]; band = []
    for lo, hi in zip(be[:-1], be[1:]):
        m = inner & (ZZ >= lo) & (ZZ < hi)
        band.append((lo, min(hi, float(Z[-1])), int(m.sum()), (np.sqrt(dU2[m].sum() / O2[m].sum()) if m.any() else float("nan")), (dU2[m].sum() / tot if m.any() else 0.0)))
    flux = []
    for zv in [float(x) for x in a.fluxz.split(",")]:
        j = int(np.argmin(np.abs(Z - zv))); flux.append((float(Z[j]), float(TRAP(UL[:, j, 1], X)), float(TRAP(UOn[:, j, 1], X))))
    extras.append((band, flux))
    rows.append((f, float(d["dx"]), float(d["tau"]), [(int(m.sum()), np.sqrt(dU2[m].sum() / O2[m].sum()), dU2[m].sum() / tot) for m in masks]))
print("═" * 78)
print(f"OpenFOAM：{a.foam}（{len(UO)} 格）；用 {a.use}；分界 z={a.zsplit} m、x 邊緣寬 {a.xedge} m")
for i, nm in enumerate(names):
    print(f"\n【{nm}】　相對誤差 ‖Δu‖/‖u_OF‖（括號：佔全場 ‖Δu‖² 的比例）")
    for f, dx, tau, r in rows: print(f"  {os.path.basename(f):38s} Δx={dx:.5f} τ={tau:.4f}  節點{r[i][0]:6d}  {r[i][1]*100:7.3f}%（{r[i][2]*100:5.1f}%）")
    for (f1, dx1, _, r1), (f2, dx2, _, r2) in zip(rows[:-1], rows[1:]):
        if dx1 != dx2 and r2[i][1] > 0 and r1[i][1] > 0:
            print(f"  → {os.path.basename(f1)} → {os.path.basename(f2)}：表觀階數 {np.log(r1[i][1] / r2[i][1]) / np.log(dx1 / dx2):+.2f}")
print("\n【沿高度分帶】各帶 ‖Δu‖/‖u_OF‖（佔全場誤差²比例）")
for k, (f, dx, tau, r) in enumerate(rows):
    print(f"  {os.path.basename(f)}")
    for lo, hi, n, e, sh in extras[k][0]: print(f"    z {lo:4.2f}～{hi:4.2f}  節點{n:5d}  {e*100:7.3f}%（{sh*100:5.1f}%）")
print("\n【水平線積分 ∫Uy dx（m²/s，每公尺深度）】LBM ｜ OpenFOAM（內插到同一組節點）；z≥2.2 的理論值 11.792")
for k, (f, dx, tau, r) in enumerate(rows):
    print(f"  {os.path.basename(f)}")
    for zv, fl, fo in extras[k][1]: print(f"    z={zv:5.3f}  {fl:8.4f} ｜ {fo:8.4f}　（差 {fl-fo:+.4f}）")
print("═" * 78)

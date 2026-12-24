#!/usr/bin/env python3
"""天花板列的比較：OpenFOAM 最上排格心 vs LBM 邊界列（最上排）與內側一列。看有沒有回流（Uy<0）以及出口流速分佈。
用法：python tools/ceiling_check.py --lbm a.npz [b.npz ...] --foam <OpenFOAM案例> [--use best]
"""
import argparse, os, pathlib, re, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--lbm", nargs="+", required=True); ap.add_argument("--foam", required=True); ap.add_argument("--use", choices=["final", "best", "avg"], default="best")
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
UO = read_U(foam / dirs[-1] / "U")[:, :2]; PO = cells(foam)
ymax = PO[:, 1].max(); top = PO[:, 1] > ymax - 1e-6; o = np.argsort(PO[top, 0]); xo = PO[top, 0][o]; uyo = UO[top, 1][o]; uxo = UO[top, 0][o]
print("═" * 78)
print(f"OpenFOAM 最上排格心（y={ymax:.4f} m，距天花板半格）：Uy 最小 {uyo.min():+.4f}（x={xo[uyo.argmin()]:.3f}）、最大 {uyo.max():+.4f}；Uy<0 的格數 {int((uyo < 0).sum())} / {len(uyo)}；Ux 範圍 {uxo.min():+.3f}～{uxo.max():+.3f}")
for f in a.lbm:
    d = np.load(f); key = "u_best" if a.use == "best" else ("u_avg" if a.use == "avg" else "u"); UL = d[key]; X, Z = d["X"], d["Z"]; ny = len(Z)
    print(f"\n{os.path.basename(f)}：Δx={float(d['dx']):.5f}；邊界列 z={Z[-1]:.4f}、內側一列 z={Z[-2]:.4f}")
    for nm, j in (("邊界列", ny - 1), ("內側一列", ny - 2)):
        uy = UL[:, j, 1]; ux = UL[:, j, 0]; print(f"  LBM {nm}：Uy 最小 {uy.min():+.4f}（x={X[uy.argmin()]:.3f}）、最大 {uy.max():+.4f}；Uy≤0 的節點 {int((uy <= 0).sum())} / {len(uy)}；Ux 範圍 {ux.min():+.3f}～{ux.max():+.3f}")
    xs = np.linspace(0.1, float(X[-1]) - 0.1, 13)
    print("  x(m)    OpenFOAM最上排Uy   LBM內側一列Uy   LBM邊界列Uy      OpenFOAM最上排Ux   LBM內側一列Ux")
    for x in xs:
        print(f"  {x:5.2f}   {np.interp(x, xo, uyo):+14.4f}   {np.interp(x, X, UL[:, ny - 2, 1]):+13.4f}   {np.interp(x, X, UL[:, ny - 1, 1]):+11.4f}      {np.interp(x, xo, uxo):+14.4f}   {np.interp(x, X, UL[:, ny - 2, 0]):+13.4f}")
print("═" * 78)

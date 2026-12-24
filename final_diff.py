#!/usr/bin/env python3
"""E1.5.5 收斂比較：把任意多組結果（LBM 快照或 OpenFOAM 案例）都換到同一個節點格（預設用第一個 LBM 快照的格），
印出兩兩之間的「速度場相對差」與「去平均壓力 rms 差」矩陣，最後一個時間（預設）。需要 hs_common.py 在同資料夾。
用法（每個 --item 是 標籤=類型:路徑，類型是 lbm 或 foam）：
  python final_diff.py --grid al_lbm_snaps.npz \
     --item "LBM60(59)=lbm:al_lbm_snaps.npz" --item "LBM60(60)=lbm:al_lbm_ie5_snaps.npz" \
     --item "LBM120(119)=lbm:al120_lbm_snaps.npz" --item "LBM120(120)=lbm:al120_lbm_ie5_snaps.npz" \
     --item "OF60=foam:al_foam" --item "OF120=foam:al120_foam" --ref "OF120"
矩陣第 (a, b) 格 = ‖u_a − u_b‖ ÷ ‖u_ref‖（只算目標格的內部節點，最外一圈不算），ref 預設是最後一個 item。
LBM 快照若節點比目標格密（例如 n = 120 對 n = 60），直接取重合的節點（每隔一個）；其餘用線性內插。OpenFOAM 格心值用線性內插到節點（和 compare_aligned 一樣）。
"""
import argparse, pathlib, re, sys
import numpy as np
from scipy.interpolate import griddata
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from hs_common import blockmesh_info, numeric_dirs
ap = argparse.ArgumentParser(); ap.add_argument("--grid", required=True); ap.add_argument("--item", action="append", required=True); ap.add_argument("--ref", default="")
ap.add_argument("--time", type=float, default=None, help="物理時間（s）；預設用每個 item 的最後一個時間")
a = ap.parse_args()
g = np.load(a.grid); GX, GZ = g["X"], g["Z"]; nx, ny = len(GX), len(GZ)
XX, ZZ = np.meshgrid(GX, GZ, indexing="ij"); q = np.c_[XX.ravel(), ZZ.ravel()]
inner = np.zeros((nx, ny), bool); inner[1:-1, 1:-1] = True
def rdf(path, vec):
    s = open(path, encoding="utf-8", errors="ignore").read()
    m = re.search(r"internalField\s+nonuniform List<%s>\s*\n(\d+)\s*\n\(" % ("vector" if vec else "scalar"), s)
    if not m: sys.exit(f"{path} 不是 nonuniform ASCII")
    n = int(m.group(1))
    if vec: return np.array([[float(x) for x in v.split()] for v in re.findall(r"\(([^)]*)\)", s[m.end():])[:n]])[:, :2]
    return np.array([float(x) for x in s[m.end():].replace(")", " ").split()[:n]])
def interp(P, v):
    out = griddata(P, v, q, method="linear"); bad = np.isnan(out)
    if bad.any(): out[bad] = griddata(P, v, q[bad], method="nearest")
    return out.reshape(nx, ny)
def load_lbm(path):
    s = np.load(path); k = len(s["steps"]) - 1
    tt = s["steps"] * float(s["dt"])
    if a.time is not None: k = int(np.argmin(np.abs(tt - a.time)))
    X, Z = s["X"], s["Z"]; ux, uy, p = s["ux"][k].astype(float), s["uy"][k].astype(float), s["p"][k].astype(float); t = float(tt[k])
    if len(X) == nx and len(Z) == ny and np.allclose(X, GX) and np.allclose(Z, GZ): return t, np.stack([ux, uy], -1), p
    # 目標格是否是這組的子格（每隔 r 個）
    for r in (2, 3, 4):
        if len(X[::r]) == nx and len(Z[::r]) == ny and np.allclose(X[::r], GX, atol=1e-6) and np.allclose(Z[::r], GZ, atol=1e-6):
            return t, np.stack([ux[::r, ::r], uy[::r, ::r]], -1), p[::r, ::r]
    XA, ZA = np.meshgrid(X, Z, indexing="ij"); P = np.c_[XA.ravel(), ZA.ravel()]
    return t, np.stack([interp(P, ux.ravel()), interp(P, uy.ravel())], -1), interp(P, p.ravel())
def load_foam(path):
    case = pathlib.Path(path); PO, _ = blockmesh_info(case); ds = numeric_dirs(case)
    ds = [d for d in ds if float(d) > 0]; t = max(ds, key=float) if a.time is None else min(ds, key=lambda d: abs(float(d) - a.time))
    U = rdf(case / t / "U", True); p = rdf(case / t / "p", False)
    return float(t), np.stack([interp(PO, U[:, 0]), interp(PO, U[:, 1])], -1), interp(PO, p)
items = []
for it in a.item:
    lab, rest = it.split("=", 1); kind, path = rest.split(":", 1)
    t, U, p = (load_lbm if kind == "lbm" else load_foam)(path); items.append((lab, t, U, p)); print(f"載入 {lab}（{kind}，{path}），時間 {t:.4f} s")
ts = [x[1] for x in items]
if max(ts) - min(ts) > 1e-3: print(f"⚠ 各組時間不同（{min(ts):.4f}～{max(ts):.4f} s），差值包含時間差")
ref = next((i for i, x in enumerate(items) if x[0] == a.ref), len(items) - 1); un = np.linalg.norm(items[ref][2][inner])
labs = [x[0] for x in items]; w = max(max(len(l) for l in labs) + 2, 10)
print(f"\n速度場相對差 ‖u_行 − u_列‖ ÷ ‖u_{labs[ref]}‖（%，內部節點 {int(inner.sum())} 個）")
print(" " * w + "".join(f"{l:>{w}s}" for l in labs))
for i, (la, _, Ua, _) in enumerate(items): print(f"{la:<{w}s}" + "".join(f"{np.linalg.norm((Ua - Ub)[inner]) / un * 100:{w}.3f}" for (_, _, Ub, _) in items))
print(f"\n去平均壓力 rms 差（m²/s²，各自減去內部節點平均後相減）")
print(" " * w + "".join(f"{l:>{w}s}" for l in labs))
for la, _, _, Pa in items: print(f"{la:<{w}s}" + "".join(f"{np.sqrt(np.mean(((Pa[inner] - Pa[inner].mean()) - (Pb[inner] - Pb[inner].mean())) ** 2)):{w}.3f}" for (_, _, _, Pb) in items))
print(f"\n最大速度差（m/s）與位置")
print(" " * w + "".join(f"{l:>{w}s}" for l in labs))
for la, _, Ua, _ in items:
    row = []
    for (_, _, Ub, _) in items:
        m = np.where(inner, np.hypot(*(Ua - Ub).transpose(2, 0, 1)), -1); ij = np.unravel_index(np.argmax(m), m.shape); row.append(f"{m[ij]:.3f}")
    print(f"{la:<{w}s}" + "".join(f"{r:>{w}s}" for r in row))

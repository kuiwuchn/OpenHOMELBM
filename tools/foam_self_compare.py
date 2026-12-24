#!/usr/bin/env python3
"""OpenFOAM 自己在不同網格之間差多少（只比 OpenFOAM，不碰 LBM）。放 tools/（要 hs_common.py 在同資料夾）。
  python tools/foam_self_compare.py --grid-snaps al_lbm_ie5_snaps.npz --cases al_foam al120_foam al240_foam
--grid-snaps：任一個 LBM 快照 npz，只用它的 X、Z 當共同比較的節點格（建議 n = 60 的，粗格當共同格，三個案例都內插到這裡）。
--cases：由粗到細的 OpenFOAM 案例資料夾，最後一個時間資料夾（物理時間 6.84 s）。
輸出：每一對案例的 ‖Δu‖/‖u_細‖、最大差與位置、去平均壓力差 rms、天花板下 0.3 m 帶子占 ‖Δu‖² 的比例。處理方式與 compare_aligned.py 相同（格心線性內插到節點，只比內部節點）。"""
import argparse, itertools, pathlib, re, sys
import numpy as np
from scipy.interpolate import griddata
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from hs_common import blockmesh_info, numeric_dirs
ap = argparse.ArgumentParser(); ap.add_argument("--grid-snaps", required=True); ap.add_argument("--cases", nargs="+", required=True); ap.add_argument("--time", default="")
a = ap.parse_args()
sn = np.load(a.grid_snaps); X, Z = sn["X"], sn["Z"]; nx, ny = len(X), len(Z)
XX, ZZ = np.meshgrid(X, Z, indexing="ij"); q = np.c_[XX.ravel(), ZZ.ravel()]
inner = np.zeros((nx, ny), bool); inner[1:-1, 1:-1] = True
def rdf(case, t, name, vec):
    s = open(case / t / name, encoding="utf-8", errors="ignore").read()
    m = re.search(r"internalField\s+nonuniform List<%s>\s*\n(\d+)\s*\n\(" % ("vector" if vec else "scalar"), s)
    if not m: sys.exit(f"{case}/{t}/{name} 不是 nonuniform ASCII")
    k = int(m.group(1))
    if vec: return np.array([[float(x) for x in v.split()] for v in re.findall(r"\(([^)]*)\)", s[m.end():])[:k]])[:, :2]
    return np.array([float(x) for x in s[m.end():].replace(")", " ").split()[:k]])
def tonode(PO, v):
    out = griddata(PO, v, q, method="linear"); bad = np.isnan(out)
    if bad.any(): out[bad] = griddata(PO, v, q[bad], method="nearest")
    return out.reshape(nx, ny)
F = {}
for c in a.cases:
    case = pathlib.Path(c); PO, _ = blockmesh_info(case)
    ts = numeric_dirs(case); t = a.time or max(ts, key=float)
    print(f"{case.name}: 用時間資料夾 {t}，{len(PO)} 個格心")
    F[case.name] = (np.stack([tonode(PO, rdf(case, t, "U", True)[:, k]) for k in (0, 1)], -1), tonode(PO, rdf(case, t, "p", False)))
print(f"\n共同節點格 {nx}×{ny}，內部節點 {int(inner.sum())} 個（與 compare_aligned.py 同一種內插）")
print(f"{'比較':>22s}{'‖Δu‖/‖u_細‖':>14s}{'max|Δu|':>10s}{'位置(x,y)':>14s}{'Δp rms 去平均':>15s}{'0.3 m 帶子占比':>15s}")
names = list(F)
for i, j in itertools.combinations(range(len(names)), 2):
    (Ua, Pa), (Ub, Pb) = F[names[i]], F[names[j]]
    dU = Ua - Ub; mag = np.hypot(dU[..., 0], dU[..., 1]); mm = np.where(inner, mag, -1); ij = np.unravel_index(np.argmax(mm), mm.shape)
    rel = np.linalg.norm(dU[inner]) / max(np.linalg.norm(Ub[inner]), 1e-30)
    dpc = (Pa[inner] - Pa[inner].mean()) - (Pb[inner] - Pb[inner].mean())
    top = (Z[None, :] > Z[-1] - 0.3) & inner
    print(f"{names[i] + ' vs ' + names[j]:>22s}{rel * 100:13.3f}%{mag[ij]:10.4f}{'(%.2f, %.2f)' % (X[ij[0]], Z[ij[1]]):>14s}{np.sqrt(np.mean(dpc ** 2)):15.4f}{np.sum(mag[top] ** 2) / np.sum(mag[inner] ** 2) * 100:14.1f}%")
print("\n對照：LBM 對 OpenFOAM 的差在 n = 60 / 120 / 240 是 7.07% / 4.38% / 2.57%（各自的節點格上）。若 OpenFOAM 自己 120 對 240 的差接近 1% 以上，LBM 的 2.57% 就有一部分是 OpenFOAM 的離散誤差。")

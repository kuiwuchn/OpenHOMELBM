#!/usr/bin/env python3
"""T1.5：LBM 時間序列對 OpenFOAM 暫態。放 tools/。
  python tools/compare_dynamic.py --lbm dyn_T1.npz --foam <案例資料夾> [--ramp-s 1.0] [--thickness 0.0375] [--lagmax 0.1] [--png out.png]
LBM npz 要用打過 apply_series_patch.py 的 lbm_hotaisle.py 產生（--series-every）；OpenFOAM 案例要有 postProcessing/probes 與 flux_*。
探針位置：LBM 用的是節點的物理座標（series_pts），OpenFOAM 的探針要放在這些座標（foam_dynamic.py --probes）；程式會比對座標，差超過 0.5 個格距會警告。
指標：每條曲線的 NRMS = rms(LBM − OF) / max|OF|（時間範圍 = 兩者重疊段）；分成 升速期（t ≤ T）、T 到 T+2 s、最後 1 s；另估時間差（LBM 相對 OF，正 = LBM 較晚）。
"""
import argparse, glob, re, pathlib, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--lbm", required=True); ap.add_argument("--foam", required=True)
ap.add_argument("--ramp-s", type=float, default=None); ap.add_argument("--thickness", type=float, default=None)
ap.add_argument("--lagmax", type=float, default=0.1); ap.add_argument("--png", default="")
a = ap.parse_args()
d = np.load(a.lbm, allow_pickle=True)
if "series" not in d.files or d["series"].size == 0: sys.exit("這個 npz 沒有 series（要用 --series-every 重跑，且已打 apply_series_patch.py）")
S = d["series"]; pts = d["series_pts"]; dx = float(d["dx"]); T = a.thickness or dx
case = pathlib.Path(a.foam)

def read_table(files, kind):
    rows = []
    for f in sorted(files, key=lambda p: float(pathlib.Path(p).parent.name)):
        for l in open(f):
            if l.startswith("#") or not l.strip(): continue
            if kind == "U":
                vs = re.findall(r"\(([^)]*)\)", l); rows.append([float(l.split()[0])] + [float(x) for v in vs for x in v.split()])
            else:
                rows.append([float(x) for x in l.split()])
    r = np.array(rows); _, k = np.unique(r[:, 0], return_index=True); return r[k]

def foam_probe_coords(f):
    out = []
    for l in open(f):
        m = re.match(r"#\s*Probe\s+\d+\s+\(([^)]*)\)", l)
        if m: out.append([float(x) for x in m.group(1).split()])
    return np.array(out)

fU = glob.glob(str(case / "postProcessing" / "probes" / "*" / "U")); fP = glob.glob(str(case / "postProcessing" / "probes" / "*" / "p"))
if not fU: sys.exit("找不到 postProcessing/probes/*/U")
OU = read_table(fU, "U"); OP = read_table(fP, "p") if fP else None
oc = foam_probe_coords(fU[0])
curves = []   # (名稱, t_lbm, y_lbm, t_of, y_of)
tl = S[:, 1]
curves.append(("Inlet flux (m2/s)", tl, S[:, 2], None, None)); curves.append(("Ceiling outflow (m2/s)", tl, S[:, 3], None, None))
for q in range(len(pts)):
    xl, yl = pts[q, 2], pts[q, 3]
    k = int(np.argmin(np.hypot(oc[:, 0] - xl, oc[:, 1] - yl))) if len(oc) else q
    dist = float(np.hypot(oc[k, 0] - xl, oc[k, 1] - yl)) if len(oc) else float("nan")
    if not dist < 0.5 * dx: print(f"⚠ 探針 {q}：LBM 節點 ({xl:.4f}, {yl:.4f}) 與 OpenFOAM 最近探針 ({oc[k,0]:.4f}, {oc[k,1]:.4f}) 差 {dist:.4f} m（> 0.5 格距）")
    base = 5 + 3 * q
    curves.append((f"P{q} ux (m/s)", tl, S[:, base], OU[:, 0], OU[:, 1 + 3 * k]))
    curves.append((f"P{q} uy (m/s)", tl, S[:, base + 1], OU[:, 0], OU[:, 2 + 3 * k]))
    if OP is not None: curves.append((f"P{q} p (m2/s2)", tl, S[:, base + 2], OP[:, 0], OP[:, 1 + k]))
# 通量
def flux(pn):
    fs = glob.glob(str(case / "postProcessing" / f"flux_{pn}" / "*" / "surfaceFieldValue.dat"))
    if not fs: return None
    rows = []
    for f in sorted(fs, key=lambda p: float(pathlib.Path(p).parent.name)):
        rows += [[float(x) for x in l.split()[:2]] for l in open(f) if l.strip() and not l.startswith("#")]
    r = np.array(rows); _, k = np.unique(r[:, 0], return_index=True); return r[k]
FA, FB, FC = flux("sourceInlet_A"), flux("sourceInlet_B"), flux("ceilingReturn")
if FA is not None and FB is not None:
    n = min(len(FA), len(FB)); curves[0] = (curves[0][0], tl, S[:, 2], FA[:n, 0], -(FA[:n, 1] + FB[:n, 1]) / T)
if FC is not None: curves[1] = (curves[1][0], tl, S[:, 3], FC[:, 0], FC[:, 1] / T)

def interp(t, to, yo): return np.interp(t, to, yo, left=np.nan, right=np.nan)
VFLOOR = 0.05 * max(np.nanmax(np.abs(OU[:, 1:])), 1e-30)
def nrms(t, yl, to, yo, lo, hi, floor=0.0):
    m = (t >= lo) & (t <= hi); yi = interp(t[m], to, yo); dd = (yl[m] - yi); ok = np.isfinite(dd)
    if ok.sum() < 3: return np.nan
    return float(np.sqrt(np.mean(dd[ok] ** 2)) / max(np.nanmax(np.abs(yo)), floor, 1e-30))
tmax = min(tl.max(), OU[:, 0].max()); Tr = a.ramp_s
wins = [("全程", 0, tmax)]
if Tr is not None: wins = [("升速期 ≤T", 0, Tr), ("T～T+2 s", Tr, Tr + 2), ("最後 1 s", tmax - 1, tmax), ("全程", 0, tmax)]
print(f"LBM：{a.lbm}（{len(S)} 個樣本，Δt = {float(d['dt']):.3e} s，τ = {float(d['tau']):.4f}）　OpenFOAM：{case}（{len(OU)} 個探針樣本，重疊到 {tmax:.2f} s）")
print(f"{'曲線':20s}" + "".join(f"{w[0]:>12s}" for w in wins) + f"{'時間差 s':>11s}{'峰值 OF':>11s}{'峰值 LBM':>11s}")
for name, t, yl, to, yo in curves:
    if to is None: print(f"{name:20s}（OpenFOAM 沒有對應輸出）"); continue
    fl = VFLOOR if ' u' in name[-9:] or 'ux' in name or 'uy' in name else 0.0
    errs = [nrms(t, yl, to, yo, lo, hi, fl) for _, lo, hi in wins]
    lags = np.linspace(-a.lagmax, a.lagmax, 81); m = (t >= 0) & (t <= tmax - a.lagmax)
    r = [np.sqrt(np.nanmean((yl[m] - interp(t[m] - L, to, yo)) ** 2)) for L in lags]   # yl(t) ≈ yo(t − L)
    lag = lags[int(np.nanargmin(r))]
    print(f"{name:20s}" + "".join(f"{e * 100:11.2f}%" for e in errs) + f"{lag:+11.4f}{np.nanmax(np.abs(yo)):11.4f}{np.nanmax(np.abs(yl[t <= tmax])):11.4f}")
if a.png:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    k = len(curves); cols = 3; rows = int(np.ceil(k / cols)); fig, ax = plt.subplots(rows, cols, figsize=(5 * cols, 2.6 * rows), squeeze=False)
    for i, (name, t, yl, to, yo) in enumerate(curves):
        x = ax[i // cols][i % cols]; x.plot(t, yl, lw=0.8, label="LBM")
        if to is not None: x.plot(to, yo, lw=0.8, label="OpenFOAM")
        x.set_title(name, fontsize=9); x.set_xlim(0, tmax)
        if i == 0: x.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(a.png, dpi=120); print("已存圖：", a.png)

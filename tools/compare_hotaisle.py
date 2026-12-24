#!/usr/bin/env python3
"""把 OpenFOAM 的結果內插到 LBM 的節點上，比較 LBM 和 OpenFOAM（熱通道橫截面，無機箱）。
用法：python compare_hotaisle.py --lbm lbm_hs_coarse.npz --foam hs_st_linUp [--label 說明] [--fig 比較圖.png]
比較的範圍：LBM 的內部節點（扣掉最外一圈邊界節點）。OpenFOAM 的格心值用線性內插（超出範圍的點用最近的格子）。
輸出固定格式的摘要，請整段貼回來。
"""
import argparse, glob, os, pathlib, re, sys
import numpy as np
from scipy.interpolate import griddata, RegularGridInterpolator

ap = argparse.ArgumentParser()
ap.add_argument("--lbm", required=True); ap.add_argument("--foam", required=True); ap.add_argument("--label", default=""); ap.add_argument("--fig", default=""); ap.add_argument("--use", choices=["final", "best", "avg"], default="final")   # final：結束時的場；best：收斂指標最小的那一刻
a = ap.parse_args(); foam = pathlib.Path(a.foam)
W, H, HI = 3.41020025840894, 2.67516000299003, 2.2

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
last = dirs[-1]; UO = read_U(foam / last / "U")[:, :2]; PO = cells(foam)
if len(UO) != len(PO): sys.exit(f"OpenFOAM 格數 {len(UO)} ≠ blockMeshDict 重建的 {len(PO)}")
d = np.load(a.lbm); UL = d["u_best"] if a.use == "best" else (d["u_avg"] if a.use == "avg" else d["u"]); X, Z = d["X"], d["Z"]; nx, ny = len(X), len(Z)
XX, ZZ = np.meshgrid(X, Z, indexing="ij"); pts = np.c_[XX.ravel(), ZZ.ravel()]
def of_at(P_, c):
    v = griddata(PO, UO[:, c], P_, method="linear"); bad = np.isnan(v)
    if bad.any(): v[bad] = griddata(PO, UO[:, c], P_[bad], method="nearest")
    return v
UOn = np.stack([of_at(pts, 0).reshape(nx, ny), of_at(pts, 1).reshape(nx, ny)], axis=-1)
inner = np.zeros((nx, ny), bool); inner[1:-1, 1:-1] = True
sr = d["server_rect"] if "server_rect" in d.files else np.zeros(0)
if len(sr) == 4:                                        # 機箱內部的節點不算（OpenFOAM 在那裡沒有格子）
    inside = (XX > sr[0]) & (XX < sr[1]) & (ZZ > sr[2]) & (ZZ < sr[3]); inner &= ~inside; print(f"（機箱內 {int(inside.sum())} 個節點不列入比較）")
dU = (UL - UOn)[inner]; rel = np.linalg.norm(dU) / np.linalg.norm(UOn[inner])
spL, spO = np.hypot(UL[..., 0], UL[..., 1]), np.hypot(UOn[..., 0], UOn[..., 1])
lbm_i = [RegularGridInterpolator((X, Z), UL[..., c]) for c in (0, 1)]
def pt(x, z): return [float(f([[x, z]])[0]) for f in lbm_i], [float(of_at(np.array([[x, z]]), c)[0]) for c in (0, 1)]
print("═" * 76); print(f"LBM 對 OpenFOAM {('（' + a.label + '）') if a.label else ''}")
print(f"LBM：{a.lbm}（用 {'收斂指標最小的那一刻（第 ' + str(int(d['best_step'])) + ' 步）' if a.use == 'best' else ('時間平均場' if a.use == 'avg' else '結束時的場')}；{nx}×{ny} 節點，Δx={float(d['dx']):.6f} m，τ={float(d['tau']):.4f}，U_LBM={float(d['u_lbm']):.3f}）")
print(f"OpenFOAM：{a.foam}（{len(UO)} 格，時間／疊代 {last}）")
print(f"\n【全場】內部節點 {int(inner.sum())} 個：‖u_LBM − u_OF‖ / ‖u_OF‖ = {rel * 100:.3f}%")
print(f"  最大速度：LBM {spL[inner].max():.4f}　OpenFOAM（內插到節點）{spO[inner].max():.4f}　OpenFOAM（原格）{np.hypot(UO[:, 0], UO[:, 1]).max():.4f} m/s")
print(f"  平均動能（節點平均）：LBM {(0.5 * spL[inner] ** 2).mean():.5f}　OpenFOAM {(0.5 * spO[inner] ** 2).mean():.5f}")
print("\n【三個點的速度 (Ux, Uy)，m/s】　LBM ｜ OpenFOAM ｜ 差")
Wd, Hd = float(X[-1]), float(Z[-1]); zc = Hd - (H - 2.375)
if len(sr) == 4:      # 有機箱：取樣點都要在流體裡（機箱在地板上，水平 sr[0]～sr[1]、高 sr[2]～sr[3]）
    zgap = 0.5 * min(2.2, Hd); ztop = 0.5 * (sr[3] + Hd); zprof = ztop
    plist = (("左側縫中間", (sr[0] / 2, zgap)), ("右側縫中間", ((sr[1] + Wd) / 2, zgap)), ("機箱上方", (Wd / 2, ztop)))
else:                 # 沒有機箱：同前
    zprof = zc; plist = (("中心", (Wd / 2, Hd / 2)), ("距左牆 1/4", (Wd / 4, Hd / 2)), ("近天花板", (Wd / 2, zc)))
for nm, (x, z) in plist:
    l, o = pt(x, z); print(f"  {nm:8s} ({x:.3f},{z:.3f})：({l[0]:+.4f},{l[1]:+.4f}) ｜ ({o[0]:+.4f},{o[1]:+.4f}) ｜ ({l[0] - o[0]:+.4f},{l[1] - o[1]:+.4f})")

xs = np.linspace(0.2, Wd - 0.2, 15); lp = lbm_i[1](np.c_[xs, np.full_like(xs, zprof)]); op = of_at(np.c_[xs, np.full_like(xs, zprof)], 1)
print(f"\n【天花板附近剖面 Uy（z={zprof:.3f} m，15 點）】最大差 {np.abs(lp - op).max():.4f}　均方根差 {np.sqrt(((lp - op) ** 2).mean()):.4f} m/s；剖面最大值 OpenFOAM {op.max():.4f}")
print(f"\n【質量通量 m²/s（每公尺深度）】LBM：左入口 {float(d['infl_L']):+.4f}、右入口 {float(d['infl_R']):+.4f}、天花板出口 {float(d['out_top_in']):+.4f}；OpenFOAM 理論：5.896、5.896、11.792")
Rh = d["R_hist"]
print(f"\n【LBM 收斂】{'達標' if bool(d['converged']) else '未達標'}：{int(d['steps'])} 步，耗時 {float(d['wall_s']):.1f} 秒（{float(d['wall_s']) / int(d['steps']) * 1000:.2f} ms／步）；最後收斂指標 {Rh[-1, 2]:.2e}" if len(Rh) else "")
lg = glob.glob(str(foam / "log.*"))
for f in lg:
    L = open(f, encoding="utf-8", errors="ignore").read(); ex = re.findall(r"ExecutionTime = ([0-9.]+) s\s+ClockTime = ([0-9.]+) s", L)
    if ex: print(f"【OpenFOAM 耗時】{os.path.basename(f)}：ExecutionTime {ex[-1][0]} s、ClockTime {ex[-1][1]} s"); break
print("═" * 76)
if a.fig:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    _have = {f.name for f in fm.fontManager.ttflist}
    _zhf = [n for n in ("Noto Sans CJK TC", "Noto Sans CJK HK", "Noto Sans CJK JP", "Noto Sans CJK SC", "Microsoft JhengHei", "Microsoft YaHei", "PingFang TC", "WenQuanYi Zen Hei", "Droid Sans Fallback") if n in _have]
    zh_ok = bool(_zhf) and os.environ.get("SLIDE_FIG_LANG", "").lower() != "en"
    plt.rcParams["font.family"] = ([_zhf[0], "DejaVu Sans"] if zh_ok else ["DejaVu Sans"]); plt.rcParams["axes.unicode_minus"] = False
    if not zh_ok: print("（找不到中文字型，圖上的文字改用英文；想用中文：sudo apt install fonts-noto-cjk 再 rm -rf ~/.cache/matplotlib）")
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.4)); vm = max(spL.max(), spO.max())
    for k, (arr, ttl) in enumerate(((spO, "OpenFOAM |u|"), (spL, "LBM |u|"))):
        im = ax[0, k].pcolormesh(XX, ZZ, arr, shading="auto", vmin=0, vmax=vm, cmap="viridis"); ax[0, k].set_title(ttl); ax[0, k].set_aspect("equal"); fig.colorbar(im, ax=ax[0, k], shrink=0.8)
    df = np.hypot(*(UL - UOn).transpose(2, 0, 1)); df[~inner] = np.nan
    im = ax[1, 0].pcolormesh(XX, ZZ, df, shading="auto", cmap="magma"); ax[1, 0].set_title("|u_LBM − u_OpenFOAM|（m/s）" if zh_ok else "|u_LBM - u_OpenFOAM| (m/s)"); ax[1, 0].set_aspect("equal"); fig.colorbar(im, ax=ax[1, 0], shrink=0.8)
    ax[1, 1].plot(xs, op, "o-", label="OpenFOAM"); ax[1, 1].plot(xs, lp, "s--", label="LBM"); ax[1, 1].set_title(f"天花板附近 Uy（z={zprof:.3f} m）" if zh_ok else f"Uy near ceiling (z={zprof:.3f} m)"); ax[1, 1].set_xlabel("x (m)"); ax[1, 1].legend(); ax[1, 1].grid(alpha=0.3)
    fig.suptitle(f"LBM 對 OpenFOAM {a.label}" if zh_ok else "LBM vs OpenFOAM " + re.sub(r"[^\x00-\x7F]+", " ", a.label).strip()); pathlib.Path(a.fig).resolve().parent.mkdir(parents=True, exist_ok=True); fig.tight_layout(); fig.savefig(a.fig, dpi=110); print("已存圖：", a.fig)

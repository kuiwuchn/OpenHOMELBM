#!/usr/bin/env python3
"""E1.5.5：同一個時間步長（Δt_OpenFOAM = Δt_LBM）下，LBM 與 OpenFOAM 在「相同的第 n 步」逐步比較。放 tools/（要 hs_common.py 在同資料夾）。
  python tools/compare_aligned.py --lbm al.npz --snaps al_snaps.npz --foam <案例資料夾> [--png out.png]
輸入：LBM 的 series（apply_series_patch.py，--series-every）與快照（apply_snap_patch.py，--snap-every）；
      OpenFOAM 案例用 foam_dynamic.py --dt <Δt_LBM> --every <同 series-every> --write-steps <同 snap-every> 跑出來。
輸出（全部印在螢幕上，請整段貼回來）：
  [0] 對齊檢查：兩邊的取樣時間是否逐點相同（不做任何內插）
  [1] 時間序列（入流、天花板出流、探針 ux／uy／p）：每條曲線在同一步的差，分三個時段的 NRMS，與「時間差」——
      把 OpenFOAM 曲線平移 L 步（可為小數，用線性內插）使差最小的 L；正 = LBM 比 OpenFOAM 慢 L 步（物理時間 = L×Δt）
  [2] 場（每張快照）：速度場相對 L2 差、最大差與位置、速度大小差、動能比；壓力場差（原值與各自去掉平均後）
"""
import argparse, glob, pathlib, re, sys
import numpy as np
from scipy.interpolate import griddata
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument("--lbm", required=True); ap.add_argument("--snaps", default=""); ap.add_argument("--foam", required=True)
ap.add_argument("--ramp-s", type=float, default=1.0); ap.add_argument("--thickness", type=float, default=None)
ap.add_argument("--lagmax", type=float, default=40.0, help="時間差搜尋範圍（步）"); ap.add_argument("--lagwin", type=float, default=1.0, help="只在 t ≤ ramp-s + lagwin 的時段找時間差（之後已是穩態，平移沒有意義）"); ap.add_argument("--png", default="")
a = ap.parse_args(); case = pathlib.Path(a.foam)
d = np.load(a.lbm, allow_pickle=True); S = d["series"]; pts = d["series_pts"]; dx = float(d["dx"]); dt = float(d["dt"]); T = a.thickness or dx
if S.size == 0: sys.exit("這個 npz 沒有 series")

def read_table(files, kind):
    rows = []
    for f in sorted(files, key=lambda p: float(pathlib.Path(p).parent.name)):
        for l in open(f):
            if l.startswith("#") or not l.strip(): continue
            if kind == "U": vs = re.findall(r"\(([^)]*)\)", l); rows.append([float(l.split()[0])] + [float(x) for v in vs for x in v.split()])
            else: rows.append([float(x) for x in l.split()])
    r = np.array(rows); _, k = np.unique(r[:, 0], return_index=True); return r[k]
def probe_coords(f):
    return np.array([[float(x) for x in m.group(1).split()] for l in open(f) for m in [re.match(r"#\s*Probe\s+\d+\s+\(([^)]*)\)", l)] if m])
def flux(pn):
    fs = glob.glob(str(case / "postProcessing" / f"flux_{pn}" / "*" / "surfaceFieldValue.dat"))
    if not fs: return None
    rows = []
    for f in sorted(fs, key=lambda p: float(pathlib.Path(p).parent.name)): rows += [[float(x) for x in l.split()[:2]] for l in open(f) if l.strip() and not l.startswith("#")]
    r = np.array(rows); _, k = np.unique(r[:, 0], return_index=True); return r[k]

fU = glob.glob(str(case / "postProcessing" / "probes" / "*" / "U")); fP = glob.glob(str(case / "postProcessing" / "probes" / "*" / "p"))
if not fU: sys.exit("找不到 postProcessing/probes/*/U")
OU = read_table(fU, "U"); OP = read_table(fP, "p") if fP else None; oc = probe_coords(fU[0])
tl = S[:, 1]; stepl = np.rint(tl / dt).astype(int); to = OU[:, 0]; stepo = np.rint(to / dt).astype(int)
common = np.intersect1d(stepl, stepo)
print("═" * 78); print(f"[0] 對齊檢查：Δt_LBM = {dt:.12e} s；LBM 樣本 {len(S)} 個（步 {stepl[0]}～{stepl[-1]}），OpenFOAM 探針樣本 {len(OU)} 個（步 {stepo[0]}～{stepo[-1]}）")
if len(common) < 3: sys.exit("兩邊沒有共同的步（OpenFOAM 的 deltaT 是不是不等於 Δt_LBM？）")
dtof = np.median(np.diff(to)) / max(np.median(np.diff(stepo)), 1)
print(f"    OpenFOAM 實際 Δt（探針時間間隔 ÷ 步差）= {dtof:.12e} s，與 Δt_LBM 的相對差 {abs(dtof - dt) / dt:.2e}；共同的步 {len(common)} 個")
print(f"    共同步上兩邊時間標籤的最大差 = {np.max(np.abs(tl[np.isin(stepl, common)] - to[np.isin(stepo, common)])):.2e} s（不做內插，直接逐點相減）")
il = np.where(np.isin(stepl, common))[0]; io = np.where(np.isin(stepo, common))[0]; tc = tl[il]; tmax = tc.max()

curves = []     # (名稱, LBM 在共同步, OpenFOAM 在共同步, 是不是速度)
FA, FB, FC = flux("sourceInlet_A"), flux("sourceInlet_B"), flux("ceilingReturn")
def onc(F, col=1):
    st = np.rint(F[:, 0] / dt).astype(int); m = np.isin(st, common); idx = {s: k for k, s in enumerate(st)}; return np.array([F[idx[s], col] for s in stepl[il] if s in idx]) if m.sum() == len(common) else None
if FA is not None and FB is not None:
    fa, fb = onc(FA), onc(FB)
    if fa is not None and fb is not None: curves.append(("入流 (m²/s)", S[il, 2], -(fa + fb) / T, False))
if FC is not None:
    fc = onc(FC)
    if fc is not None: curves.append(("天花板出流 (m²/s)", S[il, 3], fc / T, False))
for q in range(len(pts)):
    xl, yl = pts[q, 2], pts[q, 3]; k = int(np.argmin(np.hypot(oc[:, 0] - xl, oc[:, 1] - yl))) if len(oc) else q
    dist = float(np.hypot(oc[k, 0] - xl, oc[k, 1] - yl)) if len(oc) else float("nan")
    if not dist < 0.5 * dx: print(f"    ⚠ 探針 {q}：LBM 節點 ({xl:.4f}, {yl:.4f}) 與 OpenFOAM 探針 ({oc[k,0]:.4f}, {oc[k,1]:.4f}) 差 {dist:.4f} m（> 0.5 格距）")
    b = 5 + 3 * q
    curves.append((f"P{q} ux (m/s)", S[il, b], OU[io, 1 + 3 * k], True)); curves.append((f"P{q} uy (m/s)", S[il, b + 1], OU[io, 2 + 3 * k], True))
    if OP is not None:
        stp = np.rint(OP[:, 0] / dt).astype(int); ip = np.where(np.isin(stp, common))[0]
        if len(ip) == len(common): curves.append((f"P{q} p (m²/s²)", S[il, b + 2], OP[ip, 1 + k], False))
wins = [("升速期 t≤T", 0, a.ramp_s), ("T～T+2 s", a.ramp_s, a.ramp_s + 2), ("最後 1 s", tmax - 1, tmax), ("全程", 0, tmax)]
vfloor = 0.05 * max(np.max(np.abs(OU[:, 1:])), 1e-30)
print("\n[1] 時間序列（同一步相減）。NRMS = rms(LBM − OpenFOAM) / max|OpenFOAM|（速度的分母不小於全探針最大值的 5%）；最大差 = max|LBM − OpenFOAM|")
print(f"{'曲線':18s}" + "".join(f"{w[0]:>13s}" for w in wins) + f"{'最大差':>11s}{'時間差(步)':>11s}{'時間差(s)':>11s}{'平移後殘差':>10s}{'峰值OF':>10s}{'峰值LBM':>10s}")
res = []; scaled = []
for name, yl_, yo_, isv in curves:
    sc = max(np.max(np.abs(yo_)), vfloor if isv else 0.0, 1e-30); es = []
    for _, lo, hi in wins:
        m = (tc >= lo) & (tc <= hi); es.append(float(np.sqrt(np.mean((yl_[m] - yo_[m]) ** 2)) / sc) if m.sum() >= 3 else np.nan)
    sstep = np.median(np.diff(stepl[il])); xs = stepl[il].astype(float); Ls = np.arange(-a.lagmax, a.lagmax + 1e-9, 0.1)
    m = (tc <= a.ramp_s + a.lagwin)      # 只用升速期與升速後 lagwin 秒：訊號還在變，平移才有意義
    r = [np.sqrt(np.mean((yl_[m] - np.interp(xs[m] - L, xs, yo_)) ** 2)) for L in Ls]; Lb = float(Ls[int(np.argmin(r))]); r0 = float(np.sqrt(np.mean((yl_[m] - yo_[m]) ** 2))); rb = float(min(r))
    flag = "（撞到上限，未解析）" if abs(Lb) >= a.lagmax - 0.5 else ""
    print(f"{name:18s}" + "".join(f"{e * 100:12.3f}%" for e in es) + f"{np.max(np.abs(yl_ - yo_)):11.4g}{Lb:+11.1f}{Lb * dt:+11.5f}{rb / max(r0, 1e-30) * 100:10.0f}%{np.max(np.abs(yo_)):10.4g}{np.max(np.abs(yl_)):10.4g}{flag}")
    res.append((name, es, Lb))
    # 含振幅的擬合：yLBM(t) ≈ α·yOF(t − L)。兩邊振幅不同時（例如入口少一個節點），只平移會把「振幅差」誤當成「時間差」
    best = None
    for L in Ls:
        ys = np.interp(xs[m] - L, xs, yo_); den = float(np.dot(ys, ys))
        if den <= 0: continue
        al = float(np.dot(yl_[m], ys) / den); rr = float(np.sqrt(np.mean((yl_[m] - al * ys) ** 2)))
        if best is None or rr < best[2]: best = (float(L), al, rr)
    if best: scaled.append(f"{name:18s}{best[0]:+10.1f}{best[0] * dt:+11.5f}{best[1]:10.4f}{best[2] / max(r0, 1e-30) * 100:10.0f}%" + ("（撞到上限）" if abs(best[0]) >= a.lagmax - 0.5 else ""))
print("    時間差的解讀：yLBM(t) ≈ yOF(t − L)；L>0 表示 LBM 比 OpenFOAM 晚 L 步。只用 t ≤ T + lagwin 的時段；「平移後殘差」= 平移後 rms ÷ 未平移 rms（接近 100%% 表示平移幾乎沒有改善，時間差不是主要差異）；解析度 0.1 步；取樣間隔 = %d 步，所以 |L| 小於 1 個取樣間隔時線性內插本身有誤差，僅供量級參考。" % sstep)
print("\n    [1b] 含振幅的時間差：yLBM(t) ≈ α·yOF(t − L)（同時擬合平移 L 與振幅比 α；殘差 = 擬合後 rms ÷ 未平移 rms）")
print(f"{'曲線':18s}{'L（步）':>10s}{'L（s）':>11s}{'α':>10s}{'殘差':>10s}")
for _l in scaled: print(_l)

if a.snaps:
    from hs_common import blockmesh_info, numeric_dirs
    sn = np.load(a.snaps); X, Z = sn["X"], sn["Z"]; nx, ny = len(X), len(Z)
    PO, _ = blockmesh_info(case); XX, ZZ = np.meshgrid(X, Z, indexing="ij"); q = np.c_[XX.ravel(), ZZ.ravel()]
    inner = np.zeros((nx, ny), bool); inner[1:-1, 1:-1] = True
    def rdf(t, name, vec):
        s = open(case / t / name, encoding="utf-8", errors="ignore").read()
        m = re.search(r"internalField\s+nonuniform List<%s>\s*\n(\d+)\s*\n\(" % ("vector" if vec else "scalar"), s)
        if not m: sys.exit(f"{case}/{t}/{name} 不是 nonuniform ASCII")
        k = int(m.group(1))
        if vec: return np.array([[float(x) for x in v.split()] for v in re.findall(r"\(([^)]*)\)", s[m.end():])[:k]])[:, :2]
        return np.array([float(x) for x in s[m.end():].replace(")", " ").split()[:k]])
    def tonode(v):
        out = griddata(PO, v, q, method="linear"); bad = np.isnan(out)
        if bad.any(): out[bad] = griddata(PO, v, q[bad], method="nearest")
        return out.reshape(nx, ny)
    tdirs = {int(round(float(t) / dt)): t for t in numeric_dirs(case)}
    print(f"\n[2] 場（LBM 節點 {nx}×{ny}，只比內部節點 {int(inner.sum())} 個；OpenFOAM 格心值線性內插到節點；速度 m/s、壓力 m²/s²＝(ρ−1)/3·(Δx/Δt)² 對 OpenFOAM 的動力壓力 p/ρ）")
    print(f"{'步':>7s}{'t (s)':>9s}{'‖Δu‖/‖u_OF‖':>14s}{'max|Δu|':>10s}{'最大差位置(x,y)':>18s}{'Δ速度大小 rms':>14s}{'動能 LBM/OF':>12s}{'Δp rms 原值':>12s}{'Δp rms 去平均':>14s}{'p範圍 OF':>12s}{'p範圍 LBM':>12s}")
    last = None
    for k, st in enumerate(sn["steps"]):
        st = int(st)
        if st not in tdirs: print(f"{st:7d}  （OpenFOAM 沒有這一步的時間資料夾）"); continue
        t = tdirs[st]; Uo = np.stack([tonode(rdf(t, "U", True)[:, c]) for c in (0, 1)], -1); Po = tonode(rdf(t, "p", False))
        Ul = np.stack([sn["ux"][k], sn["uy"][k]], -1).astype(float); Pl = sn["p"][k].astype(float)
        dU = (Ul - Uo); rel = np.linalg.norm(dU[inner]) / max(np.linalg.norm(Uo[inner]), 1e-30); mag = np.hypot(dU[..., 0], dU[..., 1]); mm = np.where(inner, mag, -1); ij = np.unravel_index(np.argmax(mm), mm.shape)
        spo, spl = np.hypot(Uo[..., 0], Uo[..., 1]), np.hypot(Ul[..., 0], Ul[..., 1])
        ke = (0.5 * spl[inner] ** 2).mean() / max((0.5 * spo[inner] ** 2).mean(), 1e-30)
        dp = (Pl - Po)[inner]; dpc = (Pl[inner] - Pl[inner].mean()) - (Po[inner] - Po[inner].mean())
        print(f"{st:7d}{st * dt:9.4f}{rel * 100:13.3f}%{mag[ij]:10.4f}{'(%.2f, %.2f)' % (X[ij[0]], Z[ij[1]]):>18s}{np.sqrt(np.mean((spl - spo)[inner] ** 2)):14.4f}{ke:12.4f}{np.sqrt(np.mean(dp ** 2)):12.4f}{np.sqrt(np.mean(dpc ** 2)):14.4f}{'%.2f~%.2f' % (Po[inner].min(), Po[inner].max()):>12s}{'%.2f~%.2f' % (Pl[inner].min(), Pl[inner].max()):>12s}")
        last = (st, Uo, Ul, Po, Pl)
    if last:
        st_, Uo_, Ul_, Po_, Pl_ = last
        def loc(F, fn):
            M = np.where(inner, F, np.nan); ij = np.unravel_index(fn(M), M.shape); return f"{M[ij]:.2f} 在 ({X[ij[0]]:.2f}, {Z[ij[1]]:.2f}) m"
        print(f"\n    最後一張（步 {st_}）壓力的極值位置：  OpenFOAM 最低 {loc(Po_, np.nanargmin)}；最高 {loc(Po_, np.nanargmax)}")
        print(f"                                          LBM      最低 {loc(Pl_, np.nanargmin)}；最高 {loc(Pl_, np.nanargmax)}")
        du = np.hypot(*(Ul_ - Uo_).transpose(2, 0, 1)); sp = np.hypot(*Uo_.transpose(2, 0, 1)); top = (Z[None, :] > Z[-1] - 0.3) & inner; rest = inner & ~top
        print(f"    速度差的分布：天花板下 0.3 m 的帶子（{int(top.sum())} 節點）rms|Δu| = {np.sqrt(np.mean(du[top] ** 2)):.3f} m/s、其餘（{int(rest.sum())} 節點）= {np.sqrt(np.mean(du[rest] ** 2)):.3f} m/s；帶子占全場 ‖Δu‖² 的 {np.sum(du[top] ** 2) / np.sum(du[inner] ** 2) * 100:.1f}%")
        pts_ = d["series_pts"]
        mp, mo = Pl_[inner].mean(), Po_[inner].mean()
        print(f"    探針節點的壓力（最後一張；去平均 = 減去內部節點平均：LBM {mp:.2f}、OpenFOAM {mo:.2f}）：")
        print(f"      {'探針':>4s}{'位置 (x,y) m':>16s}{'p_LBM':>9s}{'p_OF':>9s}{'原值差':>9s}{'去平均後差':>11s}")
        for q_, (i_, j_, x_, y_) in enumerate(pts_):
            i_, j_ = int(i_), int(j_); print(f"      P{q_:<3d}{'(%.2f, %.2f)' % (x_, y_):>16s}{Pl_[i_, j_]:9.2f}{Po_[i_, j_]:9.2f}{Pl_[i_, j_] - Po_[i_, j_]:9.2f}{(Pl_[i_, j_] - mp) - (Po_[i_, j_] - mo):11.2f}")
        ring = ~inner; rr = np.sqrt(np.mean(((Ul_ - Uo_)[ring]) ** 2)); ri = np.sqrt(np.mean(((Ul_ - Uo_)[inner]) ** 2))
        print(f"    最外一圈邊界節點（{int(ring.sum())} 個，不在上面的統計裡）的 rms|Δu| = {rr:.3f} m/s，內部 = {ri:.3f} m/s；圖上已把這一圈遮掉（NaN），因為 OpenFOAM 的值在那一圈是用最近格心外插，LBM 的值是邊界值，兩者不是同一種量")
    print("    ‖Δu‖/‖u_OF‖ 是全場相對 L2 差（越小越好）；Δp 原值包含兩邊壓力基準點不同造成的常數差，去平均值才是壓力分布形狀的差。")
    if a.png and last:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        st, Uo, Ul, Po, Pl = last; Uo = np.where(inner[..., None], Uo, np.nan); Ul = np.where(inner[..., None], Ul, np.nan); Po = np.where(inner, Po, np.nan); Pl = np.where(inner, Pl, np.nan); fig, ax = plt.subplots(2, 3, figsize=(15, 8))
        ext = [X[0], X[-1], Z[0], Z[-1]]
        for x, f, ttl in ((ax[0][0], np.hypot(Uo[..., 0], Uo[..., 1]), "OpenFOAM |u| (m/s)"), (ax[0][1], np.hypot(Ul[..., 0], Ul[..., 1]), "LBM |u| (m/s)"), (ax[0][2], np.hypot(*(Ul - Uo).transpose(2, 0, 1)), "|u_LBM − u_OF| (m/s)"),
                          (ax[1][0], Po - np.nanmean(Po), "OpenFOAM p − mean (m²/s²)"), (ax[1][1], Pl - np.nanmean(Pl), "LBM p − mean (m²/s²)"), (ax[1][2], (Pl - np.nanmean(Pl)) - (Po - np.nanmean(Po)), "Δp (m²/s²)")):
            im = x.imshow(f.T, origin="lower", extent=ext, aspect="equal", cmap="viridis" if "Δ" not in ttl and "−" not in ttl[:12] else "magma"); x.set_title(ttl + f"  step {st}", fontsize=9); x.set_xlabel("x (m)"); x.set_ylabel("y (m)"); fig.colorbar(im, ax=x, fraction=0.046)
        fig.tight_layout(); fig.savefig(a.png, dpi=120); print("已存圖：", a.png)

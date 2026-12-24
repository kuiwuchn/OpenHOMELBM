#!/usr/bin/env python3
"""E1.5.5 視覺化：LBM 與 OpenFOAM 的流場影片與圖片，並標出流向箭頭與壓力梯度方向（等壓線的法向量）。
需要 hs_common.py 在同一個資料夾。LBM 要用 apply_snap_patch.py 之後的 --snap-every 存的 *_snaps.npz。

每一張畫面（左：OpenFOAM，中：LBM，右：LBM − OpenFOAM；只給 --lbm 時只有中間那欄）：
  上排：速度大小 |u|（m/s）的顏色，疊上「流向箭頭」。箭頭長度固定，只表示方向；大小看顏色。右欄是速度差 |Δu|，箭頭是差向量 Δu 的方向。
  下排：壓力（m²/s²，各自減掉內部節點的平均值，因為兩個程式的壓力基準可以差一個常數）的顏色，疊上「等壓線」，
        以及「壓力梯度箭頭」＝等壓線的法向量，預設畫 −∇p（由高壓指向低壓，也是壓力推動流體的方向）。右欄是 Δp。
  兩個程式用同一組色標與同一組等壓線層級，色標範圍整段影片固定，所以可以直接比顏色與線。
  右欄的差只算內部節點，最外一圈遮成白框（那一圈 LBM 是邊界值、OpenFOAM 是離邊界半格的內插值，比的不是同一種量）。

用法：
  python make_e155_viz.py --lbm al_lbm_ie5_snaps.npz --foam al_foam --out e155_ie5
  輸出：e155_ie5.mp4（沒有 ffmpeg 就是 .gif）、e155_ie5_t6.84s.png（最後一個時間的圖；用 --png-times 1.37,2.05,6.84 指定其他時間）
  --arrow-step 4    每 4 個節點畫一支箭頭（n = 60 的格子 94×74，約 24×19 支；n = 120 請用 8）
  --pgrad-sign -1   壓力梯度箭頭方向：−1 畫 −∇p（高壓→低壓），+1 畫 +∇p（低壓→高壓）
  --fps 0           自動：畫面 ≤ 12 張用 2 fps，否則 20 fps

畫面數：影片的畫面就是檔案裡有的時間點，不做內插、不補畫面。*_snaps.npz 預設每 1000 步一張（10000 步只有 10 張），
  想要流暢的影片請重跑，每 100 步存一張（100 張）：
  LBM：原本的指令加上 --series-every 10 --snap-every 100，--out 換新名字
  OpenFOAM：在案例的 system/controlDict 設 writeControl timeStep; writeInterval 100; purgeWrite 0（ASCII 格式），重跑 foamRun
  OpenFOAM 的輸出時間與 LBM 的快照時間要對得上（同一個 Δt 時，兩邊都是第 100、200、… 步）；差超過半步會警告並略過那一張。
"""
import argparse, pathlib, re, sys
import numpy as np
from scipy.interpolate import griddata
import matplotlib.animation as animation
from hs_common import plt, T, blockmesh_info, numeric_dirs, ensure_dir, draw_bc_marks

ap = argparse.ArgumentParser()
ap.add_argument("--lbm", required=True); ap.add_argument("--foam", default=""); ap.add_argument("--out", default="e155_viz")
ap.add_argument("--fps", type=int, default=0); ap.add_argument("--dpi", type=int, default=110)
ap.add_argument("--arrow-step", type=int, default=4); ap.add_argument("--pgrad-sign", type=int, default=-1, choices=[-1, 1])
ap.add_argument("--png-times", default=""); ap.add_argument("--vmax", type=float, default=0); ap.add_argument("--no-mask", action="store_true")
ap.add_argument("--n-levels", type=int, default=13, help="等壓線的條數（對稱於 0）"); ap.add_argument("--no-video", action="store_true")
a = ap.parse_args()

# ── 讀資料 ──
s = np.load(a.lbm); X, Z = s["X"], s["Z"]; nx, ny = len(X), len(Z); dt = float(s["dt"]); steps = s["steps"]; tl = steps * dt
XX, ZZ = np.meshgrid(X, Z, indexing="ij"); q = np.c_[XX.ravel(), ZZ.ravel()]
inner = np.zeros((nx, ny), bool); inner[1:-1, 1:-1] = True
def rdf(path, vec):
    t = open(path, encoding="utf-8", errors="ignore").read()
    m = re.search(r"internalField\s+nonuniform List<%s>\s*\n(\d+)\s*\n\(" % ("vector" if vec else "scalar"), t)
    if not m: sys.exit(f"{path} 不是 nonuniform ASCII（請把 writeFormat 設成 ascii）")
    n = int(m.group(1))
    if vec: return np.array([[float(x) for x in v.split()] for v in re.findall(r"\(([^)]*)\)", t[m.end():])[:n]])[:, :2]
    return np.array([float(x) for x in t[m.end():].replace(")", " ").split()[:n]])
def interp(P, v):
    out = griddata(P, v, q, method="linear"); bad = np.isnan(out)
    if bad.any(): out[bad] = griddata(P, v, q[bad], method="nearest")
    return out.reshape(nx, ny)
frames = []   # dict(t, lbm=(ux,uy,p), foam=(ux,uy,p) or None)
if a.foam:
    case = pathlib.Path(a.foam); PO, _ = blockmesh_info(case); ds = [d for d in numeric_dirs(case) if float(d) > 0]; tf = np.array([float(d) for d in ds])
    for k in range(len(tl)):
        j = int(np.argmin(np.abs(tf - tl[k])))
        if abs(tf[j] - tl[k]) > 0.5 * dt: print(f"⚠ LBM t = {tl[k]:.4f} s 在 OpenFOAM 找不到對應時間（最近 {tf[j]:.4f} s，差超過半步），略過"); continue
        U = rdf(case / ds[j] / "U", True); p = rdf(case / ds[j] / "p", False)
        frames.append(dict(t=tl[k], lbm=(s["ux"][k].astype(float), s["uy"][k].astype(float), s["p"][k].astype(float)), foam=(interp(PO, U[:, 0]), interp(PO, U[:, 1]), interp(PO, p))))
    print(f"OpenFOAM：{case}，共 {len(frames)} 張與 LBM 時間對得上")
else:
    for k in range(len(tl)): frames.append(dict(t=tl[k], lbm=(s["ux"][k].astype(float), s["uy"][k].astype(float), s["p"][k].astype(float)), foam=None))
if not frames: sys.exit("沒有可畫的畫面")
if len(frames) <= 12: print(f"畫面只有 {len(frames)} 張（快照間隔大）。想要流暢影片，請照檔頭說明每 100 步存一張後重跑。")
names = (["OpenFOAM"] if a.foam else []) + ["LBM"]; diff = bool(a.foam)

def demean(p): return p - p[inner].mean()
def grad(p):   # 壓力梯度，p[nx,ny]，座標 X、Z
    return np.gradient(p, X, axis=0), np.gradient(p, Z, axis=1)

# ── 固定色標（整段影片不變）──
allspeed, allp, alldu, alldp = [], [], [], []
for f in frames:
    for key in ("lbm", "foam"):
        if f[key] is None: continue
        ux, uy, p = f[key]; allspeed.append(np.hypot(ux, uy)[inner]); allp.append(demean(p)[inner])
    if f["foam"] is not None:
        du = np.hypot(f["lbm"][0] - f["foam"][0], f["lbm"][1] - f["foam"][1]); alldu.append(du[inner]); alldp.append((demean(f["lbm"][2]) - demean(f["foam"][2]))[inner])
vmax = a.vmax or float(np.percentile(np.concatenate(allspeed), 99.8)); pmax = float(np.percentile(np.abs(np.concatenate(allp)), 99.5))
dumax = float(np.percentile(np.concatenate(alldu), 99.5)) if alldu else 1.0; dpmax = float(np.percentile(np.abs(np.concatenate(alldp)), 99.5)) if alldp else 1.0
levels = np.linspace(-pmax, pmax, a.n_levels)
ext = (X[0], X[-1], Z[0], Z[-1]); st = max(1, a.arrow_step); ix = np.arange(0, nx, st); iz = np.arange(0, ny, st)
AX, AZ = np.meshgrid(X[ix], Z[iz], indexing="ij")
cm_u = plt.get_cmap("viridis"); cm_d = plt.get_cmap("magma"); cm_p = plt.get_cmap("RdBu_r")
ring = np.ones((nx, ny), bool) if a.no_mask else inner
def tr(m): return np.ma.masked_invalid(np.where(np.ones_like(m, bool), m, np.nan).T)
def arrows(ax, vx, vy, thr, color):
    mag = np.hypot(vx, vy); ok = mag[np.ix_(ix, iz)] > thr
    ux = np.where(ok, (vx[np.ix_(ix, iz)] / np.where(mag[np.ix_(ix, iz)] > 0, mag[np.ix_(ix, iz)], 1)), np.nan)
    uy = np.where(ok, (vy[np.ix_(ix, iz)] / np.where(mag[np.ix_(ix, iz)] > 0, mag[np.ix_(ix, iz)], 1)), np.nan)
    ax.quiver(AX, AZ, ux, uy, color=color, pivot="mid", angles="xy", scale_units="xy", scale=1.0 / (0.8 * st * (X[1] - X[0])), width=0.0028, headwidth=3.5, headlength=4, headaxislength=3.5, zorder=3)

ncol = len(names) + (1 if diff else 0)
fig, axs = plt.subplots(2, ncol, figsize=(5.6 * ncol + 1.2, 9.6), squeeze=False, constrained_layout=True)
titles = names + ([T("LBM − OpenFOAM", "LBM − OpenFOAM")] if diff else [])
def draw(f):
    for ax in axs.ravel(): ax.clear()
    cols = []
    for j, n in enumerate(names):
        ux, uy, p = f["lbm"] if n == "LBM" else f["foam"]; cols.append((ux, uy, demean(p)))
    for j, (ux, uy, pd_) in enumerate(cols):
        a0, a1 = axs[0, j], axs[1, j]; sp = np.hypot(ux, uy)
        a0.imshow(sp.T, origin="lower", extent=ext, vmin=0, vmax=vmax, cmap=cm_u, aspect="equal", interpolation="bilinear")
        arrows(a0, ux, uy, 0.02 * vmax, "white"); a0.set_title(f"{titles[j]}：" + T("速度大小與流向", "speed and flow direction"), fontsize=11)
        a1.imshow(pd_.T, origin="lower", extent=ext, vmin=-pmax, vmax=pmax, cmap=cm_p, aspect="equal", interpolation="bilinear")
        a1.contour(X, Z, pd_.T, levels=levels, colors="k", linewidths=0.6, zorder=2)
        gx, gz = grad(pd_); arrows(a1, a.pgrad_sign * gx, a.pgrad_sign * gz, 0.02 * np.percentile(np.hypot(gx, gz), 99), "k")
        a1.set_title(f"{titles[j]}：" + T("壓力、等壓線、壓力梯度方向", "pressure, isobars, pressure-gradient direction"), fontsize=11)
    if diff:
        (lu, lv, lp), (fu, fv, fp) = cols[1], cols[0]; du, dv = lu - fu, lv - fv; dm = np.hypot(du, dv); dp = lp - fp
        m = np.where(ring, 1.0, np.nan); a0, a1 = axs[0, 2], axs[1, 2]
        a0.imshow((dm * m).T, origin="lower", extent=ext, vmin=0, vmax=dumax, cmap=cm_d, aspect="equal", interpolation="nearest")
        arrows(a0, np.where(ring, du, 0), np.where(ring, dv, 0), 0.1 * dumax, "white"); a0.set_title(titles[2] + "：" + T("速度差大小與方向", "velocity difference"), fontsize=11)
        a1.imshow((dp * m).T, origin="lower", extent=ext, vmin=-dpmax, vmax=dpmax, cmap=cm_p, aspect="equal", interpolation="nearest")
        a1.set_title(titles[2] + "：" + T("壓力差（去平均）", "pressure difference (demeaned)"), fontsize=11)
    for ax in axs.ravel():
        draw_bc_marks(ax, ext, lw=3)   # 藍＝左入口、紅＝右入口、綠＝天花板出口
        ax.set_xlabel(T("寬方向 x (m)", "width x (m)")); ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    for r in range(2): axs[r, 0].set_ylabel(T("高度 y (m)", "height y (m)"))
    fig.suptitle(T("物理時間", "physical time") + f" t = {f['t']:.3f} s（" + T("第", "step ") + f"{int(round(f['t'] / dt))}" + T("步", "") + "）", fontsize=13)
cbs = []
def make_cbs():
    sm_u = plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap=cm_u); sm_p = plt.cm.ScalarMappable(norm=plt.Normalize(-pmax, pmax), cmap=cm_p)
    c = fig.colorbar(sm_u, ax=axs[0, :len(names)].tolist(), shrink=0.8, location="bottom", pad=0.02); c.set_label(T("速度大小 |u|（m/s，物理單位）", "speed |u| (m/s)")); cbs.append(c)
    c = fig.colorbar(sm_p, ax=axs[1, :len(names)].tolist(), shrink=0.8, location="bottom", pad=0.02); c.set_label(T("壓力減去平均值（m²/s²，等壓線每條相差 %.2f）" % (levels[1] - levels[0]), "pressure minus mean (m²/s², isobar spacing %.2f)" % (levels[1] - levels[0]))); cbs.append(c)
    if diff:
        c = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, dumax), cmap=cm_d), ax=axs[0, 2], shrink=0.8, location="bottom", pad=0.02); c.set_label(T("|Δu|（m/s）", "|Δu| (m/s)"))
        c = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-dpmax, dpmax), cmap=cm_p), ax=axs[1, 2], shrink=0.8, location="bottom", pad=0.02); c.set_label(T("Δp（m²/s²）", "Δp (m²/s²)"))
sgn = "−∇p" if a.pgrad_sign < 0 else "+∇p"
note = T(f"箭頭長度固定，只表示方向。速度箭頭＝流向；壓力梯度箭頭＝{sgn}（等壓線的法向量，與黑色等壓線垂直）。藍／紅／綠邊＝左入口／右入口／天花板出口；右欄遮掉最外一圈。", f"Arrows have fixed length (direction only). Velocity arrows = flow direction; gradient arrows = {sgn} (normal to isobars). Outer ring masked in the right column.")
draw(frames[0]); make_cbs(); fig.get_layout_engine().set(rect=(0, 0.04, 1, 0.96)); fig.text(0.5, 0.012, note, ha="center", fontsize=9)

# ── 圖片 ──
def pick(t): return min(range(len(frames)), key=lambda i: abs(frames[i]["t"] - t))
want = [float(x) for x in a.png_times.split(",") if x.strip()] if a.png_times else [frames[-1]["t"]]
for t in want:
    f = frames[pick(t)]; draw(f); out = f"{a.out}_t{f['t']:.2f}s.png"; ensure_dir(out); fig.savefig(out, dpi=200); print(f"已存圖：{out}")

# ── 影片 ──
if not a.no_video and len(frames) >= 2:
    fps = a.fps or (2 if len(frames) <= 12 else 20)
    out = a.out + ".mp4"
    if animation.FFMpegWriter.isAvailable(): writer = animation.FFMpegWriter(fps=fps, bitrate=3500)
    else: out = a.out + ".gif"; print("找不到 ffmpeg，改存 gif（安裝：sudo apt install ffmpeg）"); writer = animation.PillowWriter(fps=fps)
    anim = animation.FuncAnimation(fig, lambda k: draw(frames[k]), frames=len(frames), interval=1000 / fps, blit=False)
    ensure_dir(out); print(f"輸出影片：{len(frames)} 張畫面，{fps} fps（每張都要重畫，慢機器可能要幾分鐘）", flush=True)
    anim.save(out, writer=writer, dpi=a.dpi); print(f"已存影片：{out}（約 {len(frames) / fps:.1f} 秒；畫面時間 {frames[0]['t']:.3f}～{frames[-1]['t']:.3f} s）")
elif not a.no_video: print("只有一張畫面，不輸出影片")

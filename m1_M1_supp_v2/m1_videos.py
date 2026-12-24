#!/usr/bin/env python3
"""M1 報告用影片（每支 10～30 秒，一支影片講一件事）。需要 ffmpeg。

  python m1_videos.py lag --lbm al_lbm_ie5.npz --foam al_foam --out vid_lag_n60.mp4
      時間差影片：入口升速與天花板出流，OpenFOAM／LBM 平移前／LBM 平移後；LBM 曲線從「原位」慢慢滑到「平移＋縮放後」，
      下排的 LBM − OpenFOAM 殘差同時縮小。要看清楚「平移了多少、如何判定」就看這支。
  python m1_videos.py fields --lbm al120_lbm_ie5_snaps.npz --foam al120_foam --out vid_fields_n120
      速度場／壓力場影片：直接呼叫你的 make_e155_viz.py（參數與你之前跑成功的那次相同）。
  python m1_videos.py banner --inp vid_fields_n120.mp4 --out vid_fields_n120_aligned.mp4
      在影片上方加一條「哪些參數有對齊、哪些無法對齊」的橫幅，老師不用問就看得到。
"""
import argparse, glob, pathlib, subprocess, sys
import numpy as np
def find_run_dir():
    here = pathlib.Path(__file__).resolve().parent
    for d in (here, here.parent, pathlib.Path.cwd()):
        if (d / "make_foam_case.py").exists(): return d
    sys.exit("找不到 make_foam_case.py：請把這幾個檔案放在你的 run/ 資料夾（和 make_foam_case.py、compare_aligned.py 同一層）再執行")
RUN = find_run_dir()
FONT_FILES = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", "/mnt/c/Windows/Fonts/msjh.ttc", "/mnt/c/Windows/Fonts/msjhbd.ttc",
              "/mnt/c/Windows/Fonts/mingliu.ttc", "/mnt/c/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc"]

def cjk_file():
    for f in FONT_FILES:
        if pathlib.Path(f).exists(): return f
    return None

# ───────── 時間差影片 ─────────
def load(lbm, foam):
    d = np.load(lbm); S = d["series"]; dt = float(d["dt"]); dx = float(d["dx"]); steps = np.rint(S[:, 1] / dt).astype(int)
    def flux(pn):
        rows = []
        files = sorted(glob.glob(f"{foam}/postProcessing/flux_{pn}/*/surfaceFieldValue.dat"), key=lambda p: float(pathlib.Path(p).parent.name))
        for f in files: rows += [[float(x) for x in l.split()[:2]] for l in open(f) if l.strip() and not l.startswith("#")]
        r = np.array(rows); _, k = np.unique(r[:, 0], return_index=True); return r[k]
    A, B, C = flux("sourceInlet_A"), flux("sourceInlet_B"), flux("ceilingReturn")
    def on(F):
        st = np.rint(F[:, 0] / dt).astype(int); ix = {s: k for k, s in enumerate(st)}; return np.array([F[ix[s], 1] for s in steps])
    return dict(t=S[:, 1], dt=dt, steps=steps, inflow=(S[:, 2], -(on(A) + on(B)) / dx), ceil=(S[:, 3], on(C) / dx))

def fit(t, yl, yo, steps, ramp=1.0, lagmax=40, win=1.0):
    xs = steps.astype(float); m = t <= ramp + win; best = None
    for L in np.arange(-lagmax, lagmax + 1e-9, 0.1):
        ys = np.interp(xs[m] - L, xs, yo); al = np.dot(yl[m], ys) / np.dot(ys, ys); rr = np.sqrt(np.mean((yl[m] - al * ys) ** 2))
        if best is None or rr < best[2]: best = (L, al, rr)
    return best[0], best[1]

def video_lag(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.animation as an, matplotlib.font_manager as fm
    cf = cjk_file()
    if cf: fm.fontManager.addfont(cf); plt.rcParams["font.sans-serif"] = [fm.FontProperties(fname=cf).get_name()]
    else: print("（沒有中文字型：圖上改用英文。WSL 可用 /mnt/c/Windows/Fonts/msjh.ttc，或 sudo apt install fonts-noto-cjk）")
    zh = lambda c, e: c if cf else e
    D = load(a.lbm, a.foam); t, dt, st = D["t"], D["dt"], D["steps"]; xs = st.astype(float); m = t <= a.tmax
    panels = []
    for nm, ttl in (("inflow", zh("入口升速", "Inlet ramp-up")), ("ceil", zh("天花板出流", "Ceiling outflow"))):
        yl, yo = D[nm]; L, al = fit(t, yl, yo, st); panels.append(dict(ttl=ttl, yl=yl, yo=yo, L=L, al=al, r0=np.sqrt(np.mean((yl - yo)[m] ** 2))))
    fig, ax = plt.subplots(2, 2, figsize=(12.8, 7.2), dpi=100, gridspec_kw={"height_ratios": [1.2, 1]}); arts = []
    for j, p in enumerate(panels):
        a0, a1 = ax[0, j], ax[1, j]
        a0.plot(t[m], p["yo"][m], color="#222", lw=2.6, label="OpenFOAM"); a0.plot(t[m], p["yl"][m], color="#d95f02", lw=1.6, ls="--", label=zh("LBM 平移前", "LBM before shift"))
        g, = a0.plot(t[m], p["yl"][m], color="#1b9e77", lw=2.0, label=zh("LBM 平移後", "LBM after shift")); a0.legend(loc="lower right", fontsize=11)
        a0.set_title(p["ttl"], fontsize=17); a0.set_ylabel(zh("流量 (m²/s)", "flux (m²/s)")); a0.grid(alpha=.25)
        a1.plot(t[m], (p["yl"] - p["yo"])[m], color="#d95f02", lw=1.4, ls="--"); r, = a1.plot(t[m], (p["yl"] - p["yo"])[m], color="#1b9e77", lw=1.8)
        a1.axhline(0, color="k", lw=.8); a1.set_ylabel(zh("LBM − OpenFOAM", "LBM − OpenFOAM")); a1.grid(alpha=.25)
        a1.set_xlabel(""); txt = a1.xaxis.label; txt.set_fontsize(12); arts.append((g, r, txt, p))
    fig.suptitle(zh("LBM 往 OpenFOAM 對齊：平移 L 步、振幅除以 α", "Aligning LBM to OpenFOAM: shift L steps, divide amplitude by α"), fontsize=18); fig.subplots_adjust(left=.08, right=.97, top=.86, bottom=.2, hspace=.45, wspace=.22)
    n1, n2, n3 = int(a.fps * 1.0), int(a.fps * (a.dur - 3.0)), int(a.fps * 2.0); N = n1 + n2 + n3
    def frame(k):
        f = 0.0 if k < n1 else 1.0 if k >= n1 + n2 else (1 - np.cos(np.pi * (k - n1) / n2)) / 2        # 0→1，緩入緩出
        for g, r, txt, p in arts:
            s = p["L"] * f; amp = p["al"] ** f; ys = np.interp(xs + s, xs, p["yl"]) / amp
            g.set_ydata(ys[m]); r.set_ydata((ys - p["yo"])[m]); rr = np.sqrt(np.mean((ys - p["yo"])[m] ** 2))
            txt.set_text(zh(f"平移 {s:+.1f} 步（{s * dt * 1e3:+.1f} ms），振幅 ÷ {amp:.3f}\n殘差 rms {rr:.3f}（平移前 {p['r0']:.3f}）", f"shift {s:+.1f} steps ({s * dt * 1e3:+.1f} ms), amplitude ÷ {amp:.3f}\nresidual rms {rr:.3f} (before {p['r0']:.3f})"))
        return []
    ani = an.FuncAnimation(fig, frame, frames=N, blit=False); ani.save(a.out, writer=an.FFMpegWriter(fps=a.fps, bitrate=3000)); print("已存", a.out)

# ───────── 速度場／壓力場影片（呼叫你的 make_e155_viz.py）─────────
def video_fields(a):
    cmd = [sys.executable, "make_e155_viz.py", "--lbm", a.lbm, "--foam", a.foam, "--out", a.out, "--duration", str(a.dur), "--arrow-step", "4", "--png-times", a.png_times]
    print("$", " ".join(cmd)); sys.exit(subprocess.run(cmd, cwd=RUN).returncode)

# ───────── 對齊參數橫幅 ─────────
def video_banner(a):
    cf = cjk_file()
    L1 = "已對齊：Δx、Δt、ν = 0.01 m²/s、入口終速 2.68 m/s、升速 1 s、幾何、入口節點數" if cf else "Aligned: dx, dt, nu = 0.01, inlet 2.68 m/s, ramp 1 s, geometry, inlet nodes"
    L2 = "無法對齊：LBM 弱可壓縮（Ma 0.087）、KEEP 0.8 數值阻尼、壓力求法、出口條件" if cf else "Not aligned: LBM weakly compressible (Ma 0.087), KEEP 0.8, pressure solver, outlet BC"
    tmp = RUN / "_banner1.txt", RUN / "_banner2.txt"; tmp[0].write_text(L1, encoding="utf-8"); tmp[1].write_text(L2, encoding="utf-8")
    ff = f":fontfile={cf}" if cf else ""
    vf = (f"pad=iw:ih+110:0:110:color=0x15222E,"
          f"drawtext=textfile={tmp[0]}{ff}:fontcolor=0x7FE0C8:fontsize=28:x=24:y=16,drawtext=textfile={tmp[1]}{ff}:fontcolor=0xF2B66D:fontsize=28:x=24:y=62")
    r = subprocess.run(["ffmpeg", "-y", "-i", a.inp, "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", a.out]); [t.unlink() for t in tmp]
    print("已存", a.out) if r.returncode == 0 else sys.exit("ffmpeg 失敗")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("lag"); p.add_argument("--lbm", required=True); p.add_argument("--foam", required=True); p.add_argument("--out", default="vid_lag.mp4")
    p.add_argument("--tmax", type=float, default=3.0); p.add_argument("--dur", type=float, default=12.0); p.add_argument("--fps", type=int, default=20)
    p = sp.add_parser("fields"); p.add_argument("--lbm", required=True); p.add_argument("--foam", required=True); p.add_argument("--out", required=True)
    p.add_argument("--dur", type=float, default=10); p.add_argument("--png-times", default="0.68,1.37,2.05,3.42,6.84")
    p = sp.add_parser("banner"); p.add_argument("--inp", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args(); {"lag": video_lag, "fields": video_fields, "banner": video_banner}[a.cmd](a)

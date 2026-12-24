#!/usr/bin/env python3
"""M1 報告用影片（每支 10～30 秒，一支影片講一件事）。需要 ffmpeg。

  python m1_videos.py lag --lbm al_lbm_ie5.npz --foam al_foam --out vid_lag_n60.mp4
      時間差影片：入口升速與天花板出流，OpenFOAM／LBM 平移前／LBM 平移後；LBM 曲線從「原位」慢慢滑到「平移＋縮放後」，
      下排的 LBM - OpenFOAM 殘差同時縮小。要看清楚「平移了多少、如何判定」就看這支。
  python m1_videos.py ma --run al_lbm_ie5.npz:al_foam:"Ma 0.087" --run al_lbm_ie5_u025.npz:al_foam_u025:"Ma 0.043" --out vid_ma.mp4
      降低 Ma 影片：天花板出流，OpenFOAM 與兩組 LBM 一起畫出來，右邊是 LBM - OpenFOAM；底下寫每組的 α 與時間差。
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

ENGLISH_ONLY = True      # 影片與圖片一律用英文（M1 報告要求）；要改回中文設成 False
def cjk_file():
    if ENGLISH_ONLY: return None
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
    plt.rcParams["axes.unicode_minus"] = False; zh = lambda c, e: c if cf else e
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
        a1.axhline(0, color="k", lw=.8); a1.set_ylabel(zh("LBM - OpenFOAM", "LBM - OpenFOAM")); a1.grid(alpha=.25)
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


# ───────── 降低 Ma 影片：天花板出流，多組 LBM 對同一個 OpenFOAM ─────────
def video_ma(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.animation as an, matplotlib.font_manager as fm
    cf = cjk_file()
    if cf: fm.fontManager.addfont(cf); plt.rcParams["font.sans-serif"] = [fm.FontProperties(fname=cf).get_name()]
    plt.rcParams["axes.unicode_minus"] = False; zh = lambda c, e: c if cf else e
    runs = []
    for spec in a.run:
        lbm, foam, label = (spec.split(":") + [""])[:3]; D = load(lbm, foam); t = D["t"]; yl, yo = D["ceil"]
        L, al = fit(t, yl, yo, D["steps"]); runs.append(dict(t=t, yl=yl, yo=yo, L=L, al=al, dt=D["dt"], label=label or lbm))
    cols = ["#d95f02", "#1b9e77", "#7570b3"]; m0 = runs[0]["t"] <= a.tmax
    fig, ax = plt.subplots(1, 2, figsize=(12.8, 7.2), dpi=100); a0, a1 = ax
    R0 = runs[0]; a0.plot(R0["t"][m0], R0["yo"][m0], color="#222", lw=2.6, label="OpenFOAM"); lines = []
    for k, R in enumerate(runs):
        m = R["t"] <= a.tmax; l, = a0.plot([], [], color=cols[k], lw=2.0, label=R["label"]); r, = a1.plot([], [], color=cols[k], lw=1.8, label=R["label"]); lines.append((l, r, m, R))
        a1.set_xlim(0, a.tmax); a0.set_xlim(0, a.tmax)
    ally = np.concatenate([R["yl"][R["t"] <= a.tmax] for R in runs] + [R0["yo"][m0]]); a0.set_ylim(min(0, ally.min()), ally.max() * 1.08)
    res = np.concatenate([(R["yl"] - R["yo"])[R["t"] <= a.tmax] for R in runs]); a1.set_ylim(res.min() * 1.15, res.max() * 1.15); a1.axhline(0, color="k", lw=.8)
    a0.set_title(zh("天花板出流", "Ceiling outflow"), fontsize=17); a1.set_title(zh("LBM - OpenFOAM", "LBM - OpenFOAM"), fontsize=17)
    a0.set_ylabel(zh("流量 (m²/s)", "flux (m²/s)")); a0.set_xlabel(zh("時間 (s)", "time (s)")); a1.set_xlabel(zh("時間 (s)", "time (s)"))
    for x in (a0, a1): x.grid(alpha=.25); x.legend(loc="lower right", fontsize=12)
    info = "\n".join(zh(f"{R['label']}：α = {R['al']:.3f}，時間差 {R['L'] * R['dt'] * 1e3:+.1f} ms（{R['L']:+.1f} 步）", f"{R['label']}: α = {R['al']:.3f}, lag {R['L'] * R['dt'] * 1e3:+.1f} ms ({R['L']:+.1f} steps)") for R in runs)
    fig.suptitle(zh(a.title or "降低 Ma，LBM 的天花板出流更接近 OpenFOAM", a.title or "Lower Ma brings LBM ceiling outflow closer to OpenFOAM"), fontsize=18)
    fig.text(.5, .03, info, ha="center", fontsize=14); fig.subplots_adjust(left=.08, right=.97, top=.87, bottom=.2, wspace=.2)
    n1 = int(a.fps * (a.dur - 2.0)); N = n1 + int(a.fps * 2.0)
    def frame(k):
        f = min(k / n1, 1.0)
        for l, r, m, R in lines:
            idx = np.where(m)[0]; j = idx[:max(2, int(len(idx) * f))]; l.set_data(R["t"][j], R["yl"][j]); r.set_data(R["t"][j], (R["yl"] - R["yo"])[j])
        return []
    ani = an.FuncAnimation(fig, frame, frames=N, blit=False); ani.save(a.out, writer=an.FFMpegWriter(fps=a.fps, bitrate=3000)); print("已存", a.out)

# ───────── 速度場／壓力場影片（呼叫你的 make_e155_viz.py）─────────
def video_fields(a):
    cmd = [sys.executable, "make_e155_viz.py", "--lbm", a.lbm, "--foam", a.foam, "--out", a.out, "--duration", str(a.dur), "--arrow-step", "4", "--png-times", a.png_times]
    print("$", " ".join(cmd)); sys.exit(subprocess.run(cmd, cwd=RUN).returncode)

# ───────── 對齊參數橫幅 ─────────
def video_banner(a):        # 橫幅先用 matplotlib 畫成圖（中文字型和其他影片一樣可靠），再用 ffmpeg 疊在影片上方
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
    cf = cjk_file()
    if cf: fm.fontManager.addfont(cf); plt.rcParams["font.sans-serif"] = [fm.FontProperties(fname=cf).get_name()]
    L1 = "已對齊：Δx、Δt、ν = 0.01 m²/s、入口終速 2.68 m/s、升速 1 s、幾何、入口節點數" if cf else "Aligned: dx, dt, nu = 0.01, inlet 2.68 m/s, ramp 1 s, geometry, inlet nodes"
    L2 = "無法對齊：LBM 弱可壓縮（Ma 0.087）、KEEP 0.8 數值阻尼、壓力求法、出口條件" if cf else "Not aligned: LBM weakly compressible (Ma 0.087), KEEP 0.8, pressure solver, outlet BC"
    w, h = [int(x) for x in subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", a.inp], text=True).strip().split(",")[:2]]
    bh = 110; fig = plt.figure(figsize=(w / 100, bh / 100), dpi=100, facecolor="#15222E"); fig.text(.012, .72, L1, color="#7FE0C8", fontsize=22, va="center"); fig.text(.012, .27, L2, color="#F2B66D", fontsize=22, va="center")
    png = RUN / "_banner.png"; fig.savefig(png, dpi=100, facecolor="#15222E"); plt.close(fig)
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.inp, "-i", str(png), "-filter_complex", f"[0:v]pad=iw:ih+{bh}:0:{bh}:color=0x15222E[v];[v][1:v]overlay=0:0",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", a.out]); png.unlink()
    print("已存", a.out) if r.returncode == 0 else sys.exit("ffmpeg 失敗")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("lag"); p.add_argument("--lbm", required=True); p.add_argument("--foam", required=True); p.add_argument("--out", default="vid_lag.mp4")
    p.add_argument("--tmax", type=float, default=3.0); p.add_argument("--dur", type=float, default=12.0); p.add_argument("--fps", type=int, default=20)
    p = sp.add_parser("ma"); p.add_argument("--run", action="append", required=True, help="LBM.npz:foam資料夾:圖例，可重複 2～3 次"); p.add_argument("--out", default="vid_ma.mp4")
    p.add_argument("--title", default=""); p.add_argument("--tmax", type=float, default=3.0); p.add_argument("--dur", type=float, default=10.0); p.add_argument("--fps", type=int, default=20)
    p = sp.add_parser("fields"); p.add_argument("--lbm", required=True); p.add_argument("--foam", required=True); p.add_argument("--out", required=True)
    p.add_argument("--dur", type=float, default=10); p.add_argument("--png-times", default="0.68,1.37,2.05,3.42,6.84")
    p = sp.add_parser("banner"); p.add_argument("--inp", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args(); {"lag": video_lag, "ma": video_ma, "fields": video_fields, "banner": video_banner}[a.cmd](a)

#!/usr/bin/env python3
"""T1.3 的 LBM 平塞流測試：量壓力波（弱可壓縮）。放在 repo 根目錄，和 couette_lbm.py 同層。
案例：長 L = nx−1、寬 ny−1 的管；左邊整個是速度入口（用 smoothstep 在 T 步內升到 U0）；右邊是壓力出口（密度固定 = 1）；上下是自由滑移壁。
不可壓縮的 NS 預期：管內速度處處 = 入口速度，壓力對 x 線性、梯度 = −ρ·dU/dt。LBM 的壓力波速有限（c_s = 1/√3 格/步），所以入口一變，管裡會有來回的壓力波（四分之一波長模態，週期預期 4L/c_s）。
輸出：穩態的 u/U0 與 ρ−1（相對於出口的 1）；升速結束後的振盪週期（FFT）、各個窗口的振盪幅度、幅度的 e 折衰減時間。全部格子單位。
注意：這個幾何有「角落仍是壁面」的效應（程式會把四個角落節點保持成壁面），所以穩態的 u/U0 會比 1 小幾個百分點（H=20 時約 3%）；本腳本把它當作穩態值回報，振盪幅度用 U0 當分母。
用法：python plug_flow_lbm.py                                    # 預設：τ=1、U0=0.05、T=800
      python plug_flow_lbm.py --tau 0.6 1.0 1.5                    # 掃 τ（τ = 0.6 最慢）
      python plug_flow_lbm.py --u0 0.025 0.05 0.1                  # 掃 Ma
      python plug_flow_lbm.py --ramp 200 400 800 1600 3200         # 掃升速時間
"""
import argparse, itertools, math, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from envs.lbm_datacenter.sim2d import LBM2D

def run(nx, ny, tau, u0, T, tail, win=1500, every=20):
    nu = (tau - 0.5) / 3.0; L = nx - 1; cs = 1 / math.sqrt(3)
    spec = {"left": [{"nodes": [1, ny - 1], "kind": "inlet", "value": [u0, 0.0], "gain": {"type": "smoothstep", "steps": T}}],
            "right": [{"nodes": [1, ny - 1], "kind": "pressure_outlet", "value": [1.0, 0.0]}],
            "top": [{"nodes": [1, nx - 1], "kind": "free_slip"}], "bottom": [{"nodes": [1, nx - 1], "kind": "free_slip"}]}
    sim = LBM2D(nx, ny, nu, bc_type=(0, 0, 0, 0), bc_value=[(0, 0)] * 4, boundary_segments=spec)
    jm, xm = ny // 2, nx // 2; n_rec = []; um = []; rin = []
    nsteps = T + tail; t0 = time.time()
    for n in range(1, nsteps + 1):
        sim.step(1)
        if n % every == 0:
            f = sim.fields(); n_rec.append(n); um.append(float(f["u"][xm, jm, 0])); rin.append(float(f["rho"][2, jm]))
    n_rec = np.array(n_rec); um = np.array(um); rin = np.array(rin)
    last = n_rec > nsteps - win; u_ss = um[last].mean() / u0; rho_ss = rin[last].mean() - 1
    start = T + 400; m = n_rec > start; d = um[m] - u_ss * u0
    amps = []; 
    for a in range(start, nsteps - win + 1, win):
        w = (n_rec > a) & (n_rec <= a + win); x = um[w]; amps.append((a + win / 2, (x.max() - x.min()) / 2 / u0))
    seg = (n_rec > start) & (n_rec <= start + 6000); dd = um[seg] - um[seg].mean()
    if len(dd) > 16:
        f_ = np.fft.rfftfreq(len(dd), d=every); sp = np.abs(np.fft.rfft(dd * np.hanning(len(dd)))); k = int(np.argmax(sp[1:]) + 1); period = 1 / f_[k]
    else: period = float("nan")
    # 零交越週期：把 u_mid 減去穩態值，找由負轉正的過零點（線性內插），取間隔的平均；只用升速結束後幅度還夠大的前面一段
    seg2 = (n_rec > start) & (n_rec <= start + 9000); tt2 = n_rec[seg2].astype(float); x2 = um[seg2] - u_ss * u0; zc = []
    for k in range(1, len(x2)):
        if x2[k - 1] < 0 <= x2[k]: zc.append(tt2[k - 1] + (0 - x2[k - 1]) / (x2[k] - x2[k - 1]) * (tt2[k] - tt2[k - 1]))
    period_zc = float(np.mean(np.diff(zc))) if len(zc) >= 4 else float("nan")
    good = [(t, a) for t, a in amps if a > 2e-4]
    if len(good) >= 3:
        tt = np.array([g[0] for g in good]); aa = np.log([g[1] for g in good]); slope = np.polyfit(tt, aa, 1)[0]; efold = -1 / slope if slope < 0 else float("inf")
    else: efold = float("nan")
    return dict(u_ss=u_ss, rho_ss=rho_ss, period=period, period_zc=period_zc, period_pred=4 * L / cs, amps=amps, efold=efold, time=time.time() - t0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=81); ap.add_argument("--ny", type=int, default=21)
    ap.add_argument("--tau", type=float, nargs="+", default=[1.0]); ap.add_argument("--u0", type=float, nargs="+", default=[0.05]); ap.add_argument("--ramp", type=int, nargs="+", default=[800])
    ap.add_argument("--tail", type=int, default=24000, help="升速結束後再跑幾步")
    a = ap.parse_args(); L = a.nx - 1
    print(f"平塞流：{a.nx}×{a.ny}（L={L}）；聲波來回 L/c_s = {L*math.sqrt(3):.0f} 步；四分之一波長週期 4L/c_s = {4*L*math.sqrt(3):.0f} 步")
    print("  τ     U0      升速T   穩態 u/U0   穩態 ρ−1     振盪週期(FFT)  零交越週期   首窗幅度(%U0)   幅度 e 折衰減(步)   耗時")
    for tau, u0, T in itertools.product(a.tau, a.u0, a.ramp):
        r = run(a.nx, a.ny, tau, u0, T, a.tail)
        a0 = r["amps"][0][1] * 100 if r["amps"] else float("nan")
        print(f"  {tau:<4g}  {u0:<6g}  {T:6d}   {r['u_ss']:.4f}     {r['rho_ss']:+.3e}   {r['period']:6.0f}        {r['period_zc']:7.1f}     {a0:8.2f}        {r['efold']:8.0f}            {r['time']:.0f}s", flush=True)

#!/usr/bin/env python3
"""E1.3.5 補：振盪的空間形狀。放 tools/。需要 lbm_hotaisle.py 用 --save-frames N 存的速度大小畫面（npz 的 frames_speed、frame_steps）。
  python tools/analyze_modeshape.py e5_modes_k0_nu0.05.npz [--last 600] [--png modes.png]
做法：取最後 --last 張畫面，每個節點去掉時間平均，找整個場能量最強的週期 P0，算每個節點在 P0 的複數振幅 A(x, y)。
  站波 → 把全場的共同相位轉掉後，實部 R 帶幾乎全部能量（虛部／實部能量比很小）；行進波 → 比值接近 1。
  數 R 沿 x、沿 y 的節線（正負號變換）數 n_x、n_y，對照封閉矩形的聲學模態週期 T = 2 / (c sqrt((n_x/W)² + (n_y/H)²))。
注意：畫面存的是速度大小（不是 u_y），所以形狀是 |u| 的波動，只能當定性參考。
"""
import argparse, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("--last", type=int, default=600)
ap.add_argument("--pmin", type=float, default=60); ap.add_argument("--pmax", type=float, default=1000)
ap.add_argument("--png", default=""); a = ap.parse_args()
d = np.load(a.npz, allow_pickle=True)
fr = d["frames_speed"].astype(np.float64); st = d["frame_steps"]
if len(fr) < 50: raise SystemExit("畫面太少：要用 --save-frames N 重跑")
fr, st = fr[-a.last:], st[-a.last:]; n = len(fr); ds = float(np.median(np.diff(st))); nx, ny = fr.shape[1:]
W, H = nx - 1, ny - 1; c = 1 / np.sqrt(3)
X = fr - fr.mean(0); w = np.hanning(n)[:, None, None]
F = np.fft.rfft(X * w, axis=0); fq = np.fft.rfftfreq(n, d=ds); P = (np.abs(F) ** 2).sum((1, 2)); P[0] = 0
per = np.where(fq > 0, 1 / np.maximum(fq, 1e-12), np.inf); ok = (per >= a.pmin) & (per <= a.pmax)
idx = np.where(ok)[0]; k0 = idx[np.argmax(P[idx])]
order = idx[np.argsort(P[idx])[::-1]]; tops = []
for k in order:
    if all(abs(k - j) > 3 for j in tops): tops.append(k)
    if len(tops) == 3: break
print(f"{a.npz}: 取最後 {n} 張（間隔 {ds:g} 步，共 {n*ds:.0f} 步）網格 {nx}×{ny}")
print("  能量最強的週期：" + "；".join(f"{per[k]:.0f} 步（相對 {P[k]/P[k0]:.2f}）" for k in tops))
A = F[k0]; th = 0.5 * np.angle((A ** 2).sum()); R = (A * np.exp(-1j * th)).real; I = (A * np.exp(-1j * th)).imag
ratio = (I ** 2).sum() / max((R ** 2).sum(), 1e-30)
print(f"  週期 {per[k0]:.0f} 步：虛部／實部能量比 {ratio:.3f}（≪1 = 站波；≈1 = 行進波）")
def crossings(v, thr):
    s = np.sign(np.where(np.abs(v) > thr, v, 0)); s = s[s != 0]; return int((s[1:] != s[:-1]).sum()) if len(s) > 1 else 0
thr = 0.2 * np.abs(R).max()
cx = [crossings(R[:, j], thr) for j in range(1, ny - 1) if np.abs(R[:, j]).max() > thr]
cy = [crossings(R[i, :], thr) for i in range(1, nx - 1) if np.abs(R[i, :]).max() > thr]
nxm = int(np.median(cx)) if cx else 0; nym = int(np.median(cy)) if cy else 0
print(f"  節線數（中位數）：沿 x {nxm} 條、沿 y {nym} 條（門檻 = 最大振幅的 20%）")
print(f"  對照（封閉矩形聲學模態，c = 1/√3 格／步，W = {W}、H = {H} 格）：")
cand = []
for i in range(0, 4):
    for j in range(0, 4):
        if i == j == 0: continue
        cand.append((2 / (c * np.hypot(i / W, j / H)), i, j))
for T, i, j in sorted(cand, key=lambda t: abs(t[0] - per[k0]))[:4]:
    print(f"    (n_x,n_y)=({i},{j})：T = {T:.0f} 步（與量到的差 {100*(per[k0]-T)/T:+.0f}%）")
if nxm or nym:
    T = 2 / (c * np.hypot(nxm / W, nym / H)); print(f"  由數到的節線 ({nxm},{nym}) 算的週期 {T:.0f} 步；量到 {per[k0]:.0f}（差 {100*(per[k0]-T)/T:+.0f}%）")
if a.png:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    im = ax[0].imshow(np.abs(A).T, origin="lower", aspect="equal"); ax[0].set_title("amplitude |A| at period %.0f steps" % per[k0]); plt.colorbar(im, ax=ax[0], fraction=0.04)
    m = np.abs(R).max(); im = ax[1].imshow(R.T, origin="lower", aspect="equal", cmap="RdBu_r", vmin=-m, vmax=m); ax[1].set_title("in-phase part R (sign = phase)"); plt.colorbar(im, ax=ax[1], fraction=0.04)
    for x in ax: x.set_xlabel("x node"); x.set_ylabel("y node")
    fig.tight_layout(); fig.savefig(a.png, dpi=120); print("已存圖：", a.png)

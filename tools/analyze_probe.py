#!/usr/bin/env python3
"""E1.3.5：資料中心剖面的橫向駐波分析。放在 tools/（或 repo 根目錄）。
讀 lbm_hotaisle.py 用 --probe-steps 存下的 npz（probe：每步一列，[ρ 中心, ρ 近天花板, ρ 近地板, u_y 中心, u_y 近天花板, u_y 近地板]），
以及 trace（每個窗口的最大速度、密度範圍），回答兩件事：
  1. 振盪週期是橫向（≈ 2W/c 或 W/c）、縱向（≈ 4H/c）還是別的？
  2. 振幅是增長還是衰減？增長／衰減率（e 折時間，步）。
用法：python analyze_probe.py a.npz b.npz ... [--tail 0.5]
"""
import argparse, numpy as np

NAMES = ("ρ中心", "ρ近天花板", "ρ近地板", "uy中心", "uy近天花板", "uy近地板")

def dominant(x, n=3):
    x = x - x.mean(); w = np.hanning(len(x)); L = 8 * len(x)
    sp = np.abs(np.fft.rfft(x * w, L)); fr = np.fft.rfftfreq(L, 1.0); sp[0] = 0
    out = []; s = sp.copy()
    for _ in range(n):
        k = int(np.argmax(s));
        if s[k] <= 0: break
        out.append((1.0 / fr[k], s[k] / sp.max())); lo, hi = max(0, k - 24), k + 25; s[lo:hi] = 0
    return out

def envelope_rate(x, win):
    """每個窗口的 (max−min)/2 → 對時間做 log 線性擬合；回傳 e 折時間（步；正=增長，負=衰減）與窗口幅度。"""
    n = len(x) // win
    if n < 3: return None, []
    amp = np.array([(x[i*win:(i+1)*win].max() - x[i*win:(i+1)*win].min()) / 2 for i in range(n)])
    t = (np.arange(n) + 0.5) * win
    if np.any(amp <= 0): return None, amp
    s = np.polyfit(t, np.log(amp), 1)[0]
    return (1.0 / s if abs(s) > 1e-12 else np.inf), amp

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+")
    ap.add_argument("--tail", type=float, default=1.0, help="只用 probe 記錄最後這個比例（預設全部）")
    a = ap.parse_args()
    for fn in a.files:
        d = np.load(fn, allow_pickle=True)
        pr = d["probe"]; nx, ny = int(d["nx"]), int(d["ny"])
        W, H = nx - 1, ny - 1                      # 節點數（格距單位）
        c = 1 / np.sqrt(3)
        ref = {"W/c": W / c, "2W/c": 2 * W / c, "4H/c": 4 * H / c, "2H/c": 2 * H / c}
        print(f"\n=== {fn} ===  nx={nx} ny={ny} τ={float(d['tau']):.4f} 收斂={bool(d['converged'])}")
        print("  對照週期（步）：" + "；".join(f"{k} = {v:.0f}" for k, v in ref.items()))
        tr = d["trace"] if "trace" in d.files else np.zeros((0, 8))
        if len(tr) >= 4:
            um = tr[:, 2]; st = tr[:, 0]; ok = np.isfinite(um) & (um > 0)
            h = max(1, len(um) // 2)
            sl = np.polyfit(st[ok][-h:], np.log(um[ok][-h:]), 1)[0] if ok.sum() > 3 else np.nan
            print(f"  trace：最後一個窗口最大速度 {um[-1]:.3f}；後半段 ln(umax) 斜率 {sl:.2e}/步（≈ e 折時間 {1/sl if sl else np.inf:.0f} 步；>0 增長、<0 衰減）；密度範圍 {tr[-1,3]:.4f}～{tr[-1,4]:.4f}")
        if pr.size == 0:
            print("  沒有 probe 資料（跑的時候要加 --probe-steps N）"); continue
        pr = pr[int(len(pr) * (1 - a.tail)):]
        print(f"  probe：{len(pr)} 步")
        for k in (0, 1, 2, 3, 4, 5):
            x = pr[:, k]
            if not np.all(np.isfinite(x)): print(f"  {NAMES[k]}：含 NaN（已發散）"); continue
            dom = dominant(x)
            tau_e, amp = envelope_rate(x, win=max(200, len(x) // 10))
            s = "；".join(f"週期 {p:.0f} 步（相對強度 {r:.2f}）" for p, r in dom)
            near = []
            if dom:
                p0 = dom[0][0]
                near = [k2 for k2, v in ref.items() if abs(p0 - v) / v < 0.15]
            te = "—" if tau_e is None else (f"{tau_e:+.0f} 步" if np.isfinite(tau_e) else "∞")
            print(f"  {NAMES[k]}：起伏 {pr[:,k].max()-pr[:,k].min():.2e}；{s}；最強週期接近 {near or '無'}；窗口幅度 e 折時間 {te}")

if __name__ == "__main__":
    main()

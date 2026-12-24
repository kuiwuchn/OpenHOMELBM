"""熱通道「橫截面」的 LBM 模擬（對應 make_foam_case.py 的 OpenFOAM 案例）。

用法：python tools/lbm_hotaisle.py [--dx 0.036667] [--u-lbm 0.05] [--max-time-s 20] [--tol 1e-5] [--window 2000] [--out lbm_hs_coarse]
物理條件和 OpenFOAM 完全一樣（NVIDIA 參考設定的橫截面）：
  通道寬 3.41020 m（x）、高 2.67516 m（y，天花板在上）；左右兩側各有入口（高度 0～2.2 m，速度 2.68 m/s 水平朝內）；
  天花板整面固定壓力出口；地板與兩側 2.2 m 以上是無滑移牆；ν = 0.01 m²/s；初始速度 0；機箱 0 個（--servers 1 可放 1 個，沿用原 LBM 排法）。
LBM 的做法：入口用 1 秒線性升速（避免突然起跑的壓縮波，不影響穩態）；每 window 步算一次收斂指標
  R = ‖u(n) − u(n−window)‖ / ‖u(n)‖，小於 tol 就停；上限 max-time-s 秒（物理時間）。
輸出：<out>.npz（場、通量、耗時、收斂歷史）與印出摘要。
"""
import argparse, pathlib, sys, time
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "tools" else HERE
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import numpy as np
from envs.lbm_datacenter.sim2d import LBM2D
from physical_config import resolve, load_jsonc

ap = argparse.ArgumentParser()
ap.add_argument("--phys", default=""); ap.add_argument("--dx", type=float, default=2.2 / 60)
ap.add_argument("--u-lbm", type=float, default=0.05); ap.add_argument("--max-time-s", type=float, default=20.0)
ap.add_argument("--tol", type=float, default=1e-5); ap.add_argument("--window", type=int, default=2000)
ap.add_argument("--ramp-s", type=float, default=None); ap.add_argument("--ramp-type", default="ramp", choices=["ramp", "smoothstep"]); ap.add_argument("--init-from", default=""); ap.add_argument("--servers", type=int, default=0)
ap.add_argument("--out", default="lbm_hotaisle")
ap.add_argument("--nu", type=float, default=0.01)
ap.add_argument("--n-inlet", type=int, default=0)      # 入口高度 2.2 m 分成幾格（> 0 時 Δx = 2.2 / n，精確值；粗網格 60、細網格 120）；0＝用 --dx
ap.add_argument("--inlet-extra", type=float, default=0.0)   # 入口範圍往外多算幾格：0＝節點 1..n−1（少一格）；0.5＝節點 1..n（入口通量剛好 2.2 m × U）      # 運動黏滯係數（診斷用；預設 NVIDIA 的 0.01）
ap.add_argument("--outlet-kind", default="pressure_outlet", choices=["pressure_outlet", "outlet"])   # 診斷用：outlet＝零梯度（沒有壓力基準）
ap.add_argument("--avg-steps", type=int, default=0)     # 結束後再跑 N 步，每 10 步取一次 u，存時間平均場（u_avg）
ap.add_argument("--probe-steps", type=int, default=0)   # 結束後再逐步取樣 N 步的密度與 u_y（診斷振盪的頻率用）
ap.add_argument("--server-rect", default="")        # "x0,x1,y0,y1"（公尺，從左下角量）：放一個矩形機箱，位置照這組座標（不經過原排法）
ap.add_argument("--exact-coords", action="store_true")   # 節點座標直接用 i×Δx、j×Δx（通道尺寸就是 (nx−1)Δx×(ny−1)Δx，不再伸縮到 NVIDIA 的 3.4102×2.67516）
ap.add_argument("--save-frames", type=int, default=0)   # 每 N 步存一張速度大小的畫面（做影片用；0＝不存）
ap.add_argument("--init-uy-mps", type=float, default=0.0)   # 實驗用：整個場一開始就有往上的均勻速度（m/s）；預設 0＝從靜止開始
ap.add_argument("--series-every", type=int, default=0); ap.add_argument("--series-points", default="0.5,0.5;0.25,0.5;0.5,0.9;0.1,0.4")
ap.add_argument("--snap-every", type=int, default=0)   # E1.5.5：每 N 步存整個場（需 --series-every，N 為其倍數）
ap.add_argument("--trace", action="store_true")      # 每個視窗印最大速度與密度範圍（診斷不穩定用）
a = ap.parse_args()
RAMP = a.ramp_s if a.ramp_s is not None else (0.005 if a.init_from else 1.0)      # 入口升速時間（s）：預設 1 s；暖啟動時初始場已經是穩態，入口直接全速
W, H, HI, U_PHYS, NU = 3.41020025840894, 2.67516000299003, 2.2, 2.68, a.nu


def find_phys():
    for c in ([pathlib.Path(a.phys)] if a.phys else []) + [HERE / "datacenter2d_phys.jsonc", ROOT / "configs" / "realtime_2d" / "datacenter2d_phys.jsonc"]:
        if c.is_file(): return c
    sys.exit("找不到 datacenter2d_phys.jsonc，請用 --phys 指定")


dx = (HI / a.n_inlet) if a.n_inlet > 0 else a.dx; dt = a.u_lbm * dx / U_PHYS
nx_, ny_ = round(W / dx) + 1, round(H / dx) + 1; Lx_edge = (nx_ - 1) * dx       # 上邊整面出口的長度（節點 1～nx−2）
base = load_jsonc(str(find_phys())); ph = base["physical"]
ph.pop("inlet_perturbation", None); ph.pop("geometry", None)
ph["domain"] = {"length_m": W, "height_m": H}; ph["U_phys_mps"] = U_PHYS; ph["nu_phys_m2ps"] = NU; ph["Re_length"] = W
inlet = {"kind": "inlet", "from_m": 0.0, "to_m": HI + a.inlet_extra * dx, "speed_mps": U_PHYS, "time": {"type": a.ramp_type, "duration_s": RAMP}}
ph["boundaries"] = {"left": [dict(inlet)], "right": [dict(inlet)], "top": [{"kind": a.outlet_kind, "from_m": 0.0, "to_m": Lx_edge}]}
base["numerics"] = {"dx_m": dx, "dt_s": dt, "per_frame_steps": 5, "transient_flow_throughs": 3}
out, rep, warn = resolve(base)
L = out["lbm"]; F = L["flow"]; nx, ny = L["nx"], L["ny"]; sc = out["env"]["server_config"]
solids = []
if a.server_rect:                                    # 指定矩形機箱：頂點與位置都換成「格」為單位
    x0_, x1_, y0_, y1_ = [float(v) for v in a.server_rect.split(",")]
    hw_, hh_ = (x1_ - x0_) / 2 / dx, (y1_ - y0_) / 2 / dx
    solids = [{"vertices": [[-hw_, -hh_], [hw_, -hh_], [hw_, hh_], [-hw_, hh_]], "position": [(x0_ + x1_) / 2 / dx, (y0_ + y1_) / 2 / dx]}]
    print(f"機箱（指定）：x {x0_}～{x1_} m、y {y0_}～{y1_} m ＝ 格座標 x {x0_ / dx:.3f}～{x1_ / dx:.3f}、y {y0_ / dy_ if False else y0_ / dx:.3f}～{y1_ / dx:.3f}（寬 {2 * hw_:.2f} 格、長 {2 * hh_:.2f} 格）")
elif a.servers > 0:                                     # 沿用原 LBM 排法（1 排、x_offset 2.0 m、間距 1.0 m、上下置中）；只放得下 1 個
    w, ln = sc["server_width"], sc["server_length"]
    V = np.array([[-w / 2, -ln / 2], [w / 2, -ln / 2], [w / 2, ln / 2], [-w / 2, ln / 2]])
    solids = [{"vertices": V.tolist(), "position": [sc["x_offset"] + w / 2.0 + c * (w + sc["spacing_x"]), ny / 2.0]} for c in range(a.servers)]
_init = (0.0, a.init_uy_mps * dt / dx) if a.init_uy_mps != 0 else None      # 公尺／秒 → 格子速度
sim = LBM2D(nx, ny, F["viscosity"], bc_type=tuple(F["bc_type"]), bc_value=[tuple(v) for v in F["bc_value"]],
            boundary_segments=F["boundary_segments"], solids=solids, initial_velocity=_init)
tau = 3 * F["viscosity"] + 0.5; U_conv = dx / dt                         # 格子速度 → m/s
if a.init_from:      # 暖啟動：把另一個結果（通常是粗網格收斂的場）內插到這個網格當初始場
    from scipy.interpolate import RegularGridInterpolator
    d0 = np.load(a.init_from); X0, Z0 = d0["X"], d0["Z"]
    Xf = np.arange(nx) * dx if a.exact_coords else np.arange(nx) / (nx - 1) * W; Zf = np.arange(ny) * dx if a.exact_coords else np.arange(ny) / (ny - 1) * H
    pts = np.stack(np.meshgrid(Xf, Zf, indexing="ij"), -1).reshape(-1, 2)
    itp = lambda arr: RegularGridInterpolator((X0, Z0), arr, bounds_error=False, fill_value=None)(pts).reshape(nx, ny)
    u0 = np.stack([itp(d0["u_best"][..., 0]), itp(d0["u_best"][..., 1])], -1) / U_conv; r0 = itp(d0["rho_best"])
    sim.set_state(r0, u0); print(f"暖啟動：以 {a.init_from} 的場內插當初始場（{len(X0)}×{len(Z0)} → {nx}×{ny}；初始最大速度 {np.hypot(u0[..., 0], u0[..., 1]).max() * U_conv:.3f} m/s、密度 {r0.min():.4f}～{r0.max():.4f}）")
print(f"LBM 切面：{nx}×{ny} 節點；Δx={dx:.6f} m、Δt={dt:.4e} s；U_LBM={rep['U_lbm']:.4f}（名義 Ma {np.sqrt(3) * rep['U_lbm']:.3f}）；ν_LBM={F['viscosity']:.6f}、τ={tau:.4f}；機箱 {len(solids)} 個")
for w_ in warn:
    if a.servers == 0 and ("servers" in w_ or "機箱" in w_): continue
    print("  ⚠", w_)
max_steps = int(a.max_time_s / dt); Rhist, snaps, trace = [], [], []; best_R, best_step, best_u, best_rho = 1e30, 0, None, None
frames_speed, frame_steps = [], []
series = []
snap_steps, snap_ux, snap_uy, snap_p = [], [], [], []
if a.snap_every > 0 and (a.series_every <= 0 or a.snap_every % a.series_every): sys.exit("--snap-every 必須搭配 --series-every，且是它的倍數")
series_nodes = [(int(round(float(_p.split(",")[0]) * (nx - 1))), int(round(float(_p.split(",")[1]) * (ny - 1)))) for _p in a.series_points.split(";") if _p.strip()]
if a.series_every > 0 and a.window % a.series_every: sys.exit("--window 必須是 --series-every 的倍數")
if a.save_frames > 0: frames_speed.append(np.zeros((nx, ny), np.float32)); frame_steps.append(0)   # 第 0 張：靜止
t_wall0 = time.time(); steps = 0; converged = False
while steps < max_steps:
    if a.save_frames > 0:                        # 要存畫面時，把一個視窗切成小段，每到 save_frames 的倍數就存一張
        done = 0
        while done < a.window:
            k = min(a.save_frames - (steps + done) % a.save_frames, a.window - done)
            sim.step(k); done += k
            if (steps + done) % a.save_frames == 0:
                _g = sim.fields()["u"]; frames_speed.append((np.hypot(_g[..., 0], _g[..., 1]) * U_conv).astype(np.float32)); frame_steps.append(steps + done)
        steps += a.window
    elif a.series_every > 0:
        for _k in range(a.window // a.series_every):
            sim.step(a.series_every); steps += a.series_every
            _g = sim.fields(); _ug = _g["u"]
            if a.snap_every > 0 and steps % a.snap_every == 0:
                snap_steps.append(steps); snap_ux.append((_ug[..., 0] * U_conv).astype(np.float32)); snap_uy.append((_ug[..., 1] * U_conv).astype(np.float32)); snap_p.append(((_g["rho"] - 1.0) / 3.0 * U_conv ** 2).astype(np.float32))
            series.append([steps, steps * dt, float((_ug[0, :, 0].sum() + (-_ug[nx - 1, :, 0]).sum()) * dx * U_conv), float(_ug[:, ny - 2, 1].sum() * dx * U_conv), float(_g["rho"].mean())]
                          + [float(v) for (_i, _j) in series_nodes for v in (_ug[_i, _j, 0] * U_conv, _ug[_i, _j, 1] * U_conv, (_g["rho"][_i, _j] - 1.0) / 3.0 * U_conv ** 2)])
    else:
        sim.step(a.window); steps += a.window
    _f = sim.fields(); u = _f["u"].copy(); snaps.append(u)
    _fi = float((u[0, :, 0].sum() + (-u[nx - 1, :, 0]).sum()) * dx * U_conv); _fo = float(u[:, ny - 2, 1].sum() * dx * U_conv)   # 入流、出流（m²/s）
    trace.append((steps, steps * dt, float(np.hypot(u[:, :, 0], u[:, :, 1]).max() * U_conv), float(_f["rho"].min()), float(_f["rho"].max()), float(_f["rho"].mean()), _fi, _fo))
    if a.trace: print(f"  步 {steps:6d}（{steps * dt:6.2f} s）最大速度 {trace[-1][2]:7.3f} m/s  密度 {trace[-1][3]:.4f}～{trace[-1][4]:.4f}  平均密度 {trace[-1][5]:.5f}  入流 {_fi:7.4f} 出流 {_fo:7.4f}", flush=True)
    if len(snaps) >= 2 and steps * dt >= RAMP + 1e-9:
        R = float(np.linalg.norm(snaps[-1] - snaps[-2]) / max(np.linalg.norm(snaps[-1]), 1e-30)); Rhist.append((steps, steps * dt, R))
        if R < best_R: best_R, best_step, best_u, best_rho = R, steps, u.copy(), _f["rho"].copy()      # 收斂指標最小的那個時刻（最接近穩態）
        if R < a.tol: converged = True; break
    if len(snaps) > 2: snaps.pop(0)
wall = time.time() - t_wall0
u_avg = u.copy()
if a.avg_steps > 0:
    acc = np.zeros_like(u); cnt = 0
    for _ in range(a.avg_steps // 10):
        sim.step(10); acc += sim.fields()["u"] * U_conv; cnt += 1
    u_avg = acc / cnt
probe = None
if a.probe_steps > 0:
    pts_ = [(nx // 2, ny // 2), (nx // 2, ny - 4), (nx // 2, 3)]; rec = []
    for _ in range(a.probe_steps):
        sim.step(1); ff = sim.fields(); rec.append([ff["rho"][i, j] for i, j in pts_] + [ff["u"][i, j][1] * U_conv for i, j in pts_])
    probe = np.array(rec)
    for k, nm in enumerate(("中心", "近天花板", "近地板")):
        x = probe[:, k] - probe[:, k].mean(); sp = np.abs(np.fft.rfft(x * np.hanning(len(x)))); fr = np.fft.rfftfreq(len(x), d=1.0); sp[0] = 0
        o = np.argsort(sp)[::-1][:2]; amp = probe[:, k].max() - probe[:, k].min()
        print(f"【振盪診斷·密度·{nm}】起伏(max−min) {amp:.2e}；主頻週期 {1 / fr[o[0]]:.0f} 步（{1 / fr[o[0]] * dt:.3f} s）、次頻 {1 / fr[o[1]]:.0f} 步（{1 / fr[o[1]] * dt:.3f} s）")
    print(f"  對照：聲速 c = {U_conv / np.sqrt(3):.1f} m/s；高度方向四分之一波長模態週期 4H/c ≈ {4 * H / (U_conv / np.sqrt(3)) / dt:.0f} 步（{4 * H / (U_conv / np.sqrt(3)):.3f} s）；寬度方向兩端封閉 2W/c ≈ {2 * W / (U_conv / np.sqrt(3)) / dt:.0f} 步（{2 * W / (U_conv / np.sqrt(3)):.3f} s）")
f = sim.fields(); u = f["u"] * U_conv; rho = f["rho"]
# 通量（每公尺深度，m²/s）：入口＝左右邊界節點的法向速度總和×Δx；出口＝天花板邊界列與內側一列的 u_y 總和×Δx
infl_L = float(u[0, :, 0].sum() * dx); infl_R = float((-u[nx - 1, :, 0]).sum() * dx)
out_top_b = float(u[:, ny - 1, 1].sum() * dx); out_top_in = float(u[:, ny - 2, 1].sum() * dx)
X = np.arange(nx) / (nx - 1) * W; Z = np.arange(ny) / (ny - 1) * H            # 把節點座標對到 OpenFOAM 的幾何範圍（差 0.006%／0.056%）
if a.exact_coords: X = np.arange(nx) * dx; Z = np.arange(ny) * dx            # 把節點座標對到 OpenFOAM 的幾何範圍（差 0.006%／0.056%）
np.savez(a.out + ".npz", u=u, rho=rho, X=X, Z=Z, dx=dx, dt=dt, nx=nx, ny=ny, tau=tau, steps=steps, converged=converged, wall_s=wall,
         R_hist=np.array(Rhist) if Rhist else np.zeros((0, 3)), infl_L=infl_L, infl_R=infl_R, out_top_b=out_top_b, out_top_in=out_top_in,
         u_lbm=rep["U_lbm"], servers=len(solids), server_rect=np.array([float(v) for v in a.server_rect.split(",")]) if a.server_rect else np.zeros(0), trace=np.array(trace), frames_speed=(np.array(frames_speed, dtype=np.float32) if frames_speed else np.zeros((0, nx, ny), np.float32)), frame_steps=np.array(frame_steps, dtype=np.int64),
         u_best=(best_u * U_conv if best_u is not None else u), rho_best=(best_rho if best_rho is not None else rho), best_step=best_step, best_R=best_R, probe=(probe if probe is not None else np.zeros((0, 6))), series=(np.array(series) if series else np.zeros((0, 5))), series_pts=np.array([[_i, _j, (_i * dx if a.exact_coords else _i / (nx - 1) * W), (_j * dx if a.exact_coords else _j / (ny - 1) * H)] for _i, _j in series_nodes]), u_avg=u_avg)
print(f"\n【收斂】{'達標' if converged else '未達標（到時間上限）'}：{steps} 步（{steps * dt:.2f} s 物理時間），耗時 {wall:.1f} 秒（{wall / steps * 1000:.2f} ms／步）")
print("  收斂指標（每 %d 步）：" % a.window + "；".join(f"{int(s)} 步 {r:.2e}" for s, _, r in Rhist[:3]) + (" … " + f"最後 {Rhist[-1][2]:.2e}" if Rhist else ""))
print(f"【最大速度】{np.hypot(u[:, :, 0], u[:, :, 1]).max():.4f} m/s；密度範圍 {rho.min():.4f}～{rho.max():.4f}")
print(f"【通量 m²/s（每公尺深度）】左入口 {infl_L:+.4f}、右入口 {infl_R:+.4f}、天花板出口（邊界列）{out_top_b:+.4f}／（內側一列）{out_top_in:+.4f}；OpenFOAM 理論：5.896、5.896、11.792")
if best_u is not None: print(f"【最接近穩態的時刻】第 {best_step} 步（{best_step * dt:.2f} s），收斂指標 {best_R:.2e}（npz 裡的 u_best）")
if a.snap_every > 0:
    np.savez(a.out + "_snaps.npz", steps=np.array(snap_steps), t=np.array(snap_steps) * dt, ux=np.array(snap_ux), uy=np.array(snap_uy), p=np.array(snap_p), X=X, Z=Z, dx=dx, dt=dt)
    print(f"已存：{a.out}_snaps.npz（{len(snap_steps)} 張場，每 {a.snap_every} 步）")
print(f"已存：{a.out}.npz" + (f"（含 {len(frame_steps)} 張畫面，每 {a.save_frames} 步一張）" if a.save_frames > 0 else ""))

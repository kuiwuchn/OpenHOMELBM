"""不同 Re 的比較：固定流速、幾何、網格、入口擾動，只改黏滯係數。

用法：python tools/re_sweep.py [--re 120,400,1206,2400] [--phys 設定檔] [--warm 20000] [--sample 16000] [--quick]
  --quick：warm 10000、sample 8000（約一半時間，渦街週期的解析度較差）
做法：用你的物理設定檔（房間、機箱、Δx、Δt、入口速度、4% 擾動）；左邊整條 inlet、右邊整條固定壓力出口、上下是牆。
      每個 Re 只改 ν_phys = U·H/Re（H＝房高）；先跑 warm 步讓暫態過去，再取 sample 步（每 every 步取一次）。
輸出：表格、re_sweep_results.csv、re_sweep_vorticity.png（有 matplotlib 才畫）。
"""
import argparse, copy, csv, pathlib, sys, time
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "tools" else HERE
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import numpy as np
from envs.lbm_datacenter.sim2d import LBM2D
from physical_config import resolve, load_jsonc

ap = argparse.ArgumentParser()
ap.add_argument("--re", default="120,400,1206,2400"); ap.add_argument("--phys", default="")
ap.add_argument("--warm", type=int, default=20000); ap.add_argument("--sample", type=int, default=16000)
ap.add_argument("--every", type=int, default=5); ap.add_argument("--probes", default="60,100")
ap.add_argument("--quick", action="store_true"); ap.add_argument("--out", default="re_sweep")
args = ap.parse_args()
if args.quick: args.warm, args.sample = 10000, 8000


def find_phys():
    cands = ([pathlib.Path(args.phys)] if args.phys else []) + [HERE / "datacenter2d_phys.jsonc", ROOT / "configs" / "realtime_2d" / "datacenter2d_phys.jsonc"]
    for c in cands:
        if c.is_file(): return c
    sys.exit("找不到 datacenter2d_phys.jsonc，請用 --phys 指定")


phys = find_phys()
base = load_jsonc(str(phys)); pin = base["physical"]
pert = pin.pop("inlet_perturbation", None) or {"amplitude_rel": 0.04, "period_s": 0.672}
U_phys, H_m = pin["U_phys_mps"], pin["domain"]["height_m"]
res_list = [float(x) for x in args.re.split(",")]
probes = [int(x) for x in args.probes.split(",")]


def build(Re):
    c = copy.deepcopy(base)
    c["physical"]["nu_phys_m2ps"] = U_phys * H_m / Re
    c["physical"]["boundaries"] = {"left": [{"kind": "inlet", "perturbation": pert}], "right": [{"kind": "pressure_outlet"}]}
    return resolve(c)


def run_case(Re):
    out, rep, warn = build(Re)
    L = out["lbm"]; F = L["flow"]; nx, ny, U = L["nx"], L["ny"], rep["U_lbm"]; sc = out["env"]["server_config"]
    w, ln = sc["server_width"], sc["server_length"]
    total = sc["n_rows"] * ln + (sc["n_rows"] - 1) * sc["spacing_y"]; ystart = (ny - total) / 2.0 + ln / 2.0
    pos = [(sc["x_offset"] + w / 2.0 + c * (w + sc["spacing_x"]), ystart + r * (ln + sc["spacing_y"])) for r in range(sc["n_rows"]) for c in range(sc["n_cols"])]
    V = np.array([[-w / 2, -ln / 2], [w / 2, -ln / 2], [w / 2, ln / 2], [-w / 2, ln / 2]])
    solids = [{"vertices": V.tolist(), "position": [cx, cy]} for cx, cy in pos]
    sim = LBM2D(nx, ny, F["viscosity"], bc_type=tuple(F["bc_type"]), bc_value=[tuple(v) for v in F["bc_value"]],
                boundary_segments=F["boundary_segments"], solids=solids, initial_velocity=(U, 0.0))
    P_steps = pert["period_s"] / rep["dt_s"]
    nu = F["viscosity"]; yc = int(round(pos[0][1])); x_rear = pos[0][0] + w / 2.0
    t0 = time.time(); sim.step(args.warm)
    n_s = args.sample // args.every; ux_sum = np.zeros((nx, ny)); uy = {x: [] for x in probes}; fxs = []; umax = 0.0
    keep_at = n_s - 1 - 2000 // args.every; u_prev = None
    for k in range(n_s):
        sim.step(args.every); f = sim.fields(); u = f["u"]
        ux_sum += u[:, :, 0]
        for x in probes: uy[x].append(float(u[x, yc, 1]))
        fxs.append(sum(float(sim.solid_force(i)[0]) for i in range(len(solids)))); umax = max(umax, float(np.hypot(u[:, :, 0], u[:, :, 1]).max()))
        if k == keep_at: u_prev = u.copy()
    u_end = u
    ux_mean = ux_sum / n_s
    # 尾流：探針 u_y 的起伏與主頻率
    yp = np.array(uy[probes[0]]); yp = yp - yp.mean(); rms = float(np.sqrt((yp ** 2).mean())) / U
    q = max(len(yp) // 4, 1); grow = float(np.sqrt((yp[-q:] ** 2).mean()) / max(np.sqrt((yp[:q] ** 2).mean()), 1e-12))   # 取樣窗口末段／初段的起伏比：>1.3 表示還在增長
    spec = np.abs(np.fft.rfft(yp * np.hanning(len(yp)))); fr = np.fft.rfftfreq(len(yp), d=args.every)
    spec[0] = 0; order = np.argsort(spec)[::-1]; peaks = []
    for i in order:
        if len(peaks) == 2: break
        if fr[i] > 0 and all(abs(fr[i] - fr[j]) > 3 / (len(yp) * args.every) for j in peaks): peaks.append(i)
    per = [1.0 / fr[i] for i in peaks]; f0 = fr[peaks[0]]; D = ln
    St = f0 * D / U
    locked = abs(per[0] - P_steps) / P_steps < 0.05
    # 回流長度：機箱後方中線上，時間平均 u_x 第一次轉正的位置
    line = ux_mean[int(x_rear) + 1:, yc]; neg = np.where(line < 0)[0]
    if len(neg) == 0: Lr = 0.0
    else:
        pos_idx = np.where(line[neg[0]:] > 0)[0]; Lr = (neg[0] + pos_idx[0]) / D if len(pos_idx) else float("inf")
    umin = float(line.min()) / U
    R = float(np.linalg.norm(u_end - u_prev) / np.linalg.norm(u_end)) if u_prev is not None else float("nan")
    fx = np.array(fxs)
    om = np.gradient(u_end[:, :, 1], axis=0) - np.gradient(u_end[:, :, 0], axis=1)
    return dict(Re=Re, Re_box=Re * ln / rep["H_cells"], nu_lbm=nu, tau=3 * nu + 0.5, Ma_meas=np.sqrt(3) * umax,
                uy_rms=rms, grow=grow, period1=per[0], period2=per[1] if len(per) > 1 else float("nan"), St=St, locked=locked, Lr_D=Lr, umin_rel=umin, Fx=float(fx.mean()),
                Fx_sd=float(fx.std() / abs(fx.mean())) if fx.mean() != 0 else float("nan"), R=R, secs=time.time() - t0, vort=om, P_steps=P_steps, nx=nx, ny=ny, U=U, D=D)


rows = []
print(f"設定檔：{phys}\n固定：U_phys={U_phys} m/s、房高 {H_m} m、機箱、Δx、Δt、4% 擾動（週期 {pert['period_s']} s）；只改 ν_phys。每個 Re：warm {args.warm} 步＋取樣 {args.sample} 步（每 {args.every} 步一次）", flush=True)
for Re in res_list:
    try:
        r = run_case(Re)
    except Exception as e:                                  # 例如 τ 太接近 0.5 時不穩定
        print(f"  Re={Re:g}：失敗（{type(e).__name__}: {e}）", flush=True); continue
    rows.append(r); np.save(f"{args.out}_vort_Re{int(Re)}.npy", r["vort"])
    print(f"  Re={Re:g}：完成（{r['secs']:.0f} 秒）", flush=True)

if not rows: sys.exit("沒有任何結果")
print("\n" + "─" * 110)
hdr = f"{'Re(房高)':>9} {'Re(機箱)':>9} {'ν_LBM':>8} {'τ':>7} {'Ma實測':>7} {'u_y起伏/U':>10} {'末/初':>6} {'主週期(步)':>11} {'St':>6} {'鎖定擾動':>8} {'回流長度/D':>10} {'平均Fx':>9} {'Fx起伏':>7} {'R':>9}"
print(hdr)
for r in rows:
    lr = "—" if r["Lr_D"] == 0 else (">域" if r["Lr_D"] == float("inf") else f"{r['Lr_D']:.2f}")
    print(f"{r['Re']:9.0f} {r['Re_box']:9.0f} {r['nu_lbm']:8.5f} {r['tau']:7.4f} {r['Ma_meas']:7.3f} {r['uy_rms']:10.4f} {r['grow']:6.2f} {r['period1']:11.0f} {r['St']:6.3f} {('是' if r['locked'] else '否'):>8} {lr:>10} {r['Fx']:9.4f} {100*r['Fx_sd']:6.1f}% {r['R']:9.1e}")
print("─" * 110)
print("註：「末/初」＝取樣窗口最後四分之一與最前四分之一的 u_y 起伏比；明顯大於 1 表示流場還在發展，結果要保守解讀。")
print(f"註：擾動週期 = {rows[0]['P_steps']:.0f} 步；「鎖定擾動」＝尾流主週期和擾動週期相差 <5%（尾流只是跟著擾動振動，不是自己脫落）。St = f·D/U，D＝機箱迎風高度（{rows[0]['D']} 格）。")
with open(args.out + "_results.csv", "w", newline="", encoding="utf-8") as fh:
    keys = [k for k in rows[0] if k != "vort"]; wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader()
    for r in rows: wr.writerow({k: r[k] for k in keys})
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(rows), 1, figsize=(13, 1.9 * len(rows) + 0.4), squeeze=False)
    for ax, r in zip(axs[:, 0], rows):
        vm = float(np.percentile(np.abs(r["vort"]), 99.5)) or 1e-6
        ax.imshow(r["vort"].T, origin="lower", cmap="RdBu_r", vmin=-vm, vmax=vm, aspect="equal"); ax.set_title(f"Re={r['Re']:g} (room height)   tau={r['tau']:.4f}", fontsize=10, loc="left"); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(args.out + "_vorticity.png", dpi=110); print(f"已存：{args.out}_results.csv、{args.out}_vorticity.png")
except Exception as e:
    print(f"已存：{args.out}_results.csv（沒畫圖：{e}）")

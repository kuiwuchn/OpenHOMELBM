"""Simulation tests for boundary_segments (free-slip wall, time functions, moving wall) with sim2d.
usage: python tools/test_boundaries_sim.py [--only t1,t2,t3,t4,t5]      （需要先套用 apply_E_patches.py 與 apply_E2_patches.py）"""
import argparse, copy, math, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1] if pathlib.Path(__file__).parent.name == "tools" else pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser(); ap.add_argument("--only", default="t1,t2,t3,t4,t5"); ap.add_argument("--phys", default="", help="datacenter2d_phys.jsonc 的路徑（t5 用；不給就自己找）"); args = ap.parse_args(); run = set(args.only.split(","))
from envs.lbm_datacenter.sim2d import LBM2D
from envs.lbm_datacenter.boundary_spec import gain_at
fails = []
def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"：{msg}" if msg else ""), flush=True)
    if not ok: fails.append(name)

def channel(top_bottom_kind, nx=120, ny=40, U=0.05, nu=0.02, steps=4000):
    n = ny
    spec = {"left": [{"nodes": [0, 1], "kind": "wall"}, {"nodes": [1, n - 1], "kind": "inlet", "value": [U, 0.0]}, {"nodes": [n - 1, n], "kind": "wall"}],
            "right": [{"nodes": [0, 1], "kind": "wall"}, {"nodes": [1, n - 1], "kind": "pressure_outlet", "value": [1.0, 0.0]}, {"nodes": [n - 1, n], "kind": "wall"}]}
    for e in ("top", "bottom"):
        spec[e] = [{"nodes": [0, 1], "kind": "wall"}, {"nodes": [1, nx - 1], "kind": top_bottom_kind}, {"nodes": [nx - 1, nx], "kind": "wall"}]
    s = LBM2D(nx, ny, nu, bc_type=(0, 0, 0, 0), bc_value=[(0, 0)] * 4, boundary_segments=spec, initial_velocity=(U, 0.0))
    s.step(steps); return s.fields()

if "t1" in run:   # 自由滑移牆：均勻流不會長出邊界層；法向速度為 0
    U = 0.05; t0 = time.time()
    f_free = channel("free_slip"); f_wall = channel("wall")
    ux_f = f_free["u"][60, 2:-2, 0]; ux_w = f_wall["u"][60, 2:-2, 0]
    dev_f = np.abs(ux_f - ux_f.mean()).max() / U; edge_w = ux_w[0] / ux_w.max()
    check("t1a 自由滑移：x=60 斷面的 u_x 幾乎均勻", dev_f < 0.01, f"最大偏差 {100*dev_f:.2f}% of U（對照：no-slip 牆邊 u_x 只有中央的 {100*edge_w:.0f}%）")
    check("t1b 對照組：no-slip 牆確實長出邊界層", edge_w < 0.8, f"牆邊/中央 = {edge_w:.2f}")
    nz = max(np.abs(f_free["u"][1:-1, 0, 1]).max(), np.abs(f_free["u"][1:-1, -1, 1]).max())
    check("t1c 自由滑移牆上的法向速度 = 0", nz == 0.0, f"max|u_y| = {nz:.1e}（上下邊的邊界節點）")
    fin = float((f_free["rho"][1, 1:-1] * f_free["u"][1, 1:-1, 0]).sum()); fout = float((f_free["rho"][-2, 1:-1] * f_free["u"][-2, 1:-1, 0]).sum())
    check("t1d 自由滑移通道：質量守恆（固定壓力出口）", abs(fout - fin) / fin < 0.02 and np.isfinite(f_free["u"]).all(), f"入口 {fin:.3f}、出口 {fout:.3f}（{100*(fout-fin)/fin:+.2f}%）；{time.time()-t0:.0f}s")

if "t2" in run:   # 時間函數：寫進邊界節點的值要和公式一致
    nx, ny, U = 60, 30, 0.05
    spec = {"left": [{"nodes": [0, 1], "kind": "wall"}, {"nodes": [1, ny - 1], "kind": "inlet", "value": [U, 0.0], "gain": {"type": "ramp", "steps": 400}}, {"nodes": [ny - 1, ny], "kind": "wall"}],
            "right": [{"nodes": [0, ny], "kind": "wall"}], "top": [{"nodes": [0, nx], "kind": "wall"}], "bottom": [{"nodes": [0, nx], "kind": "wall"}]}
    s = LBM2D(nx, ny, 0.02, bc_type=(0, 0, 0, 0), bc_value=[(0, 0)] * 4, boundary_segments=spec)
    ok = True; worst = 0.0
    for stop in (1, 100, 200, 399, 400, 1000):
        s.step(stop - s.steps_done)
        v = s.flow.bc_node_value.numpy()[0, 5, 0]; expect = U * gain_at({"type": "ramp", "steps": 400}, stop - 1)   # 最後一次寫入是第 stop-1 步
        worst = max(worst, abs(v - expect)); ok &= abs(v - expect) < 1e-7
    check("t2a ramp：邊界節點的值 = U·min(1, s/400)", ok, f"最大誤差 {worst:.1e}")
    check("t2b 流場跟著入口升速（第 1000 步的入口附近 u_x ≈ U）", abs(s.fields()["u"][2, ny // 2, 0] - U) < 0.2 * U, f"u_x(x=2) = {s.fields()['u'][2, ny//2, 0]:.4f}")

if "t3" in run:   # 移動牆：用 wall + value 當蓋子，和舊的方腔流寫法位元相同
    N, U = 33, 0.1
    legacy = LBM2D(N, N, U * (N - 1) / 100, bc_type=(0, 0, 0, 0), bc_value=[(0, 0), (U, 0), (0, 0), (0, 0)]); legacy.step(2000); fl = legacy.fields()
    spec = {"left": [{"nodes": [0, N], "kind": "wall"}], "right": [{"nodes": [0, N], "kind": "wall"}], "bottom": [{"nodes": [0, N], "kind": "wall"}],
            "top": [{"nodes": [0, N], "kind": "wall", "value": [U, 0.0]}]}
    new = LBM2D(N, N, U * (N - 1) / 100, bc_type=(1, 1, 1, 1), bc_value=[(0, 0)] * 4, boundary_segments=spec); new.step(2000); fn = new.fields()
    d = max(np.abs(fl[k] - fn[k]).max() for k in ("u", "rho", "S"))
    check("t3 移動牆（wall + value）= 舊的方腔流寫法", d == 0.0, f"最大差 {d:.3e}（邊的預設故意設成開放邊界，分段把整條邊蓋掉）")
if "t4" in run:   # 七種增益都放進模擬：邊界節點的值、以及影子格上「實際的速度」，都要等於公式（補上 t2 只測 ramp 的缺口）
    nx, ny, U, j = 60, 30, 0.05, 5
    cases = {
        "constant":   None,
        "ramp":       {"type": "ramp", "steps": 400},
        "smoothstep": {"type": "smoothstep", "steps": 400},
        "sine":       {"type": "sine", "period_steps": 200, "amplitude": 0.2, "phase": 0.7},        # 相位不為 0（單元測試只測過相位 0）
        "square":     {"type": "square", "period_steps": 100, "duty": 0.25, "low": 0.1},
        "pulse":      {"type": "pulse", "start_steps": 150, "end_steps": 300, "low": 0.0},
        "table":      {"type": "table", "points": [[0, 0.0], [200, 1.0], [500, 0.4]]},
    }
    # 期望值用「獨立寫在測試裡的公式」，不呼叫 boundary_spec.gain_at：否則函數被改壞時，模擬與期望值會一起壞，測試照樣通過
    indep = {
        "constant":   lambda s: 1.0,
        "ramp":       lambda s: min(1.0, s / 400.0),
        "smoothstep": lambda s: (lambda x: x * x * (3.0 - 2.0 * x))(min(1.0, s / 400.0)),
        "sine":       lambda s: 1.0 + 0.2 * math.sin(2.0 * math.pi * s / 200.0 + 0.7),
        "square":     lambda s: 1.0 if (s % 100) < 0.25 * 100 else 0.1,
        "pulse":      lambda s: 1.0 if 150 <= s < 300 else 0.0,
        "table":      lambda s: float(np.interp(s, [0, 200, 500], [0.0, 1.0, 0.4])),
    }
    stops = (1, 2, 50, 100, 149, 150, 151, 299, 300, 301, 450, 600)      # 包含各函數的轉折點前後
    for name, g in cases.items():
        inlet = {"nodes": [1, ny - 1], "kind": "inlet", "value": [U, 0.0]}
        if g is not None:
            inlet["gain"] = g
        spec = {"left": [{"nodes": [0, 1], "kind": "wall"}, inlet, {"nodes": [ny - 1, ny], "kind": "wall"}],
                "right": [{"nodes": [0, ny], "kind": "wall"}], "top": [{"nodes": [0, nx], "kind": "wall"}], "bottom": [{"nodes": [0, nx], "kind": "wall"}]}
        s = LBM2D(nx, ny, 0.02, bc_type=(0, 0, 0, 0), bc_value=[(0, 0)] * 4, boundary_segments=spec)
        worst_node = worst_u = 0.0
        for stop in stops:
            s.step(stop - s.steps_done)
            expect = U * indep[name](stop - 1)                     # 獨立寫在這裡的公式（不呼叫 gain_at）；最後一次寫入是第 stop-1 步
            worst_node = max(worst_node, abs(float(s.flow.bc_node_value.numpy()[0, j, 0]) - expect))
            worst_u = max(worst_u, abs(float(s.fields()["u"][0, j, 0]) - expect))   # fields() 讀 GPU 端的當前場
        check(f"t4 {name}：邊界節點與影子格速度 = U·g(s)", worst_node < 1e-7 and worst_u < 1e-6,
              f"邊界節點最大誤差 {worst_node:.1e}；影子格速度最大誤差 {worst_u:.1e}")

if "t5" in run:   # 整條鏈：物理設定檔（free_slip）→ 導出 → sim2d：導出的分段真的讓上下牆變成自由滑移（需要 physical_config.py 與 datacenter2d_phys.jsonc 和本檔同資料夾）
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from physical_config import resolve, load_jsonc
    def find_phys():
        here = pathlib.Path(__file__).resolve().parent
        cands = ([pathlib.Path(args.phys)] if args.phys else []) + [here / "datacenter2d_phys.jsonc", ROOT / "configs" / "realtime_2d" / "datacenter2d_phys.jsonc", ROOT / "datacenter2d_phys.jsonc"]
        for c in cands:
            if c.is_file():
                return c
        for d in (ROOT / "configs", here):                              # 只搜 configs/ 與 tools/，避免掃整個 repo
            hits = sorted(d.rglob("datacenter2d_phys.jsonc")) if d.is_dir() else []
            if hits:
                return hits[0]
        return None
    phys = find_phys()
    if phys is None:
        print("[SKIP] t5 找不到 datacenter2d_phys.jsonc，沒有執行；請用 --phys 指定，例如 --phys configs/realtime_2d/datacenter2d_phys.jsonc")
    else:
        print(f"[INFO] t5 使用物理設定檔：{phys}")
        base = load_jsonc(str(phys))
        base["physical"].pop("inlet_perturbation", None)                 # 寫了 boundaries 就不能再寫 inlet_perturbation
        def chain(tb_kind, nu, steps):
            c = copy.deepcopy(base)
            c["physical"]["boundaries"] = {"left": [{"kind": "inlet", "speed_mps": 2.68}], "right": [{"kind": "pressure_outlet"}],
                                           "top": [{"kind": tb_kind}], "bottom": [{"kind": tb_kind}]}
            out, rep, _w = resolve(c); L = out["lbm"]; F = L["flow"]; nx, ny, U = L["nx"], L["ny"], rep["U_lbm"]
            s = LBM2D(nx, ny, nu, bc_type=tuple(F["bc_type"]), bc_value=[tuple(v) for v in F["bc_value"]],
                      boundary_segments=F["boundary_segments"], initial_velocity=(U, 0.0))
            s.step(steps); return s, F["boundary_segments"], nx, ny, U
        s, seg, nx, ny, U = chain("free_slip", 0.02, 2000)               # 黏滯係數取大一點（0.02），邊界層才會在 2000 步內長出來；這裡驗的是接線，不是導出的 ν
        want = [([0, 1], "wall"), ([1, nx - 1], "free_slip"), ([nx - 1, nx], "wall")]
        check("t5a 導出：上下邊 = 角落是牆、中間是 free_slip", all([(q["nodes"], q["kind"]) for q in seg[e]] == want for e in ("top", "bottom")))
        nt = s.flow.bc_node_type.numpy()
        okt = (bool((nt[1, 1:nx - 1] == 3).all()) and bool((nt[3, 1:nx - 1] == 3).all()) and nt[1, 0] == 0 and nt[1, nx - 1] == 0
               and nt[3, 0] == 0 and nt[3, nx - 1] == 0 and bool((nt[2, 1:ny - 1] == 2).all()) and bool((nt[0, 1:ny - 1] == 0).all()))
        check("t5b 寫進求解器的節點型別：上下 3（自由滑移）、角落 0（牆）、右邊 2（固定壓力）、左邊 0（inlet）", okt)
        f = s.fields(); xm = nx // 2
        nz = max(float(np.abs(f["u"][1:-1, 0, 1]).max()), float(np.abs(f["u"][1:-1, -1, 1]).max()))
        check("t5c 上下影子格的法向速度 = 0（整條鏈走完）", nz == 0.0 and bool(np.isfinite(f["u"]).all()), f"max|u_y| = {nz:.1e}")
        ux_f = f["u"][xm, 2:-2, 0]; dev = float(np.abs(ux_f - ux_f.mean()).max()) / U
        sw, _, _, _, _ = chain("wall", 0.02, 2000); ux_w = sw.fields()["u"][xm, 2:-2, 0]; edge_w = float(ux_w[0] / ux_w.max())
        check("t5d 自由滑移：斷面仍然均勻；對照組（同一條鏈，上下改成牆）牆邊明顯變慢",
              dev < 0.02 and edge_w < 0.8, f"自由滑移最大偏差 {100 * dev:.2f}% of U；對照組牆邊/中央 = {edge_w:.2f}")

print(f"\n{'全部通過' if not fails else '失敗：' + ', '.join(fails)}")
sys.exit(1 if fails else 0)

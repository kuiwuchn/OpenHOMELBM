"""Integration test: boundary segments + time functions through the REAL DataCenter2DEnv.
usage: python tools/test_env_boundaries.py [--cfg-dir configs/realtime_2d] [--frames 600]
需要：apply_D/E/E2 與 apply_boundary_env_patch.py 已套用，boundary_spec.py 已放進 envs/lbm_datacenter/；
      cfg-dir 裡要有 datacenter2d_phys.jsonc 與 datacenter2d_phys_boundaries_example.jsonc。放在 tools/（靠資料夾名稱找 repo 根目錄）。"""
import argparse, copy, math, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1] if pathlib.Path(__file__).parent.name == "tools" else pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
ap = argparse.ArgumentParser(); ap.add_argument("--cfg-dir", default=str(ROOT / "configs" / "realtime_2d")); ap.add_argument("--frames", type=int, default=600)
args = ap.parse_args()
from physical_config import resolve, load_jsonc
import warp as wp
from envs.lbm_datacenter.datacenter.datacenter_lbm_env import DataCenter2DEnv
from envs.lbm_datacenter.boundary_spec import BoundaryTimeline, BoundarySpecError, KIND_CODE
fails = []
def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"：{msg}" if msg else ""), flush=True)
    if not ok: fails.append(name)
cfgdir = pathlib.Path(args.cfg_dir)
def make_env(lattice, flow_override=None):
    lbm = lattice["lbm"]; flow = copy.deepcopy(lbm["flow"]); flow.update(flow_override or {})
    xml = ROOT / lattice["env"].get("xml_path", "envs/lbm_datacenter/datacenter/datacenter_2d.xml")
    env = DataCenter2DEnv(xml_path=str(xml), nx=int(lbm["nx"]), ny=int(lbm["ny"]), lbm_scale=float(lbm.get("lbm_scale", 0.1)), flow_config=flow,
                          server_config=lattice["env"]["server_config"], nworld=1, per_frame_steps=int(lbm.get("per_frame_steps", 5)))
    env.reset(); return env
EDGE_IDX = {"left": 0, "top": 1, "right": 2, "bottom": 3}
def expected_types(spec, nx, ny):
    out = {}
    for e, segs in spec.items():
        n = ny if e in ("left", "right") else nx; arr = np.full(n, -1, dtype=np.int32)
        for s in segs: arr[s["nodes"][0]:s["nodes"][1]] = KIND_CODE[s["kind"]]
        out[e] = arr
    return out
def last_step(env): return (int(env.current_steps[0]) - 1) * env.per_frame_steps + env.per_frame_steps - 1   # 最後一個子步的編號

legacy, _, _ = resolve(load_jsonc(str(cfgdir / "datacenter2d_phys.jsonc")))
bnd, _, _ = resolve(load_jsonc(str(cfgdir / "datacenter2d_phys_boundaries_example.jsonc")))
spec = bnd["lbm"]["flow"]["boundary_segments"]; NX, NY = bnd["lbm"]["nx"], bnd["lbm"]["ny"]; PF = bnd["lbm"]["per_frame_steps"]

# e1 舊設定不受影響
env = make_env(legacy)
fl = env.solver.flows[0]
for _ in range(10): env.step(action=None)
check("e1 舊設定（沒有 boundary_segments）：不建立 timeline、bc_node_type 全是 -1", env._boundary_timeline is None and bool((fl.bc_node_type.numpy() == -1).all()))

# e2 reset 後分段已寫入
env = make_env(bnd); fl = env.solver.flows[0]
tn = fl.bc_node_type.numpy(); exp = expected_types(spec, NX, NY)
ok = all(np.array_equal(tn[EDGE_IDX[e], :len(a)], a) for e, a in exp.items())
check("e2 reset 後：四條邊每個節點的型別 = 解析器輸出", ok and env._boundary_timeline is not None)
nv = fl.bc_node_value.numpy()
check("e2b 第 0 步：inlet 速度 = 0（ramp 從 0 開始）、壓力出口 ρ = 1", abs(nv[0, 30, 0]) < 1e-9 and abs(nv[2, 10, 0] - 1.0) < 1e-9)

# e3 每個子步更新時間函數
for _ in range(10): env.step(action=None)
tl = env._boundary_timeline; ls = last_step(env); expv = tl.values_at("left", ls)[1][3]
nv = fl.bc_node_value.numpy()[0, 30]
check("e3 10 幀後：inlet 的 bc_node_value = 時間函數在最後一個子步的值", abs(nv[0] - expv[0]) < 1e-7 and abs(nv[1] - expv[1]) < 1e-7 and expv[0] > 0, f"step {ls}：u_x={nv[0]:.6f}（預期 {expv[0]:.6f}）、u_y={nv[1]:.6f}（預期 {expv[1]:.6f}）")
check("e3b 擾動已經在運作（u_y 不為 0）", abs(nv[1]) > 1e-6)

# e4 reset 重新套用並從第 0 步開始
env.reset(); fl = env.solver.flows[0]
check("e4 env.reset() 之後：邊界重新套用、時間重新從 0 開始", np.array_equal(fl.bc_node_type.numpy()[0, :NY], expected_types(spec, NX, NY)["left"]) and abs(fl.bc_node_value.numpy()[0, 30, 0]) < 1e-9 and env._boundary_timeline is not None)

# e5 暫停選單改機箱參數（reconfigure_servers）
env.reconfigure_servers(n_cols=2)
fl = env.solver.flows[0]
for _ in range(5): env.step(action=None)
u = fl.u.numpy()
check("e5 reconfigure_servers(n_cols=2) 之後：邊界仍然套用、模擬正常", env.n_servers == 2 and np.array_equal(fl.bc_node_type.numpy()[2, :NY], expected_types(spec, NX, NY)["right"]) and np.isfinite(u).all())

# e6 錯誤要大聲報出來
bad = copy.deepcopy(spec); bad["left"].append({"nodes": [30, 40], "kind": "wall"})            # 與 inlet 重疊
try: make_env(bnd, {"boundary_segments": bad}); loud = False
except BoundarySpecError: loud = True
check("e6 不合法的 boundary_segments（分段重疊）→ reset 時直接報錯，不會悄悄忽略", loud)

# e7 物理檢查：局部 inlet / 固定壓力出口，質量守恆、密度不漂移
env = make_env(bnd); fl = env.solver.flows[0]; t0 = time.time()
for _ in range(args.frames): env.step(action=None)
u, rho = fl.u.numpy(), fl.rho.numpy(); steps = args.frames * PF
fin = float((rho[1, 23:45] * u[1, 23:45, 0]).sum()); fout = float((rho[NX - 2, 1:23] * u[NX - 2, 1:23, 0]).sum())
check(f"e7 {steps} 步後：有限、質量守恆（入口 vs 出口）、ρ 不漂移", np.isfinite(u).all() and abs(fout - fin) / max(fin, 1e-9) < 0.10 and 0.9 < rho[1:-1, 1:-1].min() and rho[1:-1, 1:-1].max() < 1.1,
      f"入口通量 {fin:.3f}、出口通量 {fout:.3f}（{100*(fout-fin)/max(fin,1e-9):+.1f}%）；ρ∈[{rho[1:-1,1:-1].min():.3f},{rho[1:-1,1:-1].max():.3f}]；max|u|={np.abs(u).max():.3f}；{(time.time()-t0)/args.frames*1e3:.0f} ms/幀")
print(f"\n{'全部通過' if not fails else '失敗：' + ', '.join(fails)}")
sys.exit(1 if fails else 0)

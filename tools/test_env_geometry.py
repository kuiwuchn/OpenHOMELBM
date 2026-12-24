"""Integration test: custom geometry (physical.geometry) through the REAL DataCenter2DEnv.
usage: python tools/test_env_geometry.py [--cfg-dir configs/realtime_2d] [--frames 1200]
需要：apply_D/E/E2、apply_boundary_env_patch、apply_geometry_env_patch 已套用；boundary_spec.py 已放進 envs/lbm_datacenter/；
      tools/ 裡有 physical_config.py 與 geometry_tools.py；cfg-dir 裡有 datacenter2d_phys_geometry_example.jsonc。放在 tools/。"""
import argparse, copy, math, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1] if pathlib.Path(__file__).parent.name == "tools" else pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
ap = argparse.ArgumentParser(); ap.add_argument("--cfg-dir", default=str(ROOT / "configs" / "realtime_2d")); ap.add_argument("--frames", type=int, default=1200)
args = ap.parse_args()
from physical_config import resolve, load_jsonc
from envs.lbm_datacenter.datacenter.datacenter_lbm_env import DataCenter2DEnv, _compute_server_positions
fails = []
def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"：{msg}" if msg else ""), flush=True)
    if not ok: fails.append(name)
cfgdir = pathlib.Path(args.cfg_dir)
def make_env(lattice, server_override=None):
    lbm = lattice["lbm"]; sc = copy.deepcopy(lattice["env"]["server_config"]); sc.update(server_override or {})
    xml = ROOT / lattice["env"].get("xml_path", "envs/lbm_datacenter/datacenter/datacenter_2d.xml")
    env = DataCenter2DEnv(xml_path=str(xml), nx=int(lbm["nx"]), ny=int(lbm["ny"]), lbm_scale=float(lbm.get("lbm_scale", 0.1)), flow_config=copy.deepcopy(lbm["flow"]),
                          server_config=sc, nworld=1, per_frame_steps=int(lbm.get("per_frame_steps", 5)))
    env.reset(); return env
def lines_of(env, sid):
    fl = env.solver.flows[0]; n = int(fl.solid_line_num.numpy()[sid]); return fl.solid_line_transformed.numpy()[sid, :n].astype(float)
def area(P): x, y = P[:, 0], P[:, 1]; return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))

geo_cfg = load_jsonc(str(cfgdir / "datacenter2d_phys_geometry_example.jsonc"))
lat, _, _ = resolve(geo_cfg, base_dir=str(cfgdir)); sc = lat["env"]["server_config"]; cs = sc["custom_solids"]; LB = lat["lbm"]; DX = geo_cfg["numerics"]["dx_m"]

# g1 舊設定不受影響
legacy, _, _ = resolve(load_jsonc(str(cfgdir / "datacenter2d_phys.jsonc")))
env = make_env(legacy)
check("g1 舊設定（沒有 custom_solids）：固體總數 = 機箱數", env.n_solids == env.n_servers == 1 and env.custom_solids == [])

# g2 範例：沒有機箱、4 個自訂固體
env = make_env(lat); fl = env.solver.flows[0]
for _ in range(10): env.step(action=None)
nl = fl.solid_line_num.numpy().tolist()
check("g2 範例（沒有機箱）：固體總數 = 4；每個固體的頂點數 = 解析器輸出；模擬正常", env.n_solids == 4 and env.n_servers == 0 and nl[:4] == [len(c["vertices"]) for c in cs] and bool(np.isfinite(fl.u.numpy()).all()), f"線段數 {nl[:4]}")

# g3 端到端：物理 json 的公尺 → 求解器內部的格子座標
names = {c["name"]: i for i, c in enumerate(cs)}
Lc = lines_of(env, names["L_corner"]); exp = np.array([[10.0, 5.0], [21.0, 5.0], [21.0, 11.0], [10.0, 11.0]]) / DX
ok_L = all(np.min(np.hypot(*(Lc - p).T)) < 1e-3 for p in exp) and len(Lc) == 4
check("g3a L 形填充區：四個頂點正好在 (10,5)、(21,5)、(21,11)、(10,11) m → 格子 (100,50)…", ok_L, str(np.round(Lc, 3).tolist()))
Pc = lines_of(env, names["pillar"]); d = np.hypot(Pc[:, 0] - 140.0, Pc[:, 1] - 25.0)
check("g3b 圓柱：中心 (14, 2.5) m = (140, 25) 格、半徑 0.8 m = 8 格；面積 = π·8²", abs(Pc.mean(0)[0] - 140) < 0.1 and abs(Pc.mean(0)[1] - 25) < 0.1 and abs(d.mean() - 8) < 0.1 and abs(area(Pc) / (math.pi * 64) - 1) < 1e-4, f"平均半徑 {d.mean():.3f}、面積比 {area(Pc)/(math.pi*64):.5f}")
Cr = lines_of(env, names["crate"])
check("g3c 旋轉的方塊：面積 = 6×20 = 120 格²；質心 (180, 22) 格；旋轉 30° 後 y 方向範圍 = 20cos30°+6sin30° = 20.32", abs(area(Cr) - 120) < 1e-2 and abs(Cr.mean(0)[0] - 180) < 1e-2 and abs(Cr.mean(0)[1] - 22) < 1e-2 and abs(np.ptp(Cr[:, 1]) - (20 * math.cos(math.radians(30)) + 6 * math.sin(math.radians(30)))) < 1e-2, f"面積 {area(Cr):.3f}、y 範圍 {np.ptp(Cr[:,1]):.3f}")
Bf = lines_of(env, names["baffle"])
check("g3d 傾斜的橢圓：面積 = π·12·5 = 188.5 格²；質心 (40, 75) 格", abs(area(Bf) / (math.pi * 60) - 1) < 1e-3 and abs(Bf.mean(0)[0] - 40) < 0.3 and abs(Bf.mean(0)[1] - 75) < 0.3, f"面積比 {area(Bf)/(math.pi*60):.5f}")

# g4 機箱陣列 + 自訂形狀同時存在：機箱編號在前
mix = copy.deepcopy(geo_cfg); mix["physical"]["servers"] = {"n_rows": 1, "n_cols": 1, "width_m": 0.6, "length_m": 2.0, "spacing_x_m": 1.0, "spacing_y_m": 0.5, "x_offset_m": 1.0}
latm, _, _ = resolve(mix, base_dir=str(cfgdir)); envm = make_env(latm); envm.step(action=None)      # 「轉換後的線段」要在第一個 step 之後才有值
srv = lines_of(envm, 0); pos = _compute_server_positions(LB["nx"], LB["ny"], 1, 1, 6, 20, 10, 5, 10)
check("g4 機箱 + 自訂形狀：固體總數 = 1 + 4；固體 0 是機箱（6×20 格）、自訂形狀接在後面", envm.n_solids == 5 and envm.n_servers == 1 and abs(area(srv) - 120) < 1e-2 and np.allclose(srv.mean(0), pos[0], atol=1e-2) and len(lines_of(envm, 1)) == len(cs[0]["vertices"]), f"機箱質心 {np.round(srv.mean(0),2).tolist()}（預期 {pos[0]}）")
envm.reconfigure_servers(n_cols=2)
for _ in range(5): envm.step(action=None)
exp_first = np.array(cs[0]["vertices"], float) + np.array(cs[0]["position"], float)       # 第一個自訂形狀（pillar）應該接在 2 個機箱之後，編號 2
check("g5 reconfigure_servers(n_cols=2)：固體總數 = 2 + 4；編號 2 的固體仍是第一個自訂形狀（座標 = 頂點 + 位置）；模擬正常",
      envm.n_solids == 6 and bool(np.isfinite(envm.solver.flows[0].u.numpy()).all()) and np.allclose(lines_of(envm, 2), exp_first, atol=1e-3))
nl1 = lines_of(env, names["pillar"]).copy(); env.reset(); env.step(action=None); nl2 = lines_of(env, names["pillar"])
check("g6 env.reset() 之後：自訂固體重新建立，座標不變", np.allclose(nl1, nl2, atol=1e-4) and env.n_solids == 4)

# g7 物理：L 形房間的質量守恆
env = make_env(lat); fl = env.solver.flows[0]; NX = LB["nx"]; t0 = time.time()
segs = LB["flow"]["boundary_segments"]; i0, i1 = [s["nodes"] for s in segs["left"] if s["kind"] == "inlet"][0]; o0, o1 = [s["nodes"] for s in segs["right"] if s["kind"] == "pressure_outlet"][0]
for _ in range(args.frames): env.step(action=None)
u, rho = fl.u.numpy(), fl.rho.numpy(); fin = float((rho[1, i0:i1] * u[1, i0:i1, 0]).sum()); fout = float((rho[NX - 2, o0:o1] * u[NX - 2, o0:o1, 0]).sum())
check(f"g7 L 形房間 {args.frames * LB['per_frame_steps']} 步後：有限、質量守恆（入口 vs 出口）、ρ 不漂移",
      np.isfinite(u).all() and abs(fout - fin) / max(fin, 1e-9) < 0.08 and 0.95 < rho[1:-1, 1:-1].min() and rho[1:-1, 1:-1].max() < 1.05,
      f"入口 {fin:.3f}、出口 {fout:.3f}（{100*(fout-fin)/max(fin,1e-9):+.1f}%）；ρ∈[{rho[1:-1,1:-1].min():.3f},{rho[1:-1,1:-1].max():.3f}]；{(time.time()-t0)/args.frames*1e3:.0f} ms/幀")

# g8 沒有任何固體要報錯（不能悄悄跑一個空的場）
try:
    make_env(lat, {"n_rows": 0, "n_cols": 0, "custom_solids": []}); loud = False
except ValueError:
    loud = True
check("g8 n_rows × n_cols = 0 而且沒有 custom_solids → 直接報錯", loud)
print(f"\n{'全部通過' if not fails else '失敗：' + ', '.join(fails)}")
sys.exit(1 if fails else 0)

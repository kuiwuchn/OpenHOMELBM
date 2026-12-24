"""機箱剛好對齊晶格 vs 稍微偏一點：時間平均受力差多少？

用法：python tools/check_server_alignment.py [--phys 設定檔路徑] [--shifts 0,0.001,0.3] [--warm 6000] [--avg 3000]
做法：用你的物理設定檔（機箱大小、位置、Δx、Δt），左邊整條 inlet、右邊整條固定壓力出口、上下是牆；
      把機箱整個沿 x、y 各移動 δ 格（物理上可忽略），先跑 warm 步，再取後 avg 步的總 Fx 平均。
"""
import argparse, copy, pathlib, sys, time
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "tools" else HERE
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import numpy as np
from envs.lbm_datacenter.sim2d import LBM2D
from physical_config import resolve, load_jsonc

ap = argparse.ArgumentParser()
ap.add_argument("--phys", default=""); ap.add_argument("--shifts", default="0,0.001,0.3")
ap.add_argument("--warm", type=int, default=6000); ap.add_argument("--avg", type=int, default=3000)
args = ap.parse_args()


def find_phys():
    cands = ([pathlib.Path(args.phys)] if args.phys else []) + [HERE / "datacenter2d_phys.jsonc", ROOT / "configs" / "realtime_2d" / "datacenter2d_phys.jsonc"]
    for c in cands:
        if c.is_file():
            return c
    sys.exit("找不到 datacenter2d_phys.jsonc，請用 --phys 指定")


phys = find_phys()
cfg = load_jsonc(str(phys)); cfg["physical"].pop("inlet_perturbation", None)
cfg["physical"]["boundaries"] = {"left": [{"kind": "inlet"}], "right": [{"kind": "pressure_outlet"}]}      # 沒寫的邊（上、下）= 無滑移牆
out, rep, _w = resolve(cfg)
L = out["lbm"]; F = L["flow"]; nx, ny = L["nx"], L["ny"]; U = rep["U_lbm"]; sc = out["env"]["server_config"]
w, ln = sc["server_width"], sc["server_length"]
total = sc["n_rows"] * ln + (sc["n_rows"] - 1) * sc["spacing_y"]
ystart = (ny - total) / 2.0 + ln / 2.0
pos = [(sc["x_offset"] + w / 2.0 + c * (w + sc["spacing_x"]), ystart + r * (ln + sc["spacing_y"])) for r in range(sc["n_rows"]) for c in range(sc["n_cols"])]
V = np.array([[-w / 2, -ln / 2], [w / 2, -ln / 2], [w / 2, ln / 2], [-w / 2, ln / 2]])
print(f"設定檔：{phys}\n{nx}×{ny} 節點，U_LBM={U:.4f}，ν_LBM={F['viscosity']}；機箱 {sc['n_rows']}×{sc['n_cols']}，{w}×{ln} 格，中心 {pos}")
walls = sorted({round(p[0] - w / 2, 3) for p in pos} | {round(p[0] + w / 2, 3) for p in pos}), sorted({round(p[1] - ln / 2, 3) for p in pos} | {round(p[1] + ln / 2, 3) for p in pos})
print(f"機箱牆的位置：x = {walls[0]}，y = {walls[1]}（整數 = 剛好壓在晶格節點上）")


def run(d):
    solids = [{"vertices": V.tolist(), "position": [cx + d, cy + d]} for cx, cy in pos]
    s = LBM2D(nx, ny, F["viscosity"], bc_type=tuple(F["bc_type"]), bc_value=[tuple(v) for v in F["bc_value"]],
              boundary_segments=F["boundary_segments"], solids=solids, initial_velocity=(U, 0.0))
    s.step(args.warm); fx = []
    for _ in range(args.avg):
        s.step(1); fx.append(sum(float(s.solid_force(i)[0]) for i in range(len(solids))))
    return float(np.mean(fx)), float(np.std(fx))


res = {}
for d in [float(x) for x in args.shifts.split(",")]:
    t0 = time.time(); res[d] = run(d); print(f"  δ = {d:<6g}: 平均 Fx = {res[d][0]:.5f}（起伏 ±{100 * res[d][1] / res[d][0]:.1f}%）  [{time.time() - t0:.0f} 秒]", flush=True)
b = res[min(res)][0]
print("\n相對 δ 最小那一個（通常是 0 = 對齊）的差：")
for d, (m, sd) in res.items():
    print(f"  δ = {d:<6g}: {100 * (m - b) / b:+.2f}%")

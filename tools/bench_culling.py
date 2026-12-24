"""A/B：narrow-band 剔除的 margin（修補 D）在這台機器上有沒有加速？  不需要改任何檔案。
同一個程式裡建兩個一模一樣的模擬（10 個機箱）：A 用修補後的 margin；B 把 solid_max_radius 換回舊公式的值。
usage: python bench_culling.py [--steps N]      （放在 repo 根目錄或 tools/，需先套用修補 D）"""
import argparse, math, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1] if pathlib.Path(__file__).parent.name == "tools" else pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=300); args = ap.parse_args()
from envs.lbm_datacenter.sim2d import LBM2D, box
import warp as wp
NX, NY = 256, 64
def make(nbox):
    sol = [{"vertices": box(6, 20), "position": (60 + (k % 5) * 30, 20 + (k // 5) * 25)} for k in range(nbox)]
    return LBM2D(NX, NY, 0.01, bc_type=(0, 0, 1, 0), bc_value=[(0.05, 0)] + [(0, 0)] * 3, solids=sol, initial_velocity=(0.05, 0.0))
def to_old_margin(sim):
    r = sim.flow.solid_max_radius.numpy().astype(np.float64)          # 目前（修補後）：(max_dist + sqrt2/kappa)^2，kappa = scale*nx = NX
    max_dist = np.sqrt(r) - math.sqrt(2.0) / NX
    old = (max_dist + math.sqrt(2.0)) ** 2                              # 修補前：(max_dist + sqrt2)^2
    sim.flow.solid_max_radius.assign(old.astype(np.float32))
    return float(r[0]), float(old[0])
def timed(sim, n):
    sim.step(20)                                                         # 暖機（含 kernel 編譯）
    wp.synchronize(); t0 = time.perf_counter(); sim.step(n); wp.synchronize(); return (time.perf_counter() - t0) / n * 1e3
A, B = make(10), make(10); rn, ro = to_old_margin(B)
print(f"固體 0 的 solid_max_radius：修補後 {rn:.6g}，舊公式 {ro:.6g}（單位：XML 長度²，以 scale·nx 換成格數）")
res = {"A(修補後)": [], "B(舊margin)": []}
for rep in range(2):                                                    # 交替量測，減少機器負載漂移的影響
    res["A(修補後)"].append(timed(A, args.steps)); res["B(舊margin)"].append(timed(B, args.steps))
for k, v in res.items(): print(f"  {k:11s} ms/步：" + "、".join(f"{x:.1f}" for x in v) + f"（取較小者 {min(v):.1f}）")
ratio = min(res["B(舊margin)"]) / min(res["A(修補後)"])
fa, fb = A.fields(), B.fields()
same = all(np.array_equal(fa[k], fb[k]) for k in ("u", "rho", "S"))
one = make(1); t1 = timed(one, args.steps)
print(f"  對照：只有 1 個機箱（修補後）{t1:.1f} ms/步")
print(f"\n舊 margin / 修補後 = {ratio:.2f} 倍；A、B 的 u、ρ、S 逐位元相同：{same}")

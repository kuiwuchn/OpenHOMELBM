"""牆的位置敏感度：同一個長方形沿 x 位移 δ（格），看受力怎麼變。

用法：python tools/check_wall_position.py        （單一長方形 6x20 格、Re≈10、穩態；約 30 秒）
想知道什麼：形狀只移動 0.001 格（物理上可忽略），受力會不會變？牆剛好落在晶格節點上和不在節點上，有沒有差別？
"""
import pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "tools" else HERE
sys.path.insert(0, str(ROOT))
import numpy as np
from envs.lbm_datacenter.sim2d import LBM2D

nx, ny, U, nu, W, Ln, STEPS = 100, 50, 0.05, 0.1, 6, 20, 5000


def spec():
    wall = lambda a, b: {"nodes": [a, b], "kind": "wall"}
    return {"left": [wall(0, 1), {"nodes": [1, ny - 1], "kind": "inlet", "value": [U, 0.0]}, wall(ny - 1, ny)],
            "right": [wall(0, 1), {"nodes": [1, ny - 1], "kind": "pressure_outlet", "value": [1.0, 0.0]}, wall(ny - 1, ny)],
            "top": [wall(0, nx)], "bottom": [wall(0, nx)]}


def fx(cx, cy=25.0):
    V = np.array([[-W / 2, -Ln / 2], [W / 2, -Ln / 2], [W / 2, Ln / 2], [-W / 2, Ln / 2]])
    s = LBM2D(nx, ny, nu, bc_type=(0, 0, 0, 0), bc_value=[(0, 0)] * 4, boundary_segments=spec(),
              solids=[{"vertices": V.tolist(), "position": [cx, cy]}], initial_velocity=(U, 0.0))
    s.step(STEPS)
    return float(s.solid_force(0)[0])


shifts = (0.0, 0.001, 0.1, 0.25, 0.5, 0.75, 0.999, 1.0, 1.001)
vals = {d: fx(40.0 + d) for d in shifts}
base = vals[0.0]
print(f"長方形 {W}x{Ln} 格，中心從 x=40、y=25 開始，沿 x 位移 δ；Re≈U·{Ln}/ν = {U * Ln / nu:.0f}；{STEPS} 步")
print(f"{'δ（格）':>8} | {'Fx':>9} | {'相對 δ=0 的差':>12}")
for d in shifts:
    print(f"{d:8.3f} | {vals[d]:9.5f} | {100 * (vals[d] - base) / base:+11.2f}%")
mid = [vals[d] for d in (0.001, 0.1, 0.25, 0.5, 0.75, 0.999)]
print(f"\nδ 在 0.001～0.999 之間，受力是否完全相同？ {'是' if len(set(mid)) == 1 else '否（最大差 %.2e）' % (max(mid) - min(mid))}")
print(f"牆剛好在節點上（δ=0 或整數）與其他位置的差：{100 * (mid[0] - base) / base:+.2f}%")

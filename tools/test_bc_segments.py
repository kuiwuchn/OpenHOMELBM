"""Tests for partial boundary conditions (per-node boundary types).
usage: python test_bc_segments.py [--only t1,t2,t3,t4] [--steps N]      （需先套用 apply_E_patches.py；放在 repo 根目錄或 tools/）"""
import argparse, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1] if pathlib.Path(__file__).parent.name == "tools" else pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser(); ap.add_argument("--only", default="t1,t2,t3,t4"); ap.add_argument("--steps", type=int, default=10000)
args = ap.parse_args(); run = set(args.only.split(","))
from envs.lbm_datacenter.sim2d import LBM2D, box
fails = []
def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"：{msg}" if msg else ""), flush=True)
    if not ok: fails.append(name)

if "t1" in run:   # 整條邊用分段寫法（預設故意設成別的型別）= 舊的整條邊寫法，位元相同
    nx, ny, U = 120, 48, 0.05
    sol = [{"vertices": box(6, 16), "position": (40 + 30 * k, 24)} for k in range(3)]
    a = LBM2D(nx, ny, 0.01, bc_type=(0, 0, 1, 0), bc_value=[(U, 0), (0, 0), (0, 0), (0, 0)], solids=sol, initial_velocity=(U, 0)); a.step(1500); fa = a.fields()
    segs = {"left": [{"kind": "inlet", "nodes": (0, ny), "value": (U, 0)}], "right": [{"kind": "outlet", "nodes": (0, ny)}],
            "top": [{"kind": "wall", "nodes": (0, nx)}], "bottom": [{"kind": "wall", "nodes": (0, nx)}]}
    b = LBM2D(nx, ny, 0.01, bc_type=(1, 1, 1, 1), bc_value=[(0, 0)] * 4, solids=sol, initial_velocity=(U, 0), bc_segments=segs); b.step(1500); fb = b.fields()
    d = max(np.abs(fa[k] - fb[k]).max() for k in ("u", "rho", "S"))
    check("t1 整條邊的分段寫法 = 舊寫法", d == 0.0, f"最大差 {d:.3e}")

def partial(nx, ny, side_in, span_in, vec_in, side_out, span_out, kind_out, steps, nu=0.012):
    segs = {side_in: [{"kind": "inlet", "span": span_in, "value": vec_in}],
            side_out: [{"kind": kind_out, "span": span_out, **({"value": 1.0} if kind_out == "pressure_outlet" else {})}]}
    s = LBM2D(nx, ny, nu, bc_type=(0, 0, 0, 0), bc_value=[(0, 0)] * 4, bc_segments=segs, initial_velocity=(0.0, 0.0)); s.step(steps); return s.fields()

if "t2" in run:   # 旋轉 90°：左上 inlet／右下 outlet  ↔  上邊 inlet／下邊 outlet（驗證上下邊的節點索引）
    U = 0.05; st = 3000
    f1 = partial(100, 50, "left", (0.5, 1.0), (U, 0.0), "right", (0.0, 0.5), "pressure_outlet", st)
    # 旋轉：x' = y，y' = nx-1-x；速度 (u_x', u_y') = (u_y, -u_x)；左邊(x=0)→上邊，右邊→下邊；y 高→x' 高
    f2 = partial(50, 100, "top", (0.5, 1.0), (0.0, -U), "bottom", (0.0, 0.5), "pressure_outlet", st)
    u1 = f1["u"]; u2 = f2["u"]                       # u1: (100,50,2)；u2: (50,100,2)
    u1r = np.zeros_like(u2)
    for xp in range(50):
        for yp in range(100):
            x, y = 99 - yp, xp                       # 反推：y' = nx-1-x → x = nx-1-y'；x' = y → y = x'
            u1r[xp, yp, 0] = u1[x, y, 1]; u1r[xp, yp, 1] = -u1[x, y, 0]
    d = np.abs(u1r - u2).max(); sc = np.abs(u2).max()
    # 不能要求位元相同：原有 apply_bc 先寫左右邊、再寫上下邊，四個角落由「後寫的那條邊」決定，旋轉後由不同的邊決定，
    # 所以角落附近本來就有約 0.5% 的差（把角落跳過的對照實驗，差會降到 3e-7）。索引寫錯的話差會是 O(1)，所以用 1% 當門檻。
    check("t2 旋轉 90° 後近似一致（驗證上下邊的節點索引）", d / sc < 1e-2, f"最大差 {d:.2e}（|u|max={sc:.4f}，相對 {d/sc:.1e}；差來自角落寫入順序）")

def fluxes(f, nx, ny):
    u, rho = f["u"], f["rho"]
    fin = float((rho[0, 25:49] * u[0, 25:49, 0]).sum()); fout = float((rho[nx - 2, 1:ny - 1] * u[nx - 2, 1:ny - 1, 0]).sum())
    return fin, fout, float(rho.min()), float(rho.max())

if "t3" in run:   # 左邊上半 inlet、右邊下半「固定壓力」outlet：質量守恆、密度不漂移
    t0 = time.time(); f = partial(100, 50, "left", (0.5, 1.0), (0.05, 0.0), "right", (0.0, 0.5), "pressure_outlet", args.steps)
    fin, fout, r0, r1 = fluxes(f, 100, 50); err = 100 * (fout - fin) / fin
    check("t3 固定壓力出口：質量守恆", np.isfinite(f["u"]).all() and abs(err) < 3.0 and 0.98 < r0 and r1 < 1.05,
          f"inlet 通量 {fin:.4f}、outlet 通量 {fout:.4f}（{err:+.2f}%）；ρ∈[{r0:.4f},{r1:.4f}]；{time.time()-t0:.0f}s")
if "t4" in run:   # 對照：同一情境用「零梯度」出口，質量不守恆、密度一路漲（沒有壓力基準）
    t0 = time.time(); f = partial(100, 50, "left", (0.5, 1.0), (0.05, 0.0), "right", (0.0, 0.5), "outlet", args.steps)
    fin, fout, r0, r1 = fluxes(f, 100, 50); err = 100 * (fout - fin) / fin
    check("t4 零梯度出口：質量不守恆（預期的行為，說明為何局部出口要用固定壓力）", err < -20.0 and r1 > 2.0,
          f"inlet 通量 {fin:.3f}、outlet 通量 {fout:.3f}（{err:+.1f}%）；ρ∈[{r0:.2f},{r1:.2f}]；{time.time()-t0:.0f}s")
print(f"\n{'全部通過' if not fails else '失敗：' + ', '.join(fails)}")
sys.exit(1 if fails else 0)

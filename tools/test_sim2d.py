"""Tests for envs/lbm_datacenter/sim2d.py.   usage: python test_sim2d.py [--only t1,t2,t3,t4,t5] [--ref-u CSV]"""
import argparse, sys, time, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1] if pathlib.Path(__file__).parent.name == "tools" else pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser(); ap.add_argument("--only", default="t1,t2,t3,t4,t5")
ap.add_argument("--ref-u", default="", help="CSV of a previous cavity run (N=65,U=0.1) made with tools/cavity_validation.py")
ap.add_argument("--ref-v", default=""); args = ap.parse_args(); run = set(args.only.split(","))

def report(name, ok, msg): print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}", flush=True)

if "t4" in run:     # 求解器核心不需要 MuJoCo（在子行程裡測，不影響後面的測試）
    import subprocess
    def blocked_import(stub):
        code = (
            "import sys, types, traceback\n"
            "ROOT = __ROOT__; sys.path.insert(0, ROOT)\n"
            "sys.modules['mujoco'] = None\n"                                   # 讓 import mujoco 失敗
            "if __STUB__:\n"                                                   # 略過 envs/、envs/lbm_datacenter/ 的 __init__.py，只測核心檔案
            "    for name, sub in (('envs', ''), ('envs.lbm_datacenter', '/lbm_datacenter')):\n"
            "        m = types.ModuleType(name); m.__path__ = [ROOT + '/envs' + sub]; sys.modules[name] = m\n"
            "try:\n"
            "    from envs.lbm_datacenter.sim2d import LBM2D\n"
            "    s = LBM2D(24, 12, 0.05, bc_type=(0, 0, 1, 0), bc_value=[(0.05, 0)] + [(0, 0)] * 3); s.step(2)\n"
            "    print('RESULT OK')\n"
            "except ImportError as e:\n"
            "    fr = [f for f in traceback.extract_tb(e.__traceback__) if f.filename.startswith(ROOT)]\n"
            "    print('RESULT IMPORT_FAIL', e, '|', ' -> '.join(f.filename[len(ROOT) + 1:] + ':' + str(f.lineno) for f in fr[-4:]))\n"
        ).replace("__ROOT__", repr(str(ROOT))).replace("__STUB__", repr(bool(stub)))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        out = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
        return out[-1][7:] if out else "ERROR " + r.stderr[-300:]
    res = blocked_import(stub=True)
    report("t4 求解器核心（lbm_core／lbm_func／lbm_solver／sim2d）不需要 MuJoCo", res == "OK",
           "已在 mujoco 不可 import 的情況下建立並前進" if res == "OK" else res + "  （核心檔案本身仍然 import 了 mujoco）")
    res2 = blocked_import(stub=False)
    if res2 == "OK":
        print("[INFO] 整個套件（含 envs/__init__.py）在沒有 MuJoCo 時也能 import", flush=True)
    else:
        print("[INFO] 整個套件在沒有 MuJoCo 時無法 import（不影響結果：只要有裝 mujoco 就沒事）：" + res2.replace("IMPORT_FAIL ", ""), flush=True)
from envs.lbm_datacenter.sim2d import LBM2D, box, circle

if "t1" in run:     # 與 tools/cavity_validation.py 的結果逐位元比對（N=65, U=0.1, 16000 次 raw step() 呼叫 = 15999 步）
    N, U = 65, 0.1; H = N - 1
    sim = LBM2D(N, N, U * H / 100.0, bc_type=(0, 0, 0, 0), bc_value=[(0, 0), (U, 0), (0, 0), (0, 0)])
    t0 = time.time(); sim.step(15999); f = sim.fields()
    u_mid = f["u"][(N - 1) // 2, :, 0] / U; v_mid = f["u"][:, (N - 1) // 2, 1] / U
    msg = f"{time.time()-t0:.0f}s；first_call_executed={sim.first_call_executed}"
    if args.ref_u:
        ref = np.loadtxt(args.ref_u, delimiter=",", skiprows=1)[:, 1]
        d = np.abs(u_mid - ref).max(); report("t1 方腔流 u 與 cavity_validation 比對", d == 0.0, f"max|差| = {d:.3e}（{msg}）")
        if args.ref_v:
            refv = np.loadtxt(args.ref_v, delimiter=",", skiprows=1)[:, 1]
            d = np.abs(v_mid - refv).max(); report("t1 方腔流 v 與 cavity_validation 比對", d == 0.0, f"max|差| = {d:.3e}")
    else:
        report("t1 方腔流", True, f"沒給 --ref-u，只確認能跑（{msg}）")

if "t2" in run:     # Poiseuille：u(y) = G y (H-y) / (2 nu)
    nx, ny, nu, umax = 32, 33, 0.1, 0.05; H = ny - 1
    G = 8.0 * nu * umax / H ** 2
    sim = LBM2D(nx, ny, nu, bc_type=(1, 0, 1, 0), bc_value=[(0, 0)] * 4); sim.set_body_force(G, 0.0)
    t0 = time.time(); sim.step(40000); u = sim.fields()["u"][nx // 2, :, 0]
    y = np.arange(ny, dtype=float); ua = G * y * (H - y) / (2 * nu)
    err = np.abs(u - ua)[1:-1]; rel = err.max() / ua.max()
    report("t2 Poiseuille", rel < 0.02, f"max|u-u_exact|/u_max = {rel:.4f}；u_max 數值 {u.max():.5f} / 解析 {ua.max():.5f}（G={G:.3e}, nu={nu}, tau={3*nu+.5:.2f}, {time.time()-t0:.0f}s）")

if "t3" in run:     # 資料中心：10 個機箱，通道流；有限、有尾流、速度
    NX, NY = 256, 64; solids = []
    for k in range(10):
        solids.append({"vertices": box(6, 20), "position": (60 + (k % 5) * 30, 20 + (k // 5) * 25)})
    sim = LBM2D(NX, NY, 0.01, bc_type=(0, 0, 1, 0), bc_value=[(0.05, 0)] + [(0, 0)] * 3, solids=solids, initial_velocity=(0.05, 0.0))
    t0 = time.time(); sim.step(2000); f = sim.fields(); sp = np.linalg.norm(f["u"], axis=2)
    ms = (time.time() - t0) / 2000 * 1e3
    report("t3 10 個機箱", bool(np.isfinite(f["u"]).all()) and sp.max() < 0.3,
           f"{ms:.1f} ms/步；|u|max={sp.max():.4f}；rho∈[{f['rho'].min():.4f},{f['rho'].max():.4f}]；Fx(第0個機箱)={sim.solid_force(0)[0]:+.3e}")

if "t5" in run:     # 圓柱：阻力為正、有限
    sim = LBM2D(200, 64, 0.016, bc_type=(0, 0, 1, 0), bc_value=[(0.05, 0)] + [(0, 0)] * 3,
                solids=[{"vertices": circle(8), "position": (50, 32)}], initial_velocity=(0.05, 0.0))
    fx = []
    for _ in range(60): sim.step(100); fx.append(sim.solid_force(0)[0])
    f = sim.fields(); ok = bool(np.isfinite(f["u"]).all()) and np.mean(fx[-20:]) > 0
    report("t5 圓柱 Re≈50", ok, f"平均 Fx（最後 2000 步）= {np.mean(fx[-20:]):+.3e}（單步取樣），|u|max={np.linalg.norm(f['u'],axis=2).max():.4f}")

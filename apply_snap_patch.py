#!/usr/bin/env python3
"""給（已打過 apply_series_patch.py 的）tools/lbm_hotaisle.py 加「整個場的快照」輸出（E1.5.5 同步比較用）。只需執行一次：
  python apply_snap_patch.py [路徑，預設 tools/lbm_hotaisle.py]
新增參數：--snap-every N：在 --series-every 的取樣流程裡，每 N 步（N 必須是 --series-every 的倍數）存一張整個場的 ux、uy（m/s）、ρ、
  以及壓力 p = (ρ−1)/3·(Δx/Δt)²（m²/s²，和 series 的探針壓力同定義）。存到 <out>_snaps.npz：steps、t、ux[k,nx,ny]、uy、p、X、Z、dx、dt。
會先備份成 .bak_snap。
"""
import sys, shutil, pathlib
p = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "tools/lbm_hotaisle.py")
s = p.read_text(encoding="utf-8")
if "snap_every" in s: sys.exit("已經打過補丁了")
if "series_every" not in s: sys.exit("請先執行 apply_series_patch.py")
shutil.copy(p, str(p) + ".bak_snap")
def rep(old, new):
    global s
    assert s.count(old) == 1, f"錨點出現 {s.count(old)} 次：{old[:60]!r}"
    s = s.replace(old, new)
rep('ap.add_argument("--trace", action="store_true")',
    'ap.add_argument("--snap-every", type=int, default=0)   # E1.5.5：每 N 步存整個場（需 --series-every，N 為其倍數）\nap.add_argument("--trace", action="store_true")')
rep('series = []\n', 'series = []\nsnap_steps, snap_ux, snap_uy, snap_p = [], [], [], []\nif a.snap_every > 0 and (a.series_every <= 0 or a.snap_every % a.series_every): sys.exit("--snap-every 必須搭配 --series-every，且是它的倍數")\n')
rep('            _g = sim.fields(); _ug = _g["u"]\n',
    '            _g = sim.fields(); _ug = _g["u"]\n'
    '            if a.snap_every > 0 and steps % a.snap_every == 0:\n'
    '                snap_steps.append(steps); snap_ux.append((_ug[..., 0] * U_conv).astype(np.float32)); snap_uy.append((_ug[..., 1] * U_conv).astype(np.float32)); snap_p.append(((_g["rho"] - 1.0) / 3.0 * U_conv ** 2).astype(np.float32))\n')
rep('print(f"已存：{a.out}.npz"',
    'if a.snap_every > 0:\n'
    '    np.savez(a.out + "_snaps.npz", steps=np.array(snap_steps), t=np.array(snap_steps) * dt, ux=np.array(snap_ux), uy=np.array(snap_uy), p=np.array(snap_p), X=X, Z=Z, dx=dx, dt=dt)\n'
    '    print(f"已存：{a.out}_snaps.npz（{len(snap_steps)} 張場，每 {a.snap_every} 步）")\n'
    'print(f"已存：{a.out}.npz"')
p.write_text(s, encoding="utf-8"); print("完成。備份：", str(p) + ".bak_snap")

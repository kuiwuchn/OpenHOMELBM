#!/usr/bin/env python3
"""給 tools/lbm_hotaisle.py 加時間序列輸出（T1.5 用）。只需執行一次：python apply_series_patch.py [路徑，預設 tools/lbm_hotaisle.py]
新增參數：--series-every N（每 N 步記一列；0＝不記）、--series-points "fx,fy;fx,fy"（探針位置，佔 (nx−1)、(ny−1) 的比例）。
npz 多兩個鍵：series（每列：步、時間 s、入流 m²/s、天花板內側一列出流 m²/s、平均 ρ、然後每個探針 ux、uy（m/s）、p（m²/s²，動壓＝(ρ−1)/3·(Δx/Δt)²））、
series_pts（每個探針：節點 i、j、物理座標 x、y）。--window 要是 --series-every 的倍數。會先備份成 .bak_series。
"""
import sys, shutil, pathlib
p = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "tools/lbm_hotaisle.py")
s = p.read_text(encoding="utf-8")
if "series_every" in s: sys.exit("已經打過補丁了")
shutil.copy(p, str(p) + ".bak_series")

def rep(old, new):
    global s
    assert s.count(old) == 1, f"錨點出現 {s.count(old)} 次：{old[:60]!r}"
    s = s.replace(old, new)

rep('ap.add_argument("--trace", action="store_true")',
    'ap.add_argument("--series-every", type=int, default=0); ap.add_argument("--series-points", default="0.5,0.5;0.25,0.5;0.5,0.9;0.1,0.4")\n'
    'ap.add_argument("--trace", action="store_true")')
rep('frames_speed, frame_steps = [], []\n',
    'frames_speed, frame_steps = [], []\n'
    'series = []\n'
    'series_nodes = [(int(round(float(_p.split(",")[0]) * (nx - 1))), int(round(float(_p.split(",")[1]) * (ny - 1)))) for _p in a.series_points.split(";") if _p.strip()]\n'
    'if a.series_every > 0 and a.window % a.series_every: sys.exit("--window 必須是 --series-every 的倍數")\n')
rep('    else:\n        sim.step(a.window); steps += a.window\n',
    '    elif a.series_every > 0:\n'
    '        for _k in range(a.window // a.series_every):\n'
    '            sim.step(a.series_every); steps += a.series_every\n'
    '            _g = sim.fields(); _ug = _g["u"]\n'
    '            series.append([steps, steps * dt, float((_ug[0, :, 0].sum() + (-_ug[nx - 1, :, 0]).sum()) * dx * U_conv), float(_ug[:, ny - 2, 1].sum() * dx * U_conv), float(_g["rho"].mean())]\n'
    '                          + [float(v) for (_i, _j) in series_nodes for v in (_ug[_i, _j, 0] * U_conv, _ug[_i, _j, 1] * U_conv, (_g["rho"][_i, _j] - 1.0) / 3.0 * U_conv ** 2)])\n'
    '    else:\n        sim.step(a.window); steps += a.window\n')
rep('probe=(probe if probe is not None else np.zeros((0, 6))),',
    'probe=(probe if probe is not None else np.zeros((0, 6))), series=np.array(series).reshape(len(series), -1), '
    'series_pts=np.array([[_i, _j, (_i * dx if a.exact_coords else _i / (nx - 1) * W), (_j * dx if a.exact_coords else _j / (ny - 1) * H)] for _i, _j in series_nodes]),')
p.write_text(s, encoding="utf-8")
print("完成。備份：", str(p) + ".bak_series")

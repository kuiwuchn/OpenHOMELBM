#!/usr/bin/env python3
"""實驗：在 HOME-LBM 的碰撞裡加一個「體積（跡）鬆弛率」參數。放在 repo 根目錄（OpenHOMELBM）執行一次：python apply_bulk_patch.py
做了什麼：改 envs/lbm_datacenter/lbm_func.py（先備份成 lbm_func.py.bak）。原本的程式每一步把二階矩的「跡」（兩個正向應力的和）直接設成平衡值，也就是體積鬆弛率固定是 1；
改完之後，用環境變數 HOME_BULK_KEEP 控制要保留多少非平衡的跡：s_b = 1 − HOME_BULK_KEEP。
  HOME_BULK_KEEP 沒設或 = 0 → 行為和原本完全一樣（預設）；0.9 → s_b = 0.1；0.98 → s_b = 0.02（體積黏滯約 ζ ≈ (1/3)(1/s_b − 1/2)，是我憑記憶的公式）。
用法：HOME_BULK_KEEP=0.98 python plug_flow_lbm.py     或    HOME_BULK_KEEP=0.98 python tools/lbm_hotaisle.py ...
還原：把 lbm_func.py.bak 複製回 lbm_func.py。
"""
import pathlib, shutil, sys
p = pathlib.Path('envs/lbm_datacenter/lbm_func.py')
if not p.exists(): sys.exit('找不到 envs/lbm_datacenter/lbm_func.py：請在 OpenHOMELBM 的 repo 根目錄執行')
raw = p.read_bytes().decode('utf-8'); nl = '\r\n' if '\r\n' in raw else '\n'; s = raw.replace('\r\n', '\n')
if 'BULK_KEEP' in s: sys.exit('已經改過了（找到 BULK_KEEP），不重複改')
shutil.copy(p, p.with_suffix('.py.bak'))
a = "import warp as wp\nfrom .lbm_core import HomeFlow\n"; assert s.count(a) == 1, '開頭的 import 和預期不同'
s = s.replace(a, "import os\nimport warp as wp\nfrom .lbm_core import HomeFlow\n\nBULK_KEEP = wp.constant(wp.float32(float(os.environ.get('HOME_BULK_KEEP', '0.0'))))   # 實驗：跡（體積）鬆弛率 s_b = 1 − BULK_KEEP；0 = 原本的行為（跡每步設成平衡值）\n")
a = "        pixx_part = (pixx - piyy) / 2.0\n        piyy_part = (piyy - pixx) / 2.0\n"; assert s.count(a) == 1, '找不到 pixx_part／piyy_part 那兩行'
s = s.replace(a, a + "        trace_neq = (pixx + piyy) - 2.0 * rhoVar / 3.0 - Ru2 - Rv2\n")
a = "            + (1.0 - Omega) / 2.0 * (Fx * ux - Fy * uy)\n        )"; assert s.count(a) == 1, '找不到 pixx 的最後一行'
s = s.replace(a, "            + (1.0 - Omega) / 2.0 * (Fx * ux - Fy * uy)\n            + 0.5 * BULK_KEEP * trace_neq\n        )")
a = "            + (1.0 - Omega) / 2.0 * (Fy * uy - Fx * ux)\n        )"; assert s.count(a) == 1, '找不到 piyy 的最後一行'
s = s.replace(a, "            + (1.0 - Omega) / 2.0 * (Fy * uy - Fx * ux)\n            + 0.5 * BULK_KEEP * trace_neq\n        )")
p.write_bytes(s.replace('\n', nl).encode('utf-8')); print('已修改', p, '（備份：', p.with_suffix('.py.bak'), '）；HOME_BULK_KEEP 預設 0 = 原行為')

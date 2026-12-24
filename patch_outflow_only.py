#!/usr/bin/env python3
"""「只准流出」補丁：在 LBM 的**壓力出口**節點上，若外向法向速度是負的（回流），就設成 0（零梯度出口不受影響）。
用法（在 repo 根目錄）：
  python patch_outflow_only.py status     # 看現在有沒有套用
  python patch_outflow_only.py apply      # 套用（會先備份成 lbm_func.py.before_outflow_only）
  python patch_outflow_only.py revert     # 還原成套用前的檔案
只改 envs/lbm_datacenter/lbm_func.py 的 apply_bc_core 裡的一小段；找不到完全相同的原文就不會動檔案。
注意：這會讓「所有」用到壓力出口（邊界節點型別 2）的案例都套用這個規則（包含 E7 範例）；零梯度出口（型別 1）不受影響。用 revert 可以回到原來的行為。
"""
import pathlib, shutil, sys
TARGET = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("envs/lbm_datacenter/lbm_func.py")
BACKUP = TARGET.with_name(TARGET.name + ".before_outflow_only")
MARK = "[outflow-only patch]"
cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
if not TARGET.is_file(): sys.exit(f"找不到 {TARGET}（請在 repo 根目錄執行，或把路徑放在第二個參數）")
raw = TARGET.read_bytes().decode("utf-8"); nl = "\r\n" if "\r\n" in raw else "\n"
patched = MARK in raw
if cmd == "status":
    print(f"{TARGET}：{'已套用' if patched else '未套用'}（換行 {'CRLF' if nl == chr(13) + chr(10) else 'LF'}）；備份{'存在' if BACKUP.is_file() else '不存在'}"); sys.exit(0)
if cmd == "revert":
    if not BACKUP.is_file(): sys.exit("沒有備份檔，無法還原（可能從來沒套用過）")
    shutil.copyfile(BACKUP, TARGET); print(f"已還原：{TARGET}（取自 {BACKUP.name}）"); sys.exit(0)
if cmd != "apply": sys.exit("用法：python patch_outflow_only.py status|apply|revert")
if patched: sys.exit("已經套用過了，不重複套用")
old = (f"        else:  # 1: zero gradient (open outlet); 2: pressure outlet (zero-gradient velocity, fixed density){nl}"
       f"            flow.u_post[ibc, jbc][0] = flow.u_post[inb, jnb][0]{nl}"
       f"            flow.u_post[ibc, jbc][1] = flow.u_post[inb, jnb][1]{nl}")
if raw.count(old) != 1: sys.exit(f"找不到完全相同的原文（找到 {raw.count(old)} 處）；你的檔案可能和我看到的版本不同，沒有改動。請把 apply_bc_core 裡這一段貼給我。")
new = old + (f"            if nt == 2:  # {MARK} 外向法向速度若是負的（回流）就設成 0{nl}"
             f"                if dr == 0:{nl}                    flow.u_post[ibc, jbc][0] = wp.min(flow.u_post[ibc, jbc][0], 0.0){nl}"
             f"                elif dr == 2:{nl}                    flow.u_post[ibc, jbc][0] = wp.max(flow.u_post[ibc, jbc][0], 0.0){nl}"
             f"                elif dr == 1:{nl}                    flow.u_post[ibc, jbc][1] = wp.max(flow.u_post[ibc, jbc][1], 0.0){nl}"
             f"                else:{nl}                    flow.u_post[ibc, jbc][1] = wp.min(flow.u_post[ibc, jbc][1], 0.0){nl}")
if not BACKUP.is_file(): shutil.copyfile(TARGET, BACKUP)
TARGET.write_bytes(raw.replace(old, new).encode("utf-8")); print(f"已套用：{TARGET}；備份：{BACKUP.name}")

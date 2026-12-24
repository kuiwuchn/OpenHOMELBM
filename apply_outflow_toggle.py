#!/usr/bin/env python3
"""在 envs/lbm_datacenter/lbm_func.py 加環境變數 HOME_OUTFLOW_ONLY（預設 1＝保持現有的回流截斷；0＝關掉）。
在 OpenHOMELBM 根目錄執行一次；會先備份成 lbm_func.py.bak2。可重複執行（已加過會跳過）。
"""
import pathlib, re, shutil, sys
p = pathlib.Path("envs/lbm_datacenter/lbm_func.py")
if not p.exists(): sys.exit("找不到 envs/lbm_datacenter/lbm_func.py：請在 OpenHOMELBM 根目錄執行")
s = p.read_text(encoding="utf-8")
if "OUTFLOW_ONLY" in s: sys.exit("已經加過了，不再重複")
m = re.search(r"^BULK_KEEP\s*=\s*wp\.constant\(.*$", s, re.M)
if not m: sys.exit("找不到 BULK_KEEP 那一行：請先確認 apply_bulk_patch.py 已套用")
if s.count("if nt == 2:  # [outflow-only patch]") != 1: sys.exit("找不到唯一的 '[outflow-only patch]' 那一行，不動檔案")
shutil.copy(p, p.with_name(p.name + ".bak2"))
new_const = "OUTFLOW_ONLY = wp.constant(wp.float32(float(os.environ.get('HOME_OUTFLOW_ONLY', '1.0'))))"
s = s[:m.end()] + "\n" + new_const + s[m.end():]
s = s.replace("if nt == 2:  # [outflow-only patch]", "if nt == 2 and OUTFLOW_ONLY > 0.5:  # [outflow-only patch]")
p.write_text(s, encoding="utf-8")
print("完成：備份在 envs/lbm_datacenter/lbm_func.py.bak2；HOME_OUTFLOW_ONLY=0 可關掉回流截斷（預設 1＝與原本相同）")

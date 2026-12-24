#!/usr/bin/env python3
"""讀 STL（ASCII 或二進位）：印出整體範圍、每個 solid 的範圍，以及在指定位置 x 附近的切片範圍（y、z）。
用途：用 NVIDIA 的 obstacle.stl 量出真正的機櫃／障礙物尺寸，不要自己猜。
用法：python stl_bbox.py obstacle.stl [--slice-x 20 --half-width 0.3]
座標是 NVIDIA 的：x＝沿通道長度、y＝通道寬度方向、z＝高度。
"""
import argparse, re, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("stl"); ap.add_argument("--slice-x", type=float, default=None); ap.add_argument("--half-width", type=float, default=0.3)
a = ap.parse_args(); raw = open(a.stl, "rb").read()
def parse_ascii(txt):
    solids = []; cur = None
    for line in txt.splitlines():
        l = line.strip()
        if l.startswith("solid"): cur = [l[5:].strip() or "(no name)", []]; solids.append(cur)
        elif l.startswith("vertex") and cur is not None: cur[1].append([float(x) for x in l.split()[1:4]])
    return [(n, np.array(v).reshape(-1, 3, 3)) for n, v in solids if v]
head = raw[:2000].decode("latin1", "ignore")
if raw[:5] == b"solid" and "facet" in head: sol = parse_ascii(raw.decode("latin1"))
else:
    n = int(np.frombuffer(raw[80:84], "<u4")[0]); dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    if 84 + 50 * n > len(raw): sys.exit("檔案不是有效的 STL（二進位長度對不上）")
    sol = [("(binary)", np.frombuffer(raw, dt, count=n, offset=84)["v"].astype(float))]
allv = np.concatenate([v.reshape(-1, 3) for _, v in sol])
f = lambda arr: "  ".join(f"{c}: {arr[:, i].min():.4f} ～ {arr[:, i].max():.4f}（{arr[:, i].max() - arr[:, i].min():.4f}）" for i, c in enumerate("xyz"))
print(f"檔案：{a.stl}；solid 數 {len(sol)}；三角形共 {sum(len(v) for _, v in sol)} 個")
print("整體範圍  " + f(allv))
for nme, v in sol[:30]: print(f"  solid「{nme}」{len(v)} 個三角形：" + f(v.reshape(-1, 3)))
if len(sol) > 30: print(f"  …（還有 {len(sol) - 30} 個 solid）")
if a.slice_x is not None:
    tri = np.concatenate([v for _, v in sol]); xs = tri[:, :, 0]; m = (xs.max(1) >= a.slice_x - a.half_width) & (xs.min(1) <= a.slice_x + a.half_width)
    if m.any(): print(f"x = {a.slice_x} ± {a.half_width} m 附近的三角形 {int(m.sum())} 個；它們的範圍  " + f(tri[m].reshape(-1, 3)))
    else: print(f"x = {a.slice_x} ± {a.half_width} m 附近沒有三角形")

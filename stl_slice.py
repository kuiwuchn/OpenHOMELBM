#!/usr/bin/env python3
"""把 STL 用平面 x = x0 切開，印出切面輪廓（y–z 平面上的線段，合併成連續線），並畫成圖。
用途：看 NVIDIA 的 obstacle.stl 在某個位置的橫截面長什麼樣子（通道裡有沒有東西、各牆的位置與高度）。
用法：python stl_slice.py obstacle.stl --x 20.04 20.4 --out slice
      會印出每個 x 的切面線段，並存 slice_x20.04.png、slice_x20.4.png
座標是 NVIDIA 的：x＝沿通道長度、y＝通道寬度方向、z＝高度。
（stl_bbox.py 的「切片範圍」是取穿過那一段的三角形的頂點範圍，大三角形（地板、牆）會把範圍撐到整個通道，所以看不出東西；這支才是真正的切面。）
"""
import argparse, re, sys, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("stl"); ap.add_argument("--x", type=float, nargs="+", required=True); ap.add_argument("--out", default="stl_slice"); ap.add_argument("--tol", type=float, default=1e-3)
a = ap.parse_args(); raw = open(a.stl, "rb").read()
head = raw[:2000].decode("latin1", "ignore")
if raw[:5] == b"solid" and "facet" in head:
    V = np.array([[float(x) for x in m] for m in re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", raw.decode("latin1"))]).reshape(-1, 3, 3)
else:
    n = int(np.frombuffer(raw[80:84], "<u4")[0]); dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]); V = np.frombuffer(raw, dt, count=n, offset=84)["v"].astype(float)
def slice_segments(V, x0):
    segs = []
    for t in V:
        d = t[:, 0] - x0
        if np.all(d > 1e-9) or np.all(d < -1e-9) or np.all(np.abs(d) <= 1e-9): continue
        pts = []
        for i in range(3):
            j = (i + 1) % 3
            if abs(d[i]) <= 1e-9: pts.append(t[i, 1:])
            if d[i] * d[j] < -1e-18:
                w = d[i] / (d[i] - d[j]); pts.append(t[i, 1:] + w * (t[j, 1:] - t[i, 1:]))
        if len(pts) >= 2:
            p = np.array(pts); 
            if np.linalg.norm(p[0] - p[1]) > 1e-9: segs.append((p[0], p[1]))
    return segs
def merge(intervals, tol):
    out = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1] + tol: out[-1][1] = max(out[-1][1], hi)
        else: out.append([lo, hi])
    return out
for x0 in a.x:
    segs = slice_segments(V, x0); tag = f"{x0:g}"
    print(f"\n══ 切面 x = {x0} m：{len(segs)} 條線段")
    if not segs: continue
    vert, horiz, other = {}, {}, []
    for p, q in segs:
        if abs(p[0] - q[0]) < a.tol: vert.setdefault(round((p[0] + q[0]) / 2 / a.tol) * a.tol, []).append(sorted((p[1], q[1])))
        elif abs(p[1] - q[1]) < a.tol: horiz.setdefault(round((p[1] + q[1]) / 2 / a.tol) * a.tol, []).append(sorted((p[0], q[0])))
        else: other.append((p, q))
    print("垂直線（y 固定，z 的範圍）：")
    for y in sorted(vert): print(f"  y = {y:+.4f}：" + "；".join(f"z {lo:.4f}～{hi:.4f}" for lo, hi in merge(vert[y], a.tol)))
    print("水平線（z 固定，y 的範圍）：")
    for z in sorted(horiz): print(f"  z = {z:.4f}：" + "；".join(f"y {lo:+.4f}～{hi:+.4f}" for lo, hi in merge(horiz[z], a.tol)))
    if other:
        o = np.array([[*p, *q] for p, q in other]); print(f"斜線／其他：{len(other)} 條；y {o[:, [0, 2]].min():+.4f}～{o[:, [0, 2]].max():+.4f}，z {o[:, [1, 3]].min():.4f}～{o[:, [1, 3]].max():.4f}")
    fig, ax = plt.subplots(figsize=(7, 5.6))
    for p, q in segs: ax.plot([p[0], q[0]], [p[1], q[1]], color="#111827", lw=1.6)
    ax.set_aspect("equal"); ax.set_xlabel("y (m)  [across the aisle]"); ax.set_ylabel("z (m)  [height]"); ax.set_title(f"{pathlib.Path(a.stl).name}  slice at x = {x0} m"); ax.grid(alpha=0.3)
    o = f"{a.out}_x{tag}.png"; fig.tight_layout(); fig.savefig(o, dpi=130); print("已存：", o)

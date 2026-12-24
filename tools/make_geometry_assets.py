"""產生幾何範例素材：場地遮罩圖（PNG）、SVG、STL。
usage: python tools/make_geometry_assets.py [輸出資料夾，預設 configs/realtime_2d/geometry_assets]
素材對應 configs/realtime_2d/datacenter2d_phys_geometry_files_example.jsonc（計算域 20 m × 10 m）。"""
import math, os, sys
import numpy as np
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join("configs", "realtime_2d", "geometry_assets")
os.makedirs(out, exist_ok=True)

# 1) 場地遮罩圖：400×200 px 對應整個 20×10 m（0.05 m/px）。白＝流體、黑＝固體。右上角方塊（L 形房間）＋ 一根圓柱 ＋ 一個矩形箱子
import cv2
img = np.full((200, 400), 255, np.uint8)
img[0:100, 200:400] = 0                                      # 右上角：x 10–20 m、y 5–10 m（影像的 y 軸向下，所以是上面 100 列）
cv2.circle(img, (280, 150), 16, 0, -1)                       # 圓柱：中心 (14, 2.5) m、半徑 0.8 m
img[135:175, 340:352] = 0                                    # 箱子：x 17–17.6 m、y 1.25–3.25 m
cv2.imwrite(os.path.join(out, "room_mask.png"), img)

# 2) SVG：T 形截面（單位 = 公分）：上橫桿 200×40、下豎桿 40×160 → 2 m × 2 m
open(os.path.join(out, "rack_T.svg"), "w").write('''<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">
  <path d="M 0 0 H 200 V 40 H 120 V 200 H 80 V 40 H 0 Z" fill="black"/>
</svg>
''')

# 3) STL：圓柱（半徑 0.5、高 2，單位 = 公尺），ASCII 格式
n, tris = 48, []
for k in range(n):
    a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
    p0, p1 = (0.5 * math.cos(a0), 0.5 * math.sin(a0)), (0.5 * math.cos(a1), 0.5 * math.sin(a1))
    tris += [[(*p0, 0), (*p1, 0), (*p1, 2)], [(*p0, 0), (*p1, 2), (*p0, 2)], [(0, 0, 0), (*p1, 0), (*p0, 0)], [(0, 0, 2), (*p0, 2), (*p1, 2)]]
with open(os.path.join(out, "cylinder.stl"), "w") as f:
    f.write("solid cylinder\n")
    for t in tris:
        f.write("facet normal 0 0 0\n outer loop\n" + "".join(f"  vertex {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in t) + " endloop\nendfacet\n")
    f.write("endsolid cylinder\n")
print("已產生：", ", ".join(sorted(os.listdir(out))), "→", out)

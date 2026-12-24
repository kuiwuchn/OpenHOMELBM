"""Unit tests for tools/geometry_tools.py（不需要 GPU；遮罩圖需要 opencv）。
usage: python tools/test_geometry_tools.py"""
import math, os, struct, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry_tools as gt
fails = []
def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"：{msg}" if msg else "")); 
    if not ok: fails.append(name)
def close(a, b, rel=1e-6): return abs(a - b) <= rel * max(1.0, abs(b))
def raises(fn):
    try: fn()
    except gt.GeometryError: return True
    return False
TMP = tempfile.mkdtemp()
def wr(name, data, mode="w"):
    p = os.path.join(TMP, name); open(p, mode).write(data); return p

# ── 多邊形工具 ──
sq = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float)
check("面積：逆時針為正、順時針為負；質心", close(gt.polygon_area(sq), 2.0) and close(gt.polygon_area(sq[::-1]), -2.0) and np.allclose(gt.polygon_centroid(sq), [1.0, 0.5]))
check("as_polygon：去掉重複的結尾點與連續重複點", len(gt.as_polygon([[0, 0], [1, 0], [1, 0], [1, 1], [0, 0]])) == 3)
check("as_polygon：少於 3 點、含 NaN、形狀不對 → 報錯", raises(lambda: gt.as_polygon([[0, 0], [1, 1]])) and raises(lambda: gt.as_polygon([[0, 0], [1, 0], [float("nan"), 1]])) and raises(lambda: gt.as_polygon([1, 2, 3])))
bow = np.array([[0, 0], [1, 1], [1, 0], [0, 1]], float)
check("is_simple：正方形 True、領結（自交）False", gt.is_simple_polygon(sq) and not gt.is_simple_polygon(bow))
t = np.linspace(0, 2 * math.pi, 720, endpoint=False); circ = np.column_stack([np.cos(t), np.sin(t)])
sp = gt.simplify_polygon(circ, 0.002)
check("simplify：720 點的圓（容許偏差 0.002）簡化後點數變少、面積誤差 < 0.5%、仍是簡單多邊形", len(sp) < 120 and abs(gt.polygon_area(sp) / gt.polygon_area(circ) - 1) < 0.005 and gt.is_simple_polygon(sp), f"{len(sp)} 點、面積誤差 {100*abs(gt.polygon_area(sp)/gt.polygon_area(circ)-1):.2f}%")
check("simplify：eps=0 或點數 ≤ 4 時原樣回傳", len(gt.simplify_polygon(circ, 0.0)) == 720 and len(gt.simplify_polygon(sq, 5.0)) == 4)

# ── 參數化形狀 ──
b = gt.box_polygon(0.6, 2.0)
check("box：x 方向 = width、y 方向 = length", close(np.ptp(b[:, 0]), 0.6) and close(np.ptp(b[:, 1]), 2.0) and close(gt.polygon_area(b), 1.2))
c = gt.ellipse_polygon(0.5, 0.5, 0.1)
check("circle：面積 = πr²（頂點外放，誤差 < 1e-6）；弦高 ≤ 0.05 格", abs(gt.polygon_area(c) / (math.pi * 0.25) - 1) < 1e-6 and (0.5 * (1 - math.cos(math.pi / len(c))) <= 0.005 + 1e-9), f"{len(c)} 段")
e = gt.ellipse_polygon(1.0, 0.4, 0.1)
check("ellipse：面積 = π·rx·ry", abs(gt.polygon_area(e) / (math.pi * 0.4) - 1) < 1e-6)
check("半徑越大分段越多、極小半徑仍有下限", len(gt.ellipse_polygon(2.0, 2.0, 0.1)) > len(c) > 12 and len(gt.ellipse_polygon(0.001, 0.001, 0.1)) >= 12)
r = gt.place(b, angle_deg=90, offset=(5, 3))
check("place：旋轉 90° 後 x、y 範圍對調，並平移到指定位置", close(np.ptp(r[:, 0]), 2.0) and close(np.ptp(r[:, 1]), 0.6) and np.allclose(r.mean(axis=0), [5, 3]))
check("place：scale 與 origin（繞 origin 旋轉）", close(gt.polygon_area(gt.place(b, scale=2.0)), 4 * 1.2) and np.allclose(gt.place(np.array([[1.0, 0.0]]), angle_deg=90, origin=(1.0, 1.0)), [[2.0, 1.0]]))

# ── 遮罩圖 ──
try:
    import cv2
    img = np.full((100, 200), 255, np.uint8); img[20:70, 40:80] = 0                         # 黑色長方形（x 40–80、y 20–70，影像座標）
    pm = os.path.join(TMP, "rect.png"); cv2.imwrite(pm, img)
    pl = gt.mask_to_polygons(pm, (4.0, 2.0))
    A = abs(gt.polygon_area(pl[0])); cen = gt.polygon_centroid(pl[0])
    check("mask：黑色長方形 → 1 個輪廓；面積 ≈ 0.8×1.0 m²（誤差 < 3%）", len(pl) == 1 and abs(A / 0.8 - 1) < 0.03, f"{len(pl)} 個、面積 {A:.3f}")
    check("mask：質心位置正確（y 軸向上翻轉）：(1.2, 1.1) m", np.allclose(cen, [1.2, 1.1], atol=0.03), str(np.round(cen, 3)))
    ring = np.full((100, 200), 255, np.uint8); ring[10:90, 50:150] = 0; ring[30:70, 70:130] = 255
    cv2.imwrite(os.path.join(TMP, "ring.png"), ring); pr = gt.mask_to_polygons(os.path.join(TMP, "ring.png"), (4.0, 2.0))
    areas = sorted(abs(gt.polygon_area(q)) for q in pr)
    check("mask：有洞的形狀 → 外輪廓與洞的輪廓各一個", len(pr) == 2 and abs(areas[1] / (80 * 100 * 0.0004) - 1) < 0.03 and abs(areas[0] / (40 * 60 * 0.0004) - 1) < 0.05, str([round(a, 3) for a in areas]))
    pb = gt.mask_to_polygons(pm, (4.0, 2.0), solid_is="bright")
    check("mask：solid_is='bright'（白色是固體）→ 背景變固體，長方形變成洞", len(pb) == 2 and max(abs(gt.polygon_area(q)) for q in pb) > 7.0)
    check("mask：min_area_m2 會濾掉小雜點", len(gt.mask_to_polygons(pm, (4.0, 2.0), min_area_m2=2.0)) == 0)
    check("mask：simplify_m 讓輪廓點數變少", max(len(q) for q in gt.mask_to_polygons(pm, (4.0, 2.0), simplify_m=0.02)) <= max(len(q) for q in gt.mask_to_polygons(pm, (4.0, 2.0), simplify_m=0.0)))
    corner = np.full((100, 200), 255, np.uint8); corner[0:50, 100:200] = 0; cv2.imwrite(os.path.join(TMP, "corner.png"), corner)
    pc0 = gt.mask_to_polygons(os.path.join(TMP, "corner.png"), (4.0, 2.0))[0]; pc1 = gt.mask_to_polygons(os.path.join(TMP, "corner.png"), (4.0, 2.0), extend_border=True)[0]
    check("mask：碰到圖片邊緣的固體——預設停在邊緣內側；extend_border=True 則延伸到邊緣外（x > W、y > H）", pc0[:, 0].max() < 4.0 and pc0[:, 1].max() < 2.0 and pc1[:, 0].max() > 4.0 and pc1[:, 1].max() > 2.0 and abs(pc1[:, 0].max() - 4.0) < 0.2, f"預設 x_max={pc0[:,0].max():.4f}，延伸 x_max={pc1[:,0].max():.4f}")
    check("mask：extend_border 不會讓不碰邊緣的形狀改變", abs(abs(gt.polygon_area(gt.mask_to_polygons(pm, (4.0, 2.0), extend_border=True)[0])) / A - 1) < 1e-9)
    check("mask：不存在的檔案、solid_is 寫錯 → 報錯", raises(lambda: gt.mask_to_polygons(os.path.join(TMP, "nope.png"), (1, 1))) and raises(lambda: gt.mask_to_polygons(pm, (1, 1), solid_is="x")))
except ImportError:
    print("[INFO] 沒有 opencv，略過遮罩圖測試")

# ── SVG ──
svg = '''<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100">
  <rect x="10" y="10" width="20" height="40"/>
  <circle cx="100" cy="50" r="10"/>
  <polygon points="150,10 170,10 160,30"/>
  <path d="m 0 0 h 10 v 10 h -10 z" transform="translate(50,70)"/>
  <path d="M 10 0 C 10 5.523 5.523 10 0 10 C -5.523 10 -10 5.523 -10 0 C -10 -5.523 -5.523 -10 0 -10 C 5.523 -10 10 -5.523 10 0 Z" transform="translate(120,70)"/>
  <path d="M 190 10 A 10 10 0 1 1 170 10 A 10 10 0 1 1 190 10 Z"/>
  <g transform="translate(0,0) scale(2)"><rect x="0" y="0" width="5" height="5"/></g>
</svg>'''
ps = gt.svg_to_polygons(wr("t.svg", svg), scale_m_per_unit=0.1)
ar = sorted(abs(gt.polygon_area(q)) for q in ps)
check("svg：解析出 7 個形狀（rect、circle、polygon、相對路徑、貝茲曲線、圓弧、含 scale 的群組）", len(ps) == 7, str(len(ps)))
exp = sorted([20 * 40 * 0.01, math.pi * 100 * 0.01, 0.5 * 20 * 20 * 0.01, 100 * 0.01, math.pi * 100 * 0.01, math.pi * 100 * 0.01, 100 * 0.01])
check("svg：各形狀的面積正確（scale 0.1 m/unit；貝茲圓與圓弧圓誤差 < 1%）", all(abs(a / b - 1) < 0.01 for a, b in zip(ar, exp)), str([round(a, 3) for a in ar]))
check("svg：transform（translate）與 flip_y：相對路徑方塊的質心在 (5.5, −7.5) m", any(np.allclose(gt.polygon_centroid(q), [5.5, -7.5], atol=1e-6) for q in ps))
check("svg：flip_y=False 時 y 不翻轉", any(np.allclose(gt.polygon_centroid(q), [5.5, 7.5], atol=1e-6) for q in gt.svg_to_polygons(wr("t2.svg", svg), 0.1, flip_y=False)))
check("svg：不存在的檔案、壞掉的 XML → 報錯", raises(lambda: gt.svg_to_polygons(os.path.join(TMP, "x.svg"))) and raises(lambda: gt.svg_to_polygons(wr("bad.svg", "<svg><rect"))))
check("svg：不支援的 transform → 報錯", raises(lambda: gt.svg_to_polygons(wr("tr.svg", '<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1" transform="foo(1)"/></svg>'))))

# ── STL ──
def box_tris(x0, x1, y0, y1, z0, z1):
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return [[v[i] for i in tri] for tri in f]
def ascii_stl(tris): return "solid t\n" + "".join("facet normal 0 0 0\n outer loop\n" + "".join(f"  vertex {a} {b} {c}\n" for a, b, c in t) + " endloop\nendfacet\n" for t in tris) + "endsolid t\n"
def bin_stl(tris):
    out = bytearray(80) + struct.pack("<I", len(tris))
    for t in tris: out += struct.pack("<12fH", 0, 0, 0, *[c for p in t for c in p], 0)
    return bytes(out)
bx = box_tris(0, 2, 0, 1, 0, 1)
la = gt.stl_slice_polygons(wr("box_a.stl", ascii_stl(bx)), 0.5)
lb = gt.stl_slice_polygons(wr("box_b.stl", bin_stl(bx), "wb"), 0.5)
check("stl：長方體（ASCII）在 z=0.5 的截面是 1 個封閉輪廓，面積 = 2", len(la) == 1 and close(abs(gt.polygon_area(la[0])), 2.0, 1e-6))
check("stl：二進位格式得到相同的截面", len(lb) == 1 and close(abs(gt.polygon_area(lb[0])), 2.0, 1e-6))
check("stl：unit_m 換算（0.1 m/單位 → 面積 ×0.01）", close(abs(gt.polygon_area(gt.stl_slice_polygons(wr("box_a.stl", ascii_stl(bx)), 0.5, unit_m=0.1)[0])), 0.02, 1e-6))
check("stl：剛好落在頂點高度（z=0 與 z=1）不會出錯", len(gt.stl_slice_polygons(os.path.join(TMP, "box_a.stl"), 0.0)) == 1 and len(gt.stl_slice_polygons(os.path.join(TMP, "box_a.stl"), 1.0)) == 1)
check("stl：超出模型高度 → 報錯", raises(lambda: gt.stl_slice_polygons(os.path.join(TMP, "box_a.stl"), 5.0)))
check("stl：有破洞（少一個三角形）→ 報錯，不會悄悄收下斷掉的線", raises(lambda: gt.stl_slice_polygons(wr("hole.stl", ascii_stl(bx[:-1])), 0.5)))
n = 64; cyl = []
for k in range(n):
    a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n; p0 = (0.5 * math.cos(a0), 0.5 * math.sin(a0)); p1 = (0.5 * math.cos(a1), 0.5 * math.sin(a1))
    cyl += [[(*p0, 0), (*p1, 0), (*p1, 1)], [(*p0, 0), (*p1, 1), (*p0, 1)], [(0, 0, 0), (*p1, 0), (*p0, 0)], [(0, 0, 1), (*p0, 1), (*p1, 1)]]
lc = gt.stl_slice_polygons(wr("cyl.stl", ascii_stl(cyl)), 0.5)
check("stl：圓柱的截面 ≈ 圓（面積 ≈ π·0.25，誤差 < 0.5%）", len(lc) == 1 and abs(abs(gt.polygon_area(lc[0])) / (math.pi * 0.25) - 1) < 0.005)
two = bx + box_tris(5, 6, 0, 1, 0, 1)
check("stl：兩個分開的物體 → 兩個輪廓", len(gt.stl_slice_polygons(wr("two.stl", ascii_stl(two)), 0.5)) == 2)
check("stl：不存在的檔案、太短的二進位檔 → 報錯", raises(lambda: gt.read_stl(os.path.join(TMP, "x.stl"))) and raises(lambda: gt.read_stl(wr("short.stl", b"abc", "wb"))))
print(f"\n{'全部通過' if not fails else '失敗：' + ', '.join(fails)}")
sys.exit(1 if fails else 0)

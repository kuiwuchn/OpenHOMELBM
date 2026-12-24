"""Geometry helpers for the Datacenter 2D setup: parametric shapes / polygons / mask images / SVG / STL slices  ->  closed polygons (metres).

numpy only.  cv2 is imported lazily and only for mask images.  All lengths in metres; x to the right, y up; domain origin at the lower-left node.
The solver treats every polygon (also a hole outline) as a closed wall, so a shape with holes simply becomes several polygons.
"""
from __future__ import annotations

import math
import os
import re
import struct
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class GeometryError(ValueError):
    """Bad geometry input (the message says what and where)."""


# ───────────────────────────── polygon utilities ─────────────────────────────
def as_polygon(vs: Any, where: str = "polygon") -> np.ndarray:
    P = np.asarray(vs, dtype=float)
    if P.ndim != 2 or P.shape[1] != 2:
        raise GeometryError(f"{where}：頂點必須是 [[x, y], ...]")
    if not np.isfinite(P).all():
        raise GeometryError(f"{where}：頂點含有 NaN 或 inf")
    if len(P) > 1 and np.allclose(P[0], P[-1]):
        P = P[:-1]                                           # 去掉重複的結尾點
    keep = [0] + [i for i in range(1, len(P)) if not np.allclose(P[i], P[i - 1])]
    P = P[keep]
    if len(P) < 3:
        raise GeometryError(f"{where}：至少需要 3 個不同的頂點")
    return P


def polygon_area(P: np.ndarray) -> float:
    """Signed area (counter-clockwise > 0)."""
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polygon_centroid(P: np.ndarray) -> np.ndarray:
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = 0.5 * cr.sum()
    if abs(a) < 1e-18:
        return P.mean(axis=0)
    return np.array([((x + x1) * cr).sum() / (6 * a), ((y + y1) * cr).sum() / (6 * a)])


def is_simple_polygon(P: np.ndarray) -> bool:
    """True if no two non-adjacent edges properly cross (O(n^2), blocked)."""
    n = len(P)
    a, b = P, np.roll(P, -1, axis=0)

    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    for s in range(0, n, 256):
        i = np.arange(s, min(n, s + 256))[:, None]
        j = np.arange(n)[None, :]
        valid = (j > i + 1) & ~((i == 0) & (j == n - 1))
        o1 = orient(a[i], b[i], a[j]); o2 = orient(a[i], b[i], b[j])
        o3 = orient(a[j], b[j], a[i]); o4 = orient(a[j], b[j], b[i])
        if np.any(valid & (o1 * o2 < 0) & (o3 * o4 < 0)):
            return False
    return True


def _rdp_open(pts: np.ndarray, eps: float) -> np.ndarray:
    n = len(pts)
    keep = np.zeros(n, dtype=bool); keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        seg = pts[j] - pts[i]; L = math.hypot(*seg)
        d = np.hypot(*(pts[i + 1:j] - pts[i]).T) if L < 1e-15 else np.abs(seg[0] * (pts[i + 1:j, 1] - pts[i, 1]) - seg[1] * (pts[i + 1:j, 0] - pts[i, 0])) / L
        k = int(d.argmax())
        if d[k] > eps:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return pts[keep]


def simplify_polygon(P: np.ndarray, eps: float) -> np.ndarray:
    """Douglas-Peucker for a closed polygon (max deviation <= eps)."""
    if len(P) <= 4 or eps <= 0:
        return P
    k = int(np.hypot(*(P - P[0]).T).argmax())
    a = _rdp_open(P[:k + 1], eps)
    b = _rdp_open(np.vstack([P[k:], P[:1]]), eps)
    out = np.vstack([a[:-1], b[:-1]])
    return out if len(out) >= 3 else P


def rotation(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]])


def place(P: np.ndarray, angle_deg: float = 0.0, scale: float = 1.0, origin=(0.0, 0.0), offset=(0.0, 0.0)) -> np.ndarray:
    """Rotate (about `origin`) and scale local coordinates, then translate by `offset`."""
    o = np.asarray(origin, float)
    return ((P - o) * scale) @ rotation(angle_deg).T + o + np.asarray(offset, float)


# ───────────────────────────── parametric shapes ─────────────────────────────
def _arc_segments(r: float, dx: float) -> int:
    tol = 0.05 * dx                                          # 弦高誤差 <= 0.05 格
    if r <= tol:
        return 12
    return int(min(720, max(12, math.ceil(math.pi / math.acos(max(-1.0, 1.0 - tol / r))))))


def box_polygon(width: float, length: float) -> np.ndarray:
    w, l = width / 2.0, length / 2.0
    return np.array([[-w, -l], [w, -l], [w, l], [-w, l]])


def ellipse_polygon(rx: float, ry: float, dx: float) -> np.ndarray:
    n = _arc_segments(max(rx, ry), dx)
    k = math.sqrt((2.0 * math.pi / n) / math.sin(2.0 * math.pi / n))    # 頂點稍微往外放，讓多邊形面積剛好 = π·rx·ry（誤差左右平衡）
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([k * rx * np.cos(t), k * ry * np.sin(t)])


# ───────────────────────────── mask image ─────────────────────────────
def mask_to_polygons(path: str, extent_m: Tuple[float, float], solid_is: str = "dark", threshold: int = 128,
                     simplify_m: float = 0.0, min_area_m2: float = 0.0, upsample: int = 4, extend_border: bool = False) -> List[np.ndarray]:
    """Black/white image -> outlines of the solid regions (outer boundaries AND hole boundaries), stretched to `extent_m` (W, H).
    extend_border=True: solids that touch the image border continue 2 original pixels BEYOND it (use for domain masks, so the
    wall nodes on the domain boundary lie inside the solid instead of 0.06 cell outside it)."""
    try:
        import cv2
    except ImportError as exc:                               # pragma: no cover
        raise GeometryError("遮罩圖需要 opencv（pip install opencv-python）") from exc
    if solid_is not in ("dark", "bright"):
        raise GeometryError("solid_is 必須是 'dark' 或 'bright'")
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise GeometryError(f"讀不到圖片：{path}")
    h, w = img.shape
    binary = ((img < threshold) if solid_is == "dark" else (img >= threshold)).astype(np.uint8) * 255
    if upsample > 1:
        binary = cv2.resize(binary, (w * upsample, h * upsample), interpolation=cv2.INTER_NEAREST)
    pad = 2 * max(upsample, 1) if extend_border else 2
    binary = cv2.copyMakeBorder(binary, pad, pad, pad, pad, cv2.BORDER_REPLICATE if extend_border else cv2.BORDER_CONSTANT, value=0)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    W, H = extent_m
    out = []
    for c in contours:
        pts = c[:, 0, :].astype(float) - pad
        if len(pts) < 3:
            continue
        # contour runs through pixel centres of the up-sampled image -> shift outward by half a (sub)pixel is below 1/8 px; ignored
        xy = np.column_stack([(pts[:, 0] + 0.5) / (w * upsample) * W, H - (pts[:, 1] + 0.5) / (h * upsample) * H])
        if abs(polygon_area(xy)) < max(min_area_m2, 1e-12):
            continue
        xy = simplify_polygon(xy, simplify_m)
        if len(xy) >= 3:
            out.append(xy)
    return out


# ───────────────────────────── SVG ─────────────────────────────
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _parse_transform(s: Optional[str]) -> np.ndarray:
    M = np.eye(3)
    if not s:
        return M
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", s):
        a = [float(v) for v in _NUM.findall(args)]
        T = np.eye(3)
        if name == "translate":
            T[0, 2], T[1, 2] = a[0], (a[1] if len(a) > 1 else 0.0)
        elif name == "scale":
            T[0, 0], T[1, 1] = a[0], (a[1] if len(a) > 1 else a[0])
        elif name == "rotate":
            R = rotation(a[0]); T[:2, :2] = R
            if len(a) == 3:
                T[:2, 2] = np.array([a[1], a[2]]) - R @ np.array([a[1], a[2]])
        elif name == "matrix" and len(a) == 6:
            T = np.array([[a[0], a[2], a[4]], [a[1], a[3], a[5]], [0, 0, 1]])
        elif name == "skewX":
            T[0, 1] = math.tan(math.radians(a[0]))
        elif name == "skewY":
            T[1, 0] = math.tan(math.radians(a[0]))
        else:
            raise GeometryError(f"SVG 不支援的 transform：{name}")
        M = M @ T
    return M


def _bezier(pts: Sequence[np.ndarray], n: int = 16) -> List[np.ndarray]:
    t = np.linspace(0, 1, n + 1)[1:, None]
    p = [np.asarray(q, float) for q in pts]
    if len(p) == 3:
        return list((1 - t) ** 2 * p[0] + 2 * (1 - t) * t * p[1] + t ** 2 * p[2])
    return list((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3])


def _arc(p0, rx, ry, phi_deg, large, sweep, p1, n_per_circle: int = 64) -> List[np.ndarray]:
    if rx == 0 or ry == 0 or np.allclose(p0, p1):
        return [np.asarray(p1, float)]
    phi = math.radians(phi_deg); c, s = math.cos(phi), math.sin(phi)
    dx2, dy2 = (p0[0] - p1[0]) / 2.0, (p0[1] - p1[1]) / 2.0
    x1p, y1p = c * dx2 + s * dy2, -s * dx2 + c * dy2
    rx, ry = abs(rx), abs(ry)
    lam = x1p ** 2 / rx ** 2 + y1p ** 2 / ry ** 2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx ** 2 * ry ** 2 - rx ** 2 * y1p ** 2 - ry ** 2 * x1p ** 2
    den = rx ** 2 * y1p ** 2 + ry ** 2 * x1p ** 2
    co = math.sqrt(max(0.0, num / den)) * (-1 if large == sweep else 1)
    cxp, cyp = co * rx * y1p / ry, -co * ry * x1p / rx
    cx, cy = c * cxp - s * cyp + (p0[0] + p1[0]) / 2.0, s * cxp + c * cyp + (p0[1] + p1[1]) / 2.0
    ang = lambda ux, uy, vx, vy: math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
    th1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dth = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sweep and dth > 0:
        dth -= 2 * math.pi
    elif sweep and dth < 0:
        dth += 2 * math.pi
    n = max(4, int(abs(dth) / (2 * math.pi) * n_per_circle))
    out = []
    for k in range(1, n + 1):
        t = th1 + dth * k / n
        out.append(np.array([cx + rx * math.cos(t) * c - ry * math.sin(t) * s, cy + rx * math.cos(t) * s + ry * math.sin(t) * c]))
    return out


def _parse_path(d: str) -> List[Tuple[np.ndarray, bool]]:
    """SVG path data -> [(points, closed), ...] in user units (y down)."""
    toks = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|" + _NUM.pattern, d)
    i, cmd, cur, start, last_c, last_q = 0, None, np.zeros(2), np.zeros(2), None, None
    subs: List[Tuple[List[np.ndarray], bool]] = []
    pts: List[np.ndarray] = []

    def num():
        nonlocal i
        v = float(toks[i]); i += 1; return v
    while i < len(toks):
        if re.match(r"[A-Za-z]", toks[i]):
            cmd = toks[i]; i += 1
            if cmd in "Zz":
                if pts:
                    subs.append((pts, True)); pts = []
                cur = start.copy(); last_c = last_q = None
                continue
        rel = cmd.islower(); C = cmd.upper()
        if C == "M":
            p = np.array([num(), num()]) + (cur if rel else 0)
            if pts:
                subs.append((pts, False))
            pts = [p]; cur = start = p; cmd = "l" if rel else "L"; last_c = last_q = None
        elif C == "L":
            cur = np.array([num(), num()]) + (cur if rel else 0); pts.append(cur); last_c = last_q = None
        elif C == "H":
            x = num() + (cur[0] if rel else 0); cur = np.array([x, cur[1]]); pts.append(cur); last_c = last_q = None
        elif C == "V":
            y = num() + (cur[1] if rel else 0); cur = np.array([cur[0], y]); pts.append(cur); last_c = last_q = None
        elif C in "CS":
            if C == "C":
                c1 = np.array([num(), num()]) + (cur if rel else 0)
            else:
                c1 = 2 * cur - last_c if last_c is not None else cur.copy()
            c2 = np.array([num(), num()]) + (cur if rel else 0); p = np.array([num(), num()]) + (cur if rel else 0)
            pts += _bezier([cur, c1, c2, p]); cur = p; last_c = c2; last_q = None
        elif C in "QT":
            if C == "Q":
                q1 = np.array([num(), num()]) + (cur if rel else 0)
            else:
                q1 = 2 * cur - last_q if last_q is not None else cur.copy()
            p = np.array([num(), num()]) + (cur if rel else 0)
            pts += _bezier([cur, q1, p]); cur = p; last_q = q1; last_c = None
        elif C == "A":
            rx, ry, phi, large, sweep = num(), num(), num(), num() != 0, num() != 0
            p = np.array([num(), num()]) + (cur if rel else 0)
            pts += _arc(cur, rx, ry, phi, large, sweep, p); cur = p; last_c = last_q = None
    if pts:
        subs.append((pts, False))
    return [(np.array(p), c) for p, c in subs if len(p) >= 3]


def svg_to_polygons(path: str, scale_m_per_unit: float = 1.0, flip_y: bool = True) -> List[np.ndarray]:
    """Closed outlines from rect / circle / ellipse / polygon / polyline / path (lines, beziers, arcs; transforms supported).
    Open paths are closed implicitly.  Stroke width, fill, clip paths, text and <use> are ignored."""
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise GeometryError(f"讀不到或解析不了 SVG：{path}（{exc}）") from exc
    polys: List[np.ndarray] = []

    def tag(e):
        return e.tag.split("}")[-1]

    def add(pts, M):
        P = np.asarray(pts, float)
        Q = (np.column_stack([P, np.ones(len(P))]) @ M.T)[:, :2]
        polys.append(Q)

    def walk(e, M):
        M = M @ _parse_transform(e.get("transform"))
        t = tag(e)
        f = lambda k, d=0.0: float(_NUM.findall(e.get(k, str(d)))[0]) if _NUM.findall(e.get(k, str(d))) else d
        if t == "rect":
            x, y, w, h = f("x"), f("y"), f("width"), f("height"); add([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], M)
        elif t in ("circle", "ellipse"):
            rx = f("r") if t == "circle" else f("rx"); ry = rx if t == "circle" else f("ry")
            n = 96; th = np.linspace(0, 2 * math.pi, n, endpoint=False)
            add(np.column_stack([f("cx") + rx * np.cos(th), f("cy") + ry * np.sin(th)]), M)
        elif t in ("polygon", "polyline"):
            v = [float(q) for q in _NUM.findall(e.get("points", ""))]
            if len(v) >= 6:
                add(np.array(v[: len(v) // 2 * 2]).reshape(-1, 2), M)
        elif t == "path":
            for pts, _closed in _parse_path(e.get("d", "")):
                add(pts, M)
        for ch in e:
            walk(ch, M)
    walk(root, np.eye(3))
    out = []
    for P in polys:
        P = P * scale_m_per_unit
        if flip_y:
            P[:, 1] = -P[:, 1]
        try:
            out.append(as_polygon(P, "SVG 形狀"))
        except GeometryError:
            continue
    return out


# ───────────────────────────── STL slice ─────────────────────────────
def read_stl(path: str) -> np.ndarray:
    """Triangles (n, 3, 3) from an ASCII or binary STL."""
    try:
        data = open(path, "rb").read()
    except OSError as exc:
        raise GeometryError(f"讀不到 STL：{path}") from exc
    if data[:5].lower() == b"solid" and b"facet" in data[:2000] and b"vertex" in data[:5000]:
        v = np.array([[float(q) for q in m] for m in re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)])
        if len(v) == 0 or len(v) % 3:
            raise GeometryError("ASCII STL 的頂點數不是 3 的倍數")
        return v.reshape(-1, 3, 3)
    if len(data) < 84:
        raise GeometryError("不是合法的 STL（太短）")
    n = struct.unpack("<I", data[80:84])[0]
    if len(data) < 84 + 50 * n:
        raise GeometryError("二進位 STL 的長度和三角形數不符")
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    return rec["v"].astype(float)


def stl_slice_polygons(path: str, z: float, unit_m: float = 1.0) -> List[np.ndarray]:
    """Cross-section of a closed STL mesh at height z (in FILE units): loops in metres (file x, y times unit_m)."""
    tri = read_stl(path)
    zs = tri[:, :, 2]
    span = float(zs.max() - zs.min()) or 1.0

    def pairs_at(zc: float):
        d = zs - zc
        per: Dict[int, List[np.ndarray]] = {}
        for a, b in ((0, 1), (1, 2), (2, 0)):
            cross = d[:, a] * d[:, b] < 0
            t = d[cross, a] / (d[cross, a] - d[cross, b])
            pts = tri[cross, a, :2] + t[:, None] * (tri[cross, b, :2] - tri[cross, a, :2])
            for k, q in zip(np.where(cross)[0], pts):
                per.setdefault(int(k), []).append(q)
        return [(v[0], v[1]) for v in per.values() if len(v) == 2]

    eps = 1e-7 * span                                        # 避開剛好落在頂點上的退化情形：先往上偏一點，沒有結果再往下偏
    pairs = pairs_at(z + eps) or pairs_at(z - eps)
    if not pairs:
        raise GeometryError(f"STL 在 z = {z:g} 沒有截面（超出模型的高度範圍 [{zs.min():g}, {zs.max():g}]）")
    key = lambda p: (round(p[0] / (span * 1e-6)), round(p[1] / (span * 1e-6)))
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    pos: Dict[Tuple[int, int], np.ndarray] = {}
    for p, q in pairs:
        kp, kq = key(p), key(q); pos[kp], pos[kq] = p, q
        adj.setdefault(kp, []).append(kq); adj.setdefault(kq, []).append(kp)
    seen, loops, open_chains = set(), [], 0
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [n for n in adj[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]; loop.append(cur); seen.add(cur)
        if len(loop) >= 3 and start in adj[cur]:             # 只收「頭尾相連」的封閉輪廓；斷掉的一串線不能當成牆
            loops.append(np.array([pos[k] for k in loop]) * unit_m)
        else:
            open_chains += 1
    if not loops:
        raise GeometryError("STL 截面連不成封閉的輪廓（網格可能不是封閉的）")
    if open_chains:
        raise GeometryError(f"STL 截面有 {open_chains} 條沒有封閉的線（網格有破洞或不是封閉的），不能當成固體")
    return loops

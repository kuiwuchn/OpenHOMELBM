#!/usr/bin/env python3
"""Datacenter 2D：物理問題（SI 單位）→ 格子參數。

你只需要選兩個數字：一格代表幾公尺 Δx、一步代表幾秒 Δt。
程式算出：LBM 特徵速度 U_LBM、LBM 黏滯係數 ν_LBM（以及格數、機箱格數、Re、τ、Ma …）。

    U_LBM = U_phys · Δt / Δx
    ν_LBM = ν_phys · Δt / Δx²
    節點數 = 長度 / Δx + 1          （牆與入口在最外圈 ghost 節點上，所以「格」= 節點 − 1）
    Re = U_phys · L_ref / ν_phys = U_LBM · L_cells / ν_LBM     （換算前後相同）
    τ = 3ν_LBM + 1/2，Ma = √3 · U_LBM        （U_LBM 是算出來的，所以 Ma 要檢查：Δt 不能選太大）

幾何（選用）：physical.geometry 可以加入任意形狀的固體（box、circle、ellipse、polygon、遮罩圖 mask、svg、stl 截面），
    以及「場地形狀」（domain.solid_regions／domain.mask：把不屬於流體的區域填成固體，例如 L 形房間）。
    也可以完全不用機箱陣列（不寫 physical.servers）。沒有 geometry 時行為和以前完全相同。

邊界（選用）：physical.boundaries 可以把四條邊各自切成多段（牆／inlet／outlet／固定壓力出口／自由滑移牆），
    inlet 可以有時間函數（ramp、smoothstep、sine、square、pulse、table）與擾動；全部用公尺、秒、m/s 寫，
    由本程式換算成格子節點與格子速度。沒有 boundaries 時行為和以前完全相同。

用法：
    python physical_config.py datacenter2d_phys.jsonc -o datacenter2d_from_phys.json
    （-o 產生的 json 是 datacenter2d_control.py 讀得懂的「格子格式」，用 --config 指定即可）
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from typing import Any, Dict, List, Tuple

SQRT3 = math.sqrt(3.0)


class ConfigError(ValueError):
    """輸入不合理（會列出原因）。"""


def load_jsonc(path: str) -> Dict[str, Any]:
    """讀 json，允許 // 行註解（不在字串內）。"""
    txt = open(path, encoding="utf-8").read()
    txt = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*', lambda m: m.group(1) or "", txt)
    return json.loads(txt)


def _need(d: Dict[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise ConfigError(f"{where} 缺少欄位 '{key}'")
    return d[key]


def _pos(x: float, name: str) -> float:
    x = float(x)
    if not x > 0.0:
        raise ConfigError(f"{name} 必須 > 0（目前 {x}）")
    return x


def _cells(value_m: float, dx: float, name: str, warnings: List[str]) -> int:
    c = value_m / dx
    r = int(round(c))
    if abs(c - r) > 1e-6 * max(1.0, abs(c)):
        warnings.append(f"{name} = {value_m} m 不是 Δx 的整數倍（{c:.4f} 格），已四捨五入成 {r} 格（實際 {r * dx:.6g} m）")
    return r


_SHAPE_KEYS = {
    "box": {"center_m", "width_m", "length_m", "angle_deg"},
    "circle": {"center_m", "radius_m"},
    "ellipse": {"center_m", "rx_m", "ry_m", "angle_deg"},
    "polygon": {"vertices_m", "origin_m", "angle_deg"},
    "mask": {"file", "size_m", "center_m", "solid_is", "threshold", "min_area_cells", "angle_deg", "extend_border"},
    "svg": {"file", "scale_m_per_unit", "center_m", "anchor", "angle_deg", "flip_y"},
    "stl": {"file", "slice_z", "unit_m", "center_m", "anchor", "angle_deg"},
}
MAX_SOLIDS = 400


def _gt(where: str):
    try:
        import geometry_tools as gt
    except ImportError as exc:
        raise ConfigError(f"{where}：需要 geometry_tools.py（請放在 physical_config.py 旁邊）") from exc
    return gt


def _vec2(sp: Dict[str, Any], key: str, where: str, default=None):
    v = sp.get(key, default)
    if v is None:
        raise ConfigError(f"{where} 缺少欄位 '{key}'")
    if not (isinstance(v, (list, tuple)) and len(v) == 2):
        raise ConfigError(f"{where}.{key} 必須是 [x, y]（公尺）")
    return [float(v[0]), float(v[1])]


def _shape_polygons(sp: Dict[str, Any], dx: float, base_dir, where: str, simplify_m: float):
    """一個形狀描述 → [多邊形（公尺, N×2）, ...]。檔案類的形狀可能產生多個多邊形。"""
    import os
    import numpy as np
    shape = _need(sp, "shape", where)
    if shape not in _SHAPE_KEYS:
        raise ConfigError(f"{where}.shape = {shape!r} 未知；可用：{', '.join(_SHAPE_KEYS)}")
    _check_keys(sp, _SHAPE_KEYS[shape] | {"shape", "name"}, where)
    gt = _gt(where)
    ang = float(sp.get("angle_deg", 0.0))
    try:
        if shape == "box":
            return [gt.place(gt.box_polygon(_pos(_need(sp, "width_m", where), where + ".width_m"), _pos(_need(sp, "length_m", where), where + ".length_m")), ang, offset=_vec2(sp, "center_m", where))]
        if shape == "circle":
            r = _pos(_need(sp, "radius_m", where), where + ".radius_m")
            return [gt.place(gt.ellipse_polygon(r, r, dx), 0.0, offset=_vec2(sp, "center_m", where))]
        if shape == "ellipse":
            return [gt.place(gt.ellipse_polygon(_pos(_need(sp, "rx_m", where), where + ".rx_m"), _pos(_need(sp, "ry_m", where), where + ".ry_m"), dx), ang, offset=_vec2(sp, "center_m", where))]
        if shape == "polygon":
            P = gt.as_polygon(_need(sp, "vertices_m", where), where + ".vertices_m")
            o = _vec2(sp, "origin_m", where, [0.0, 0.0])
            return [gt.place(P, ang, origin=(0.0, 0.0), offset=o)]
        path = _need(sp, "file", where)
        if not os.path.isabs(path):
            path = os.path.join(base_dir or ".", path)
        if shape == "mask":
            W, H = _vec2(sp, "size_m", where)
            loops = gt.mask_to_polygons(path, (W, H), str(sp.get("solid_is", "dark")), int(sp.get("threshold", 128)), simplify_m,
                                        float(sp.get("min_area_cells", 1.0)) * dx * dx, extend_border=bool(sp.get("extend_border", False)))
            ref = np.array([W / 2.0, H / 2.0])
        else:
            loops = (gt.svg_to_polygons(path, float(sp.get("scale_m_per_unit", 1.0)), bool(sp.get("flip_y", True))) if shape == "svg"
                     else gt.stl_slice_polygons(path, float(_need(sp, "slice_z", where)), float(sp.get("unit_m", 1.0))))
            loops = [gt.simplify_polygon(q, simplify_m) for q in loops]
            anchor = sp.get("anchor", "center")
            if anchor not in ("center", "origin"):
                raise ConfigError(f"{where}.anchor 必須是 'center' 或 'origin'")
            allp = np.vstack(loops)
            ref = (allp.min(0) + allp.max(0)) / 2.0 if anchor == "center" else np.zeros(2)
        if not loops:
            raise ConfigError(f"{where}：沒有找到任何輪廓（檔案是空的、全被過濾掉，或固體的顏色／threshold 設反了？）")
        c = np.array(_vec2(sp, "center_m", where))
        return [(q - ref) @ gt.rotation(ang).T + c for q in loops]
    except gt.GeometryError as exc:
        raise ConfigError(f"{where}：{exc}") from exc


def _resolve_geometry(g: Dict[str, Any], nx: int, ny: int, dx: float, base_dir, warnings: List[str]):
    """physical.geometry → (格子座標的自訂固體 list, 摘要文字列表, 統計)。頂點是「相對於 position 的格數」。"""
    import numpy as np
    gt = _gt("physical.geometry")
    _check_keys(g, {"solids", "domain", "simplify_cells"}, "physical.geometry")
    simplify_m = float(g.get("simplify_cells", 0.25)) * dx
    dom = g.get("domain") or {}
    _check_keys(dom, {"solid_regions", "mask"}, "physical.geometry.domain")
    jobs = [("obstacle", f"physical.geometry.solids[{k}]", sp) for k, sp in enumerate(g.get("solids") or [])]
    jobs += [("region", f"physical.geometry.domain.solid_regions[{k}]", sp) for k, sp in enumerate(dom.get("solid_regions") or [])]
    if dom.get("mask"):
        mk = dict(dom["mask"]); _check_keys(mk, {"file", "solid_is", "threshold", "min_area_cells"}, "physical.geometry.domain.mask")
        jobs.append(("region", "physical.geometry.domain.mask", {"shape": "mask", "size_m": [(nx - 1) * dx, (ny - 1) * dx], "center_m": [(nx - 1) * dx / 2.0, (ny - 1) * dx / 2.0], "extend_border": True, **mk}))
    out: List[Dict[str, Any]] = []
    lines: List[str] = []
    beta_geo = 0.0
    for kind, where, sp in jobs:
        polys = _shape_polygons(sp, dx, base_dir, where, simplify_m)
        for j, P_m in enumerate(polys):
            P = P_m / dx
            name = str(sp.get("name", sp.get("shape"))) + (f"_{j}" if len(polys) > 1 else "")
            A = abs(gt.polygon_area(P))
            simple = len(P) > 1500 or gt.is_simple_polygon(P)
            if simple and A < 0.25:
                raise ConfigError(f"{where}（{name}）：面積只有 {A * dx * dx:.3g} m²（{A:.3g} 格²），小於 1/4 格：Δx 太大，或形狀太小")
            if len(P) > 4000:
                raise ConfigError(f"{where}（{name}）有 {len(P)} 個頂點，太多了（上限 4000）；請調大 geometry.simplify_cells")
            if len(P) > 400:
                warnings.append(f"{where}（{name}）有 {len(P)} 個頂點：每個格子要和附近固體的每條邊做相交測試，會明顯變慢；可以調大 geometry.simplify_cells")
            if not simple:
                warnings.append(f"{where}（{name}）的邊互相交叉（自交多邊形）：求解器會把每條邊都當成牆，請確認形狀是你要的")
            c = gt.polygon_centroid(P)
            if kind == "obstacle":
                lo, hi = P.min(0), P.max(0)
                if hi[0] < 0 or hi[1] < 0 or lo[0] > nx - 1 or lo[1] > ny - 1:
                    raise ConfigError(f"{where}（{name}）完全在計算域外面")
                if lo[0] < 0.5 or lo[1] < 0.5 or hi[0] > nx - 1.5 or hi[1] > ny - 1.5:
                    warnings.append(f"{where}（{name}）超出或貼到計算域邊界（x ∈ [{lo[0]:.1f}, {hi[0]:.1f}]、y ∈ [{lo[1]:.1f}, {hi[1]:.1f}] 格；有效範圍 [1, {nx - 2}] × [1, {ny - 2}]）；要填滿場地請用 domain.solid_regions")
                beta_geo = max(beta_geo, (hi[1] - lo[1]) / (ny - 1))
            out.append({"name": name, "kind": kind, "vertices": np.round(P - c, 6).tolist(), "position": [round(float(c[0]), 6), round(float(c[1]), 6)]})
            lines.append(f"  {kind:8s} {name}（{sp.get('shape')}）：{len(P)} 個頂點，面積 {A * dx * dx:.3g} m²，質心 ({c[0] * dx:.2f}, {c[1] * dx:.2f}) m")
    if len(out) > MAX_SOLIDS:
        raise ConfigError(f"固體太多（{len(out)} > {MAX_SOLIDS}）：遮罩圖或 SVG 的雜點太多？請調大 min_area_cells 或 simplify_cells")
    if len(out) > 64:
        warnings.append(f"自訂固體有 {len(out)} 個：每多一個固體，每一步都要多做一輪相交測試")
    return out, lines, {"n_obstacles": sum(o["kind"] == "obstacle" for o in out), "n_regions": sum(o["kind"] == "region" for o in out), "beta_geo": beta_geo}


EDGE_NAMES = ("left", "top", "right", "bottom")
BOUNDARY_KINDS = ("wall", "inlet", "outlet", "pressure_outlet", "free_slip")
_INWARD = {"left": (1.0, 0.0), "right": (-1.0, 0.0), "bottom": (0.0, 1.0), "top": (0.0, -1.0)}     # 流入計算域的法向
_TANGENT = {"left": (0.0, 1.0), "right": (0.0, 1.0), "bottom": (1.0, 0.0), "top": (1.0, 0.0)}       # 沿邊的方向
_ALLOWED_KEYS = {"wall": {"velocity_mps"}, "inlet": {"speed_mps", "velocity_mps", "time", "perturbation"},
                 "pressure_outlet": {"rho"}, "outlet": set(), "free_slip": set()}
_GAIN_KEYS = {"ramp": {"duration_s"}, "smoothstep": {"duration_s"}, "sine": {"period_s", "amplitude_rel", "phase"},
              "square": {"period_s", "duty", "low_rel"}, "pulse": {"start_s", "end_s", "low_rel"}, "table": {"points"}, "constant": set()}


def _clean(x: float) -> float:
    return float(f"{x:.8g}")


def _check_keys(d: Dict[str, Any], allowed: set, where: str) -> None:
    extra = set(d) - allowed
    if extra:
        raise ConfigError(f"{where} 有未知的欄位 {sorted(extra)}；可用：{sorted(allowed)}")


def _gain_to_lattice(tm: Any, dt: float, where: str):
    """物理時間函數（秒）→ 格子時間函數（步）。constant 回傳 None。"""
    if tm is None:
        return None
    typ = tm.get("type", "constant")
    if typ not in _GAIN_KEYS:
        raise ConfigError(f"{where}.type = {typ!r} 未知；可用：{', '.join(_GAIN_KEYS)}")
    _check_keys(tm, _GAIN_KEYS[typ] | {"type"}, where)
    if typ == "constant":
        return None
    if typ in ("ramp", "smoothstep"):
        return {"type": typ, "steps": _clean(_pos(_need(tm, "duration_s", where), where + ".duration_s") / dt)}
    if typ == "sine":
        return {"type": "sine", "period_steps": _clean(_pos(_need(tm, "period_s", where), where + ".period_s") / dt),
                "amplitude": float(_need(tm, "amplitude_rel", where)), "phase": float(tm.get("phase", 0.0))}
    if typ == "square":
        duty = float(tm.get("duty", 0.5))
        if not 0.0 <= duty <= 1.0:
            raise ConfigError(f"{where}.duty 必須在 0～1（目前 {duty}）")
        return {"type": "square", "period_steps": _clean(_pos(_need(tm, "period_s", where), where + ".period_s") / dt),
                "duty": duty, "low": float(tm.get("low_rel", 0.0))}
    if typ == "pulse":
        t0, t1 = float(_need(tm, "start_s", where)), float(_need(tm, "end_s", where))
        if not 0.0 <= t0 < t1:
            raise ConfigError(f"{where}：必須 0 ≤ start_s < end_s（目前 {t0}、{t1}）")
        return {"type": "pulse", "start_steps": _clean(t0 / dt), "end_steps": _clean(t1 / dt), "low": float(tm.get("low_rel", 0.0))}
    pts = _need(tm, "points", where)                                                    # table
    if not pts or any(len(p) != 2 for p in pts):
        raise ConfigError(f"{where}.points 必須是 [[秒, 增益], ...]")
    ts = [float(p[0]) for p in pts]
    if ts[0] < 0 or any(b <= a for a, b in zip(ts, ts[1:])):
        raise ConfigError(f"{where}.points 的時間必須 ≥ 0 且嚴格遞增")
    return {"type": "table", "points": [[_clean(float(p[0]) / dt), float(p[1])] for p in pts]}


def _gain_peak(g: Any) -> float:
    if not g:
        return 1.0
    return {"sine": 1.0 + abs(g.get("amplitude", 0.0))}.get(g["type"], max([p[1] for p in g["points"]] + [0.0]) if g["type"] == "table" else 1.0)


def _resolve_boundaries(b: Dict[str, Any], nx: int, ny: int, dx: float, dt: float, U_phys: float, warnings: List[str]):
    """physical.boundaries → (格子分段 spec, 摘要文字列表, 最大 inlet 峰值速度（格子）, 是否有 inlet、有固定壓力出口)。"""
    for edge in b:
        if edge not in EDGE_NAMES:
            raise ConfigError(f"physical.boundaries 的邊 {edge!r} 未知；可用：{', '.join(EDGE_NAMES)}")
    spec: Dict[str, List[Dict[str, Any]]] = {}
    lines: List[str] = []
    peak_inlet, has_inlet, has_pout = 0.0, False, False
    scale = dt / dx
    for edge in EDGE_NAMES:
        n = ny if edge in ("left", "right") else nx
        L_edge = (n - 1) * dx
        segs: List[Dict[str, Any]] = []
        for k, sg in enumerate(b.get(edge) or []):
            where = f"physical.boundaries.{edge}[{k}]"
            kind = _need(sg, "kind", where)
            if kind not in BOUNDARY_KINDS:
                raise ConfigError(f"{where}.kind = {kind!r} 未知；可用：{', '.join(BOUNDARY_KINDS)}")
            _check_keys(sg, _ALLOWED_KEYS[kind] | {"kind", "from_m", "to_m"}, where)
            a, c = float(sg.get("from_m", 0.0)), float(sg.get("to_m", L_edge))
            if not (0.0 <= a < c <= L_edge * (1 + 1e-9) + 1e-12):
                raise ConfigError(f"{where}：必須 0 ≤ from_m < to_m ≤ {L_edge:g} m（這條邊的長度）；目前 {a:g}、{c:g}")
            i0, i1 = max(1, math.ceil(a / dx - 1e-9)), min(n - 1, math.ceil(c / dx - 1e-9))
            if i1 <= i0:
                raise ConfigError(f"{where}：[{a:g}, {c:g}) m 之間沒有任何節點（Δx = {dx:g} m）")
            if abs(a / dx - round(a / dx)) > 1e-6 or abs(c / dx - round(c / dx)) > 1e-6:
                warnings.append(f"{where} 的端點不是 Δx 的整數倍：實際使用節點 {i0}～{i1 - 1}（{i0 * dx:g}～{(i1 - 1) * dx:g} m）")
            seg: Dict[str, Any] = {"nodes": [i0, i1], "kind": kind, "value": [0.0, 0.0]}
            note = kind
            if kind == "wall" and "velocity_mps" in sg:
                v = sg["velocity_mps"]; seg["value"] = [_clean(float(v[0]) * scale), _clean(float(v[1]) * scale)]
                note = f"wall（移動牆 {v[0]:g}, {v[1]:g} m/s）"
            elif kind == "pressure_outlet":
                rho = _pos(sg.get("rho", 1.0), where + ".rho"); seg["value"] = [rho, 0.0]; has_pout = True
                note = f"pressure_outlet（ρ = {rho:g}）"
            elif kind == "inlet":
                if "speed_mps" in sg and "velocity_mps" in sg:
                    raise ConfigError(f"{where}：speed_mps（沿法向流入）與 velocity_mps 只能寫一個")
                if "velocity_mps" in sg:
                    vv = [float(sg["velocity_mps"][0]), float(sg["velocity_mps"][1])]
                else:
                    sp = _pos(sg.get("speed_mps", U_phys), where + ".speed_mps"); vv = [sp * _INWARD[edge][0], sp * _INWARD[edge][1]]
                seg["value"] = [_clean(vv[0] * scale), _clean(vv[1] * scale)]
                mag = math.hypot(*seg["value"]); g = _gain_to_lattice(sg.get("time"), dt, where + ".time")
                if g:
                    seg["gain"] = g
                pt = sg.get("perturbation")
                extra = 0.0
                if pt:
                    _check_keys(pt, {"amplitude_rel", "period_s", "phase", "active_s"}, where + ".perturbation")
                    amp = float(_need(pt, "amplitude_rel", where + ".perturbation")) * mag
                    seg["perturbation"] = {"amplitude": [_clean(amp * _TANGENT[edge][0]), _clean(amp * _TANGENT[edge][1])],
                                           "period_steps": _clean(_pos(_need(pt, "period_s", where + ".perturbation"), "period_s") / dt),
                                           "phase": float(pt.get("phase", 0.0))}
                    if "active_s" in pt:
                        seg["perturbation"]["active_steps"] = _clean(_pos(pt["active_s"], "active_s") / dt)
                    extra = amp
                peak_inlet = max(peak_inlet, mag * _gain_peak(g) + extra); has_inlet = True
                note = f"inlet {math.hypot(*vv):g} m/s" + (f"，時間函數 {sg['time'].get('type')}" if g else "") + (f"，擾動 {100 * float(pt['amplitude_rel']):g}%" if pt else "")
            segs.append(seg)
            lines.append(f"  {edge:6s} {i0 * dx:5.2f}～{(i1 - 1) * dx:5.2f} m（節點 {i0}～{i1 - 1}）：{note}")
        segs.sort(key=lambda q: q["nodes"][0])
        for q0, q1 in zip(segs, segs[1:]):
            if q0["nodes"][1] > q1["nodes"][0]:
                raise ConfigError(f"physical.boundaries.{edge}：兩個分段重疊（節點 {q1['nodes'][0]}～{q0['nodes'][1] - 1}）")
        full: List[Dict[str, Any]] = []
        cur = 0
        for q in segs:
            if q["nodes"][0] > cur:
                full.append({"nodes": [cur, q["nodes"][0]], "kind": "wall", "value": [0.0, 0.0]})
            full.append(q); cur = q["nodes"][1]
        if cur < n:
            full.append({"nodes": [cur, n], "kind": "wall", "value": [0.0, 0.0]})
        spec[edge] = full
        if not segs:
            lines.append(f"  {edge:6s} 整條邊：wall（沒有寫就是無滑移牆）")
    return spec, lines, peak_inlet, has_inlet, has_pout


def resolve(cfg: Dict[str, Any], base_dir=None) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """回傳 (格子格式 cfg, 導出量 report, warnings)。base_dir：geometry 裡相對路徑檔案的基準資料夾（預設目前資料夾）。"""
    ph = _need(cfg, "physical", "json")
    nm = _need(cfg, "numerics", "json")
    warnings: List[str] = []

    # ── 輸入 ──
    dom = _need(ph, "domain", "physical")
    Lx = _pos(_need(dom, "length_m", "physical.domain"), "domain.length_m")
    Ly = _pos(_need(dom, "height_m", "physical.domain"), "domain.height_m")
    U_phys = _pos(_need(ph, "U_phys_mps", "physical"), "U_phys_mps")
    nu_phys = _pos(_need(ph, "nu_phys_m2ps", "physical"), "nu_phys_m2ps")
    tb_name = ph.get("bc_top_bottom", "no_slip")
    if tb_name not in ("no_slip", "slip"):
        raise ConfigError("bc_top_bottom 必須是 'no_slip'（牆）或 'slip'（開放邊界，不是 free-slip）")
    tb = 0 if tb_name == "no_slip" else 1
    geo_sec = ph.get("geometry")
    has_geo = bool(geo_sec and ((geo_sec.get("solids") or []) or (geo_sec.get("domain") or {}).get("solid_regions") or (geo_sec.get("domain") or {}).get("mask")))
    sv = ph.get("servers")
    if sv is None:
        if not has_geo:
            raise ConfigError("physical 缺少欄位 'servers'（沒有機箱陣列時，請改寫 physical.geometry）")
        sv = {"n_rows": 0, "n_cols": 0}
    if "U_lbm" in nm:
        raise ConfigError("numerics 不再有 U_lbm：請改寫 dt_s（一步幾秒）；格子速度 U_LBM 由程式算出")
    dx = _pos(_need(nm, "dx_m", "numerics"), "numerics.dx_m")
    dt = _pos(_need(nm, "dt_s", "numerics"), "numerics.dt_s")
    per_frame = int(nm.get("per_frame_steps", 5))
    if "warmup_flow_throughs" in nm:
        raise ConfigError("numerics 的 warmup_flow_throughs 已改名為 transient_flow_throughs（它只是畫面上的「暫態提示」，不是收斂判斷）")
    n_ft = float(nm.get("transient_flow_throughs", 3))

    # ── 單位換算 ──
    U_lbm = U_phys * dt / dx
    nu_lbm = nu_phys * dt / dx ** 2
    tau = 3.0 * nu_lbm + 0.5
    Ma = SQRT3 * U_lbm

    # ── 計算域（節點數 = 格數 + 1）──
    nx = _cells(Lx, dx, "domain.length_m", warnings) + 1
    ny = _cells(Ly, dx, "domain.height_m", warnings) + 1
    H_cells = ny - 1

    # ── 機箱（格）──
    n_rows, n_cols = int(sv.get("n_rows", 0)) if sv.get("n_rows", 0) is not None else 0, int(sv.get("n_cols", 0)) if sv.get("n_cols", 0) is not None else 0
    no_servers = n_rows == 0 or n_cols == 0
    if n_rows < 0 or n_cols < 0 or (no_servers and not has_geo):
        raise ConfigError("n_rows、n_cols 必須 ≥ 1（要完全不用機箱陣列，請把它們設成 0 並寫 physical.geometry）")
    if no_servers:
        n_rows = n_cols = 0
        w = l = sx = sy = x0 = 1
    else:
        w = _cells(_pos(_need(sv, "width_m", "physical.servers"), "width_m"), dx, "servers.width_m", warnings)
        l = _cells(_pos(_need(sv, "length_m", "physical.servers"), "length_m"), dx, "servers.length_m", warnings)
        sx = _cells(float(_need(sv, "spacing_x_m", "physical.servers")), dx, "servers.spacing_x_m", warnings)
        sy = _cells(float(_need(sv, "spacing_y_m", "physical.servers")), dx, "servers.spacing_y_m", warnings)
        x0 = _cells(float(_need(sv, "x_offset_m", "physical.servers")), dx, "servers.x_offset_m", warnings)
        if w < 1 or l < 1:
            raise ConfigError(f"機箱小於 1 格（寬 {w}、長 {l}）：Δx 太大")

        # ── 放得進計算域嗎（流體節點是 1..n-2；排列規則與 DataCenter2DEnv 相同：y 方向以 ny 置中）──
        total_h = n_rows * l + (n_rows - 1) * sy
        y_lo = (ny - total_h) / 2.0
        y_hi = y_lo + total_h
        x_hi = x0 + n_cols * w + (n_cols - 1) * sx
        problems = []
        if x0 < 1:
            problems.append(f"x_offset = {x0} 格 < 1")
        if x_hi > nx - 2:
            problems.append(f"機箱右緣 x = {x_hi} 格 > nx−2 = {nx - 2}")
        if y_lo < 1 or y_hi > ny - 2:
            problems.append(f"機箱陣列 y ∈ [{y_lo:.1f}, {y_hi:.1f}] 超出 [1, {ny - 2}]（總高 {total_h} 格）")
        if problems:
            raise ConfigError("機箱放不進計算域：" + "；".join(problems))

    # ── 自訂幾何（physical.geometry）──
    geo_solids, geo_lines, geo_stats = [], [], {"n_obstacles": 0, "n_regions": 0, "beta_geo": 0.0}
    if geo_sec:
        geo_solids, geo_lines, geo_stats = _resolve_geometry(geo_sec, nx, ny, dx, base_dir, warnings)
        if len(geo_solids) + n_rows * n_cols > MAX_SOLIDS:
            raise ConfigError(f"固體總數（機箱 {n_rows * n_cols} + 自訂 {len(geo_solids)}）超過 {MAX_SOLIDS}")

    # ── 特徵長度與 Re ──
    ref = ph.get("Re_length", "height")
    if no_servers and ref in ("server_length", "server_width"):
        warnings.append(f"沒有機箱陣列，Re 的特徵長度 {ref!r} 改用房高（height）")
        ref = "height"
    if ref == "height":
        L_ref = H_cells * dx
    elif ref == "server_length":
        L_ref = l * dx
    elif ref == "server_width":
        L_ref = w * dx
    else:
        L_ref = _pos(ref, "Re_length")
    L_cells = L_ref / dx
    Re = U_phys * L_ref / nu_phys
    Re_lattice = U_lbm * L_cells / nu_lbm
    if abs(Re - Re_lattice) > 1e-9 * Re:
        raise ConfigError(f"內部不一致：Re（物理）={Re} ≠ Re（格子）={Re_lattice}")

    # ── 阻塞與局部 Mach（連續性的粗估）──
    beta = n_rows * l / H_cells
    if beta >= 1.0:
        raise ConfigError(f"阻塞比 {beta:.2f} ≥ 1：機箱把通道堵死了")
    if geo_stats["beta_geo"] >= 1.0:
        warnings.append("自訂障礙物的包圍盒高度 ≥ 房高：局部 Ma 的估計（縫隙加速）不適用，請看 diagnose_run.py 的實測")
    else:
        beta = max(beta, geo_stats["beta_geo"])
    Ma_gap = SQRT3 * U_lbm / (1.0 - beta)

    # ── 警告（經驗門檻，不是定律）──
    if tau < 0.51:
        warnings.append(f"τ = {tau:.4f} 很接近 0.5，可能不穩（經驗門檻 0.51）。ν_LBM = ν_phys·Δt/Δx²：Δt 變大或 Δx 變小才會提高它；但 Δt 變大會讓 Ma 變大")
    if Ma > 0.1:
        warnings.append(f"Ma = {Ma:.3f} > 0.1，壓縮性誤差（約 ∝ Ma²）會明顯。U_LBM = U_phys·Δt/Δx：把 Δt 調小（Ma = 0.1 時 Δt ≤ {0.1 / SQRT3 * dx / U_phys:.4g} s）")
    if Ma_gap > 0.3:
        warnings.append(f"機箱縫隙的局部 Ma ≈ {Ma_gap:.2f} > 0.3（阻塞比 {beta:.2f}）：把 Δt 調小")
    if tb == 1 and ref == "height":
        warnings.append("上下是開放邊界（slip）時，「房高」不是通道寬度，用它當 Re 的特徵長度意義較弱")

    # ── 擾動、暫態提示 ──
    ip = ph.get("inlet_perturbation")
    inlet = None
    if ip:
        amp_rel = float(_need(ip, "amplitude_rel", "physical.inlet_perturbation"))
        period_s = _pos(_need(ip, "period_s", "physical.inlet_perturbation"), "period_s")
        inlet = {"boundary": "left", "base": [U_lbm, 0.0], "amplitude": [0.0, amp_rel * U_lbm],
                 "period_steps": int(round(period_s / dt)), "phase": float(ip.get("phase", 0.0))}
    t_adv_steps = (nx - 1) / U_lbm
    transient_hint_steps = int(math.ceil(n_ft * t_adv_steps / per_frame))

    # ── 邊界（physical.boundaries，選用）──
    bsec = ph.get("boundaries")
    b_spec, b_lines = None, []
    if bsec:
        b_spec, b_lines, peak_in, has_inlet, has_pout = _resolve_boundaries(bsec, nx, ny, dx, dt, U_phys, warnings)
        if not has_inlet:
            warnings.append("boundaries 裡沒有任何 inlet：模擬沒有流入")
        elif not has_pout:
            warnings.append("有 inlet 但沒有 pressure_outlet：沒有壓力基準，密度會持續漂移（零梯度出口在單一機箱 80000 步約漂 +30%）；建議把出口設成 pressure_outlet")
        if SQRT3 * peak_in > 0.1:
            warnings.append(f"inlet 的峰值速度（含時間函數與擾動）對應 Ma = {SQRT3 * peak_in:.3f} > 0.1：把 Δt 調小，或降低 inlet 速度")
        if ph.get("inlet_perturbation"):
            warnings.append("boundaries 模式：physical.inlet_perturbation 被忽略，請把擾動寫在 inlet 的 perturbation")
        if tb == 1:
            warnings.append("boundaries 模式：bc_top_bottom = 'slip' 被忽略（上下邊由 boundaries 決定；要自由滑移請用 kind = 'free_slip'）")
        iv = ph.get("initial_velocity_mps", [0.0, 0.0])
        flow_init = [_clean(float(iv[0]) * dt / dx), _clean(float(iv[1]) * dt / dx)]
    elif tb == 0:
        warnings.append("右邊是零梯度出口、上下是牆：沒有壓力基準，密度會持續漂移（單一機箱 80000 步約漂 +30%）；要避免請改用 physical.boundaries，把右邊設成 pressure_outlet")

    # ── 格子格式 json ──
    if b_spec is not None:
        flow = {"initial_velocity": flow_init, "viscosity": float(f"{nu_lbm:.8g}"), "bc_type": [0, 0, 0, 0],
                "bc_value": [[0.0, 0.0]] * 4, "boundary_segments": b_spec}
    else:
        flow = {"initial_velocity": [U_lbm, 0.0], "viscosity": float(f"{nu_lbm:.8g}"),
                "bc_type": [0, tb, 1, tb],
                "bc_value": [[U_lbm, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]}
        if inlet:
            flow["inlet_perturbation"] = inlet
    report = {
        "dx_m": dx, "dt_s": dt, "dt_for_Ma_0p1_s": 0.1 / SQRT3 * dx / U_phys, "dx_over_dt_mps": dx / dt, "frame_time_s": per_frame * dt,
        "nx": nx, "ny": ny, "H_cells": H_cells, "domain_m": [Lx, Ly],
        "U_phys_mps": U_phys, "nu_phys_m2ps": nu_phys, "U_lbm": U_lbm, "nu_lbm": nu_lbm,
        "tau": tau, "Ma": Ma, "Re": Re, "Re_length": ref, "L_ref_m": L_ref, "L_ref_cells": L_cells,
        "server_cells": {"width": w, "length": l, "spacing_x": sx, "spacing_y": sy, "x_offset": x0,
                         "n_rows": n_rows, "n_cols": n_cols},
        "server_m": [w * dx, l * dx], "blockage": beta, "Ma_gap_estimate": Ma_gap,
        "t_adv_steps": t_adv_steps, "t_adv_s": t_adv_steps * dt, "transient_hint_env_steps": transient_hint_steps,
        "check_nu_phys_from_lattice": nu_lbm * dx ** 2 / dt, "check_U_phys_from_lattice": U_lbm * dx / dt,
    }
    if b_spec is not None:
        report["boundaries"] = b_lines
    if geo_solids:
        report["geometry"] = geo_lines
    out = {
        "name": str(cfg.get("name", "datacenter_2d")) + "_lattice",
        "env": {"class": cfg.get("env", {}).get("class", "DataCenter2DEnv"),
                "xml_path": cfg.get("env", {}).get("xml_path", "envs/lbm_datacenter/datacenter/datacenter_2d.xml"),
                "server_config": {"n_rows": n_rows, "n_cols": n_cols, "server_width": w, "server_length": l,
                                  "spacing_x": sx, "spacing_y": sy, "x_offset": x0, "bc_top_bottom": tb_name,
                                  **({"custom_solids": geo_solids} if geo_solids else {})}},
        "lbm": {"nx": nx, "ny": ny, "lbm_scale": 0.1, "per_frame_steps": per_frame, "flow": flow},
        "render": cfg.get("render", {}),
        "control": {"transient_hint_steps": transient_hint_steps, "transition_steps": 1},
        "run": cfg.get("run", {}),
        "_derived": report,
    }
    return out, report, warnings


def format_report(r: Dict[str, Any], warnings: List[str]) -> str:
    s = r["server_cells"]
    lines = [
        "── 輸入（物理）────────────────────────────────────────────",
        f"  計算域 {r['domain_m'][0]:g} m × {r['domain_m'][1]:g} m；U_phys = {r['U_phys_mps']:g} m/s；ν_phys = {r['nu_phys_m2ps']:g} m²/s",
        "── 你選的兩個數字 ─────────────────────────────────────────",
        f"  Δx = {r['dx_m']:g} m；Δt = {r['dt_s']:g} s（Δx/Δt = {r['dx_over_dt_mps']:.2f} m/s）",
        "── 導出（格子）────────────────────────────────────────────",
        f"  LBM 特徵速度 U_LBM = {r['U_lbm']:.6g}；LBM 黏滯係數 ν_LBM = {r['nu_lbm']:.6g}",
        f"  nx × ny = {r['nx']} × {r['ny']}（牆之間 {r['H_cells']} 格）；τ = {r['tau']:.4f}；Ma = {r['Ma']:.3f}（Ma = 0.1 的 Δt 上限 = {r['dt_for_Ma_0p1_s']:.4g} s）",
        f"  Re = {r['Re']:.1f}（特徵長度：{r['Re_length']} = {r['L_ref_m']:g} m = {r['L_ref_cells']:g} 格）",
        (f"  機箱 {s['n_rows']} 排 × {s['n_cols']} 列，每個 {s['width']} × {s['length']} 格"
         f"（{r['server_m'][0]:g} m × {r['server_m'][1]:g} m），間距 {s['spacing_x']}／{s['spacing_y']} 格，x_offset = {s['x_offset']} 格"
         if s['n_rows'] and s['n_cols'] else "  沒有機箱陣列（只用 physical.geometry 的形狀）"),
        *(["── 幾何（geometry；頂點相對於質心，單位：格）────────────"] + r["geometry"] if r.get("geometry") else []),
        f"  阻塞比 = {r['blockage']:.2f}；縫隙局部 Ma ≈ {r['Ma_gap_estimate']:.3f}",
        *(["── 邊界（boundaries；沒寫的部分是無滑移牆）──────────────"] + r["boundaries"] if r.get("boundaries") else []),
        "── 時間 ───────────────────────────────────────────────────",
        f"  每幀 {r['frame_time_s'] * 1e3:.3f} ms",
        f"  t_adv = {r['t_adv_steps']:.0f} 步 = {r['t_adv_s']:.2f} s；暫態提示 = {r['transient_hint_env_steps']} env.step（只是提示）",
        "── 自我檢查（由格子參數反推物理量，應等於輸入）────────────",
        f"  ν_phys = {r['check_nu_phys_from_lattice']:.6g}；U_phys = {r['check_U_phys_from_lattice']:.6g}",
    ]
    if warnings:
        lines.append("── 警告 ───────────────────────────────────────────────────")
        lines += [f"  ⚠ {w}" for w in warnings]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("physical_json")
    ap.add_argument("-o", "--output", help="寫出格子格式 json")
    args = ap.parse_args(argv)
    try:
        import os
        out, report, warnings = resolve(load_jsonc(args.physical_json), base_dir=os.path.dirname(os.path.abspath(args.physical_json)))
    except ConfigError as e:
        print(f"[physical_config] 設定有問題：{e}", file=sys.stderr)
        return 2
    print(format_report(report, warnings))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\n已寫出 {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

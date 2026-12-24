"""Boundary segments with time functions (lattice units).  numpy only; no warp import at module level.

spec = {"left": [seg, ...], "top": [...], "right": [...], "bottom": [...]}      (edges not listed keep the legacy edge setting)
seg  = {"nodes": [i0, i1],          # node indices [i0, i1) along the edge (y for left/right, x for top/bottom)
        "kind":  "wall" | "inlet" | "outlet" | "pressure_outlet" | "free_slip",
        "value": [vx, vy],          # wall / inlet: velocity (lattice units);  pressure_outlet: [rho, 0];  others ignored
        "gain":  {"type": ...},     # optional time function multiplying `value` (wall / inlet only)
        "perturbation": {"amplitude": [ax, ay], "period_steps": P, "phase": 0.0, "active_steps": N}}   # optional, additive (inlet only)

kind -> node type used by HomeFlow.set_bc_segments:  wall / inlet -> 0 (Dirichlet velocity), outlet -> 1 (zero gradient),
                                                     pressure_outlet -> 2 (fixed density), free_slip -> 3 (zero normal velocity)

gain types (all times in LBM steps):
  constant                              g = 1
  ramp         {steps}                  g = min(1, s / steps)
  smoothstep   {steps}                  g = 3x^2 - 2x^3, x = min(1, s / steps)
  sine         {period_steps, amplitude, phase}      g = 1 + amplitude * sin(2 pi s / period + phase)
  square       {period_steps, duty, low}             g = 1 during the first duty * period of each period, else low (default 0)
  pulse        {start_steps, end_steps, low}         g = 1 for start <= s < end, else low (default 0)
  table        {points: [[s, g], ...]}               piecewise linear, clamped at both ends
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

EDGES = ("left", "top", "right", "bottom")                      # same order as bc_type / HomeFlow edges 0..3
KIND_CODE = {"wall": 0, "inlet": 0, "outlet": 1, "pressure_outlet": 2, "free_slip": 3}
GAIN_TYPES = ("constant", "ramp", "smoothstep", "sine", "square", "pulse", "table")


class BoundarySpecError(ValueError):
    pass


def _num(cfg: Dict[str, Any], key: str, where: str) -> float:
    if key not in cfg:
        raise BoundarySpecError(f"{where} 缺少欄位 '{key}'")
    return float(cfg[key])


def validate_gain(cfg: Any, where: str = "gain") -> None:
    """Raise BoundarySpecError if the gain config is malformed (None means constant)."""
    if cfg is None:
        return
    typ = cfg.get("type", "constant")
    if typ not in GAIN_TYPES:
        raise BoundarySpecError(f"{where}.type = {typ!r} 未知；可用：{', '.join(GAIN_TYPES)}")
    if typ in ("ramp", "smoothstep"):
        if _num(cfg, "steps", where) < 0:
            raise BoundarySpecError(f"{where}.steps 不能是負的")
    elif typ == "sine":
        if _num(cfg, "period_steps", where) <= 0:
            raise BoundarySpecError(f"{where}.period_steps 必須 > 0")
    elif typ == "square":
        if _num(cfg, "period_steps", where) <= 0:
            raise BoundarySpecError(f"{where}.period_steps 必須 > 0")
        if not 0.0 <= float(cfg.get("duty", 0.5)) <= 1.0:
            raise BoundarySpecError(f"{where}.duty 必須在 0～1")
    elif typ == "pulse":
        if _num(cfg, "end_steps", where) <= _num(cfg, "start_steps", where):
            raise BoundarySpecError(f"{where}.end_steps 必須大於 start_steps")
    elif typ == "table":
        pts = cfg.get("points")
        if not pts or len(pts) < 1 or any(len(p) != 2 for p in pts):
            raise BoundarySpecError(f"{where}.points 必須是 [[step, gain], ...]")
        xs = [float(p[0]) for p in pts]
        if any(b <= a for a, b in zip(xs, xs[1:])):
            raise BoundarySpecError(f"{where}.points 的 step 必須嚴格遞增")


def gain_at(cfg: Any, step: float) -> float:
    """Dimensionless gain at LBM step `step` (>= 0)."""
    if cfg is None:
        return 1.0
    typ = cfg.get("type", "constant")
    s = float(step)
    if typ == "constant":
        return 1.0
    if typ == "ramp":
        n = float(cfg["steps"])
        return 1.0 if n <= 0 else min(1.0, s / n)
    if typ == "smoothstep":
        n = float(cfg["steps"])
        x = 1.0 if n <= 0 else min(1.0, max(0.0, s / n))
        return x * x * (3.0 - 2.0 * x)
    if typ == "sine":
        return 1.0 + float(cfg.get("amplitude", 0.0)) * math.sin(2.0 * math.pi * s / float(cfg["period_steps"]) + float(cfg.get("phase", 0.0)))
    if typ == "square":
        p = float(cfg["period_steps"])
        return 1.0 if (s % p) < float(cfg.get("duty", 0.5)) * p else float(cfg.get("low", 0.0))
    if typ == "pulse":
        return 1.0 if float(cfg["start_steps"]) <= s < float(cfg["end_steps"]) else float(cfg.get("low", 0.0))
    if typ == "table":
        pts = np.asarray(cfg["points"], dtype=float)
        return float(np.interp(s, pts[:, 0], pts[:, 1]))
    raise BoundarySpecError(f"未知的 gain type {typ!r}")


def perturbation_at(cfg: Any, step: float) -> Tuple[float, float]:
    """Additive velocity perturbation (ax, ay) * sin(2 pi s / P + phase); zero after `active_steps` (same rule as the Karman env)."""
    if not cfg:
        return 0.0, 0.0
    act = cfg.get("active_steps")
    if act is not None and step > float(act):
        return 0.0, 0.0
    sig = math.sin(2.0 * math.pi * float(step) / max(1.0, float(cfg["period_steps"])) + float(cfg.get("phase", 0.0)))
    a = cfg.get("amplitude", [0.0, 0.0])
    return float(a[0]) * sig, float(a[1]) * sig


class BoundaryTimeline:
    """Validated per-edge segment lists; computes the node values at a given step and writes them to HomeFlow objects."""

    def __init__(self, spec: Dict[str, Sequence[Dict[str, Any]]], nx: int, ny: int) -> None:
        self.nx, self.ny = int(nx), int(ny)
        self.spec: Dict[str, List[Dict[str, Any]]] = {}
        for edge, segs in (spec or {}).items():
            if edge not in EDGES:
                raise BoundarySpecError(f"未知的邊 {edge!r}；可用：{', '.join(EDGES)}")
            n = self.ny if edge in ("left", "right") else self.nx
            used = np.zeros(n, dtype=bool)
            checked: List[Dict[str, Any]] = []
            for k, sg in enumerate(segs or []):
                where = f"{edge}[{k}]"
                kind = sg.get("kind")
                if kind not in KIND_CODE:
                    raise BoundarySpecError(f"{where}.kind = {kind!r} 未知；可用：{', '.join(KIND_CODE)}")
                i0, i1 = int(sg["nodes"][0]), int(sg["nodes"][1])
                if not (0 <= i0 < i1 <= n):
                    raise BoundarySpecError(f"{where}.nodes = [{i0}, {i1}) 超出該邊的節點範圍 [0, {n})")
                if used[i0:i1].any():
                    raise BoundarySpecError(f"{where} 與同一條邊上的其他分段重疊")
                used[i0:i1] = True
                validate_gain(sg.get("gain"), where + ".gain")
                if sg.get("gain") and kind not in ("wall", "inlet"):
                    raise BoundarySpecError(f"{where}：gain 只能用在 wall／inlet")
                if sg.get("perturbation") and kind != "inlet":
                    raise BoundarySpecError(f"{where}：perturbation 只能用在 inlet")
                checked.append(dict(sg))
            self.spec[edge] = checked
        self._last: Dict[str, Tuple] = {}
        self.time_dependent = any(
            (sg.get("gain") or {}).get("type", "constant") != "constant" or bool(sg.get("perturbation"))
            for segs in self.spec.values() for sg in segs
        )
        self.uses_free_slip = any(sg["kind"] == "free_slip" for segs in self.spec.values() for sg in segs)

    # ── values ──────────────────────────────────────────────────────────────────────────────────
    def values_at(self, edge: str, step: float) -> List[Tuple[int, int, int, Tuple[float, float]]]:
        """[(i0, i1, node_type_code, (vx, vy)), ...] for HomeFlow.set_bc_segments."""
        out = []
        for sg in self.spec.get(edge, []):
            kind = sg["kind"]
            v = sg.get("value", [0.0, 0.0])
            vx, vy = float(v[0]), float(v[1])
            if kind in ("wall", "inlet"):
                g = gain_at(sg.get("gain"), step)
                vx, vy = vx * g, vy * g
                if kind == "inlet":
                    px, py = perturbation_at(sg.get("perturbation"), step)
                    vx, vy = vx + px, vy + py
            elif kind == "pressure_outlet":
                vx, vy = float(v[0]), 0.0
            else:
                vx, vy = 0.0, 0.0
            out.append((int(sg["nodes"][0]), int(sg["nodes"][1]), KIND_CODE[kind], (vx, vy)))
        return out

    # ── write to flows ──────────────────────────────────────────────────────────────────────────
    def apply(self, flows: Sequence[Any], step: float = 0) -> None:
        """Write the node values at `step` into every flow (only edges whose values changed since the last call)."""
        if self.uses_free_slip:
            _require_free_slip_support()
        for edge in self.spec:
            segs = self.values_at(edge, step)
            key = tuple(segs)
            if self._last.get(edge) == key:
                continue
            for f in flows:
                f.set_bc_segments(edge, segs)
            self._last[edge] = key


def _require_free_slip_support() -> None:
    try:
        from .lbm_func import BC_FREE_SLIP_SUPPORTED  # noqa: F401  (defined by apply_E2_patches.py)
    except ImportError as exc:
        raise RuntimeError("使用 free_slip 需要先套用 apply_E2_patches.py（lbm_func.py 還沒有自由滑移邊界）") from exc

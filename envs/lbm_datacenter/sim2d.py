"""Minimal 2D HOME-LBM simulation: fluid + immersed polygons.  Uses no gym / MuJoCo / OpenCV code.
(Importing it through the repo package may still load them: the package __init__.py can import the
environment modules.  The solver core files themselves do not need MuJoCo.)

Lattice units: dx = dt = 1.  Boundary order is [left, top, right, bottom]; bc_type 0 = Dirichlet
(velocity = bc_value), 1 = zero gradient (copies rho AND both velocity components: an OPEN boundary,
not a free-slip wall).  The outermost ring of nodes are ghost nodes: the wall sits ON that ring, so a
channel/cavity bounded by two walls has width (n - 1) lattice units.

Things this facade handles for you (each one bit us while validating the solver):
  * step() of the raw solver only RECORDS a graph on its first call -> we do that call in __init__ and
    check that it advanced nothing, so step(n) advances exactly n steps;
  * Swap_Mom swaps array pointers on the DEVICE-side struct only -> fields() reads through a kernel;
  * boundary values must be final before the first raw step() (the graph keeps the array) -> they are
    set in __init__; change an inlet later with set_boundary_velocity() (in-place write, graph-safe);
  * boundary segments (partial inlet / outlet / wall on one edge) go through bc_segments / set_bc_segments;
  * solids are given in LATTICE CELLS (vertices relative to the centre) - the normalisation that
    configure_solid expects (vertices / nx, scale = 1) is done here.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import warp as wp

from .lbm_core import HomeFlow
from .boundary_spec import BoundaryTimeline
from .lbm_solver import LBM_Solver

SIDES = {"left": 0, "top": 1, "right": 2, "bottom": 3}


def box(width: float, length: float) -> np.ndarray:
    """Rectangle (x width, y length) in lattice cells, centred on the origin."""
    w, l = width / 2.0, length / 2.0
    return np.array([[-w, -l], [w, -l], [w, l], [-w, l]], dtype=np.float32)


def circle(radius: float, n: int = 64) -> np.ndarray:
    """Regular n-gon approximating a circle (radius in lattice cells)."""
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([radius * np.cos(th), radius * np.sin(th)]).astype(np.float32)


@wp.kernel
def _read_state(flows: wp.array(dtype=HomeFlow), rho: wp.array2d(dtype=wp.float32),
                u: wp.array2d(dtype=wp.vec2), s: wp.array2d(dtype=wp.vec3)):
    i, j = wp.tid()
    f = flows[0]
    rho[i, j] = f.rho[i, j]
    u[i, j] = f.u[i, j]
    s[i, j] = wp.vec3(f.Sxx[i, j], f.Syy[i, j], f.Sxy[i, j])


@wp.kernel
def _set_bc_value(flows: wp.array(dtype=HomeFlow), side: int, ux: float, uy: float):
    flows[0].bc_value[side] = wp.vec2(ux, uy)


@wp.kernel
def _set_uniform_flow(flows: wp.array(dtype=HomeFlow), ux: float, uy: float):
    """Uniform equilibrium state: rho = 1, u = (ux, uy), S = u u."""
    x, y = wp.tid()
    flow = flows[0]
    rho = 1.0
    pop = wp.types.vector(length=9, dtype=wp.float32)
    sp = ux * ux + uy * uy
    for i in range(9):
        cu = flow.cx_d2q9[i] * ux + flow.cy_d2q9[i] * uy
        pop[i] = rho * flow.w_d2q9[i] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * sp)
    # 平衡態的二階矩：S = Pi/rho - cs^2*delta = u u（rho = 1）。直接寫成 u u：靜止時是精確的 0；
    # 均勻流時是 (ux^2, uy^2, ux*uy)。（先前照抄環境的 cs2 = pixx 寫法，在 u != 0 時會得到 (0, -ux^2, ...)，是錯的）
    pixx = ux * ux
    piyy = uy * uy
    pixy = ux * uy
    flow.rho[x, y] = rho;       flow.rho_post[x, y] = rho
    flow.u[x, y] = wp.vec2(ux, uy);  flow.u_post[x, y] = wp.vec2(ux, uy)
    flow.Sxx[x, y] = pixx;      flow.Sxx_post[x, y] = pixx
    flow.Syy[x, y] = piyy;      flow.Syy_post[x, y] = piyy
    flow.Sxy[x, y] = pixy;      flow.Sxy_post[x, y] = pixy
    flow.forcex[x, y] = 0.0
    flow.forcey[x, y] = 0.0


@wp.kernel
def _set_field_state(flows: wp.array(dtype=HomeFlow), rho_in: wp.array2d(dtype=wp.float32), u_in: wp.array2d(dtype=wp.vec2)):
    """任意初始場（平衡態）：rho = rho_in、u = u_in、S = u u（和 _set_uniform_flow 同一套寫法）。"""
    x, y = wp.tid()
    flow = flows[0]
    rho = rho_in[x, y]
    u = u_in[x, y]
    ux = u[0]
    uy = u[1]
    flow.rho[x, y] = rho;       flow.rho_post[x, y] = rho
    flow.u[x, y] = u;           flow.u_post[x, y] = u
    flow.Sxx[x, y] = ux * ux;   flow.Sxx_post[x, y] = ux * ux
    flow.Syy[x, y] = uy * uy;   flow.Syy_post[x, y] = uy * uy
    flow.Sxy[x, y] = ux * uy;   flow.Sxy_post[x, y] = ux * uy
    flow.forcex[x, y] = 0.0
    flow.forcey[x, y] = 0.0


class LBM2D:
    """Single-world 2D simulation.

    Args:
        nx, ny:       lattice nodes per direction (ghost ring included).
        viscosity:    kinematic viscosity in lattice units; tau = 3*nu + 1/2 must stay > 1/2.
        bc_type:      4 ints [left, top, right, bottom]; 0 = Dirichlet, 1 = zero gradient.
        bc_value:     4 (ux, uy) pairs; used by Dirichlet sides.
        bc_segments:  optional {side: [segment, ...]} for partial boundaries, see set_bc_segments().
        boundary_segments: optional LATTICE boundary spec with time functions (the `lbm.flow.boundary_segments` block of the
                      generated json), see boundary_spec.py.  Time-dependent specs are updated before every step.
        solids:       iterable of dicts {"vertices": (n,2) cells about the centre, "position": (cx, cy),
                      "angle": radians (optional)}.  Empty -> no obstacle.
        initial_velocity: (ux, uy) uniform start state, default rest.
    """

    def __init__(self, nx: int, ny: int, viscosity: float, *,
                 bc_type: Sequence[int] = (0, 1, 1, 1),
                 bc_value: Optional[Sequence[Tuple[float, float]]] = None,
                 solids: Iterable[Dict] = (),
                 bc_segments: Optional[Dict[str, Sequence[Dict]]] = None,
                 boundary_segments: Optional[Dict[str, Sequence[Dict]]] = None,
                 initial_velocity: Optional[Tuple[float, float]] = None,
                 device=None) -> None:
        solids = list(solids)
        self.nx, self.ny, self.nu = int(nx), int(ny), float(viscosity)
        self.tau = 3.0 * self.nu + 0.5
        if self.tau <= 0.5:
            raise ValueError("viscosity must be > 0")
        wp.init()
        self.solver = LBM_Solver(nx=nx, ny=ny, solid_num=max(len(solids), 1), nworld=1, device=device)
        self.device = self.solver.device
        self.flow = self.solver.flows[0]
        self.flow.vis_shear = self.nu
        if len(bc_type) != 4:
            raise ValueError("bc_type needs 4 entries [left, top, right, bottom]")
        self.flow.bc_type = wp.types.vector(length=4, dtype=wp.int32)(*[int(t) for t in bc_type])
        bv = list(bc_value) if bc_value is not None else [(0.0, 0.0)] * 4
        self.flow.bc_value = wp.array(tuple(wp.vec2(float(a), float(b)) for a, b in bv),
                                      dtype=wp.vec2, device=self.device)
        self.n_solids = len(solids)
        for side, segs in (bc_segments or {}).items():
            self.set_bc_segments(side, segs)
        self._timeline = BoundaryTimeline(boundary_segments, nx, ny) if boundary_segments else None
        if self._timeline is not None:
            self._timeline.apply([self.flow], 0)
        for k, sd in enumerate(solids):
            v = np.asarray(sd["vertices"], dtype=np.float32) / float(nx)   # cells -> normalised
            self.flow.configure_solid(solid_id=k, lines=v, position=tuple(sd["position"]),
                                      angle=float(sd.get("angle", 0.0)), scale=1.0)
        self.solver.flows_wp = wp.array(self.solver.flows, dtype=HomeFlow, device=self.device)
        if initial_velocity is not None:
            wp.launch(_set_uniform_flow, dim=(nx, ny),
                      inputs=[self.solver.flows_wp, float(initial_velocity[0]), float(initial_velocity[1])],
                      device=self.device)
            wp.synchronize()
        self._buf = (wp.zeros((nx, ny), dtype=wp.float32, device=self.device),
                     wp.zeros((nx, ny), dtype=wp.vec2, device=self.device),
                     wp.zeros((nx, ny), dtype=wp.vec3, device=self.device))
        self.steps_done = 0
        self._capture_call()

    # ── the first raw step() only records the graph (CUDA semantics); verify that, do not assume ──
    def _capture_call(self) -> None:
        probe = (1, 1)
        orig = self.flow.rho_post.numpy().copy()
        marked = orig.copy(); marked[probe] = 123.0
        self.flow.rho_post.assign(marked)
        self.solver.step()
        wp.synchronize()
        executed = abs(float(self.flow.rho_post.numpy()[probe]) - 123.0) > 1e-3
        if executed:                 # a backend that runs eagerly: one real step already happened
            self.steps_done = 1
        else:                        # recorded only: undo the marker
            self.flow.rho_post.assign(orig)
        self.first_call_executed = executed

    # ── public API ───────────────────────────────────────────────────────────────────────────────
    def step(self, n: int = 1) -> None:
        tl = getattr(self, "_timeline", None)
        if tl is not None and tl.time_dependent:
            for i in range(int(n)):
                tl.apply([self.flow], self.steps_done + i)      # values for LBM step number steps_done + i
                self.solver.step()
        else:
            for _ in range(int(n)):
                self.solver.step()
        self.steps_done += int(n)

    def fields(self) -> Dict[str, np.ndarray]:
        """Current rho (nx,ny), u (nx,ny,2), S = (Sxx,Syy,Sxy) (nx,ny,3) as numpy copies."""
        wp.launch(_read_state, dim=(self.nx, self.ny), inputs=[self.solver.flows_wp, *self._buf], device=self.device)
        wp.synchronize()
        return {"rho": self._buf[0].numpy().copy(), "u": self._buf[1].numpy().copy(), "S": self._buf[2].numpy().copy()}

    def set_state(self, rho: np.ndarray, u: np.ndarray) -> None:
        """整個場改寫成平衡態（暖啟動）：rho (nx, ny)、u (nx, ny, 2)，都是格子單位。非平衡的二階矩不帶過來（S = u u），開始的幾個鬆弛時間內會自己長出來。"""
        r = wp.array(np.ascontiguousarray(rho, dtype=np.float32), dtype=wp.float32, device=self.device)
        uu = wp.array(np.ascontiguousarray(u, dtype=np.float32), dtype=wp.vec2, device=self.device)
        wp.launch(_set_field_state, dim=(self.nx, self.ny), inputs=[self.solver.flows_wp, r, uu], device=self.device)
        wp.synchronize()

    def vorticity(self) -> np.ndarray:
        u = self.fields()["u"]
        return np.gradient(u[:, :, 1], axis=0) - np.gradient(u[:, :, 0], axis=1)

    def set_bc_segments(self, side: str, segments: Sequence[Dict]) -> None:
        """Partial boundary on ONE edge.  Each segment is a dict:
            {"kind": "wall" | "inlet" | "outlet" | "pressure_outlet" | "free_slip",
             "span": (a, b)      # fractions 0..1 of the edge's INTERIOR nodes (1 .. n-2), measured along +y (left/right) or +x (top/bottom)
             # or "nodes": (i0, i1)   # explicit node indices [i0, i1) along the edge (corner nodes are 0 and n-1)
             "value": (ux, uy)   # inlet velocity (lattice units);  for pressure_outlet: density (default 1.0)}
        wall = no-slip (velocity 0); inlet = Dirichlet velocity; outlet = zero gradient (open);
        pressure_outlet = fixed density (p = rho*cs^2) + zero-gradient velocity.
        Nodes not covered keep the edge default from bc_type / bc_value (use bc_type=0 and value 0 for 'wall elsewhere').
        Corner nodes: keep segments inside 1..n-2 so the corners stay walls.  Safe to call again later (written in place)."""
        n = self.ny if side in ("left", "right") else self.nx
        m = n - 2
        out = []
        for sg in segments:
            kind = sg["kind"]
            if "nodes" in sg:
                i0, i1 = int(sg["nodes"][0]), int(sg["nodes"][1])
            else:
                a, b = sg["span"]
                i0, i1 = 1 + int(round(a * m)), 1 + int(round(b * m))
            if not i1 > i0:
                raise ValueError(f"empty segment on {side}: nodes [{i0}, {i1})")
            val = sg.get("value")
            if kind == "wall":
                out.append((i0, i1, 0, (0.0, 0.0)))
            elif kind == "inlet":
                if val is None: raise ValueError("an inlet segment needs value=(ux, uy)")
                out.append((i0, i1, 0, (float(val[0]), float(val[1]))))
            elif kind == "outlet":
                out.append((i0, i1, 1, (0.0, 0.0)))
            elif kind == "free_slip":
                out.append((i0, i1, 3, (0.0, 0.0)))
            elif kind == "pressure_outlet":
                rho = 1.0 if val is None else float(val if isinstance(val, (int, float)) else val[0])
                out.append((i0, i1, 2, (rho, 0.0)))
            else:
                raise ValueError(f"unknown segment kind {kind!r}")
        self.flow.set_bc_segments(side, out)

    def set_boundary_velocity(self, side: str, ux: float, uy: float = 0.0) -> None:
        """Change a Dirichlet side's velocity while running (in-place; safe after graph capture)."""
        wp.launch(_set_bc_value, dim=1, inputs=[self.solver.flows_wp, SIDES[side], float(ux), float(uy)], device=self.device)

    def set_body_force(self, fx: float, fy: float = 0.0) -> None:
        """Uniform body force density (acceleration for rho~1).  Thermal LBM will write buoyancy into
        force_x / force_y every step instead."""
        self.flow.forcex.fill_(float(fx)); self.flow.forcey.fill_(float(fy))

    @property
    def force_x(self):   # wp.array2d (nx, ny): per-node body force, read by the collision step
        return self.flow.forcex

    @property
    def force_y(self):
        return self.flow.forcey

    def solid_force(self, i: int = 0) -> Tuple[float, float, float]:
        """(Fx, Fy, torque) from the momentum exchange of the LAST step, lattice units."""
        f = self.flow
        return float(f.solid_forcex.numpy()[i]), float(f.solid_forcey.numpy()[i]), float(f.torque.numpy()[i])

    def move_solid(self, i: int, x: float, y: float, angle: Optional[float] = None) -> None:
        """Kinematic move (wall velocity follows from the displacement).  Smoke-tested only."""
        pos = self.flow.solid_position.numpy().copy(); pos[i] = (x, y); self.flow.solid_position.assign(pos)
        if angle is not None:
            a = self.flow.solid_angle.numpy().copy(); a[i] = angle; self.flow.solid_angle.assign(a)

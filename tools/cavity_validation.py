"""Lid-driven cavity benchmark with the bare 2D HOME-LBM solver (no MuJoCo env).

Geometry:  N x N lattice nodes.  The outer ring of nodes are ghost/wall nodes
(ML_WALL, values written by apply_bc each step), so the wall is located ON the
ring and the cavity side is H = N-1 lattice units.  With N = 129 the nodes fall
exactly on the 129x129 grid of Ghia, Ghia & Shin (1982): node index j <-> y = j/128.

    Re = U*H/nu,  nu = U*H/Re,  tau = 3*nu + 1/2

BC order in HomeFlow is [left, top, right, bottom]; all four use type 0 (Dirichlet):
the top boundary moves with (U, 0), the others are 0.
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import warp as wp

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from envs.lbm_datacenter.lbm_core import HomeFlow      # noqa: E402
from envs.lbm_datacenter.lbm_solver import LBM_Solver  # noqa: E402


@wp.kernel
def _copy_current_u(flows: wp.array(dtype=HomeFlow), out: wp.array2d(dtype=wp.vec2)):
    """Read u through the DEVICE-side struct: Swap_Mom swaps pointers only there."""
    i, j = wp.tid()
    out[i, j] = flows[0].u[i, j]


def current_u(solver, out):
    """Return the CURRENT velocity field (N, N, 2).

    Swap_Mom swaps array pointers inside the device-side struct only, so the host
    copy solver.flows[0] keeps pointing at the original arrays and which one holds
    the current field depends on step parity (and on whether the first step() call
    only captures the graph).  Reading through the device struct avoids all that.
    """
    wp.launch(_copy_current_u, dim=out.shape, inputs=[solver.flows_wp, out], device=solver.device)
    wp.synchronize()
    return out.numpy().copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=129, help="nodes per side (wall ring included)")
    ap.add_argument("--re", type=float, default=100.0)
    ap.add_argument("--u", type=float, default=0.1, help="lid speed in lattice units")
    ap.add_argument("--max-steps", type=int, default=200000)
    ap.add_argument("--check-every", type=int, default=2000, help="must be even")
    ap.add_argument("--tol", type=float, default=1e-5, help="stop when relative change < tol (float32 floor is ~3e-6)")
    ap.add_argument("--out", default="lbm_cavity")
    args = ap.parse_args()
    assert args.check_every % 2 == 0

    N, U, Re = args.N, args.u, args.re
    H = N - 1
    nu = U * H / Re
    print(f"N={N}  H={H}  U={U}  Re={Re}  nu={nu:.6f}  tau={3*nu+0.5:.4f}  Ma={np.sqrt(3)*U:.3f}")
    print(f"device: {wp.get_preferred_device()}   convective time H/U = {H/U:.0f} steps")

    wp.init()
    solver = LBM_Solver(nx=N, ny=N, solid_num=1, nworld=1)   # the solid is never configured -> inert
    flow = solver.flows[0]
    flow.vis_shear = float(nu)
    flow.bc_type = wp.types.vector(length=4, dtype=wp.int32)(0, 0, 0, 0)
    flow.bc_value = wp.array(
        (wp.vec2(0.0, 0.0), wp.vec2(float(U), 0.0), wp.vec2(0.0, 0.0), wp.vec2(0.0, 0.0)),
        dtype=wp.vec2, device=solver.device)
    # must be rebuilt BEFORE the first step(): step() captures a graph that keeps this array
    solver.flows_wp = wp.array(solver.flows, dtype=HomeFlow, device=solver.device)

    buf = wp.zeros((N, N), dtype=wp.vec2, device=solver.device)
    prev = current_u(solver, buf)
    t0 = time.time()
    n = 0
    while n < args.max_steps:
        for _ in range(args.check_every):
            solver.step()
        n += args.check_every
        cur = current_u(solver, buf)
        rel = np.linalg.norm(cur - prev) / max(np.linalg.norm(cur), 1e-30)
        el = time.time() - t0
        print(f"step {n:7d}  rel.change/{args.check_every} steps = {rel:.3e}  "
              f"|u|max = {np.linalg.norm(cur, axis=2).max():.4f}  elapsed {el:.0f}s  ({1e3*el/n:.2f} ms/step)", flush=True)
        prev = cur
        if rel < args.tol:
            print("converged")
            break

    u = cur[:, :, 0]; v = cur[:, :, 1]          # indexed [i (x), j (y)]
    j = np.arange(N); c = j / H
    mid = (N - 1) // 2
    if N % 2 == 1:                              # node row/column exactly on x=0.5 / y=0.5
        u_mid, v_mid = u[mid, :], v[:, mid]
    else:
        u_mid = 0.5 * (u[N//2 - 1, :] + u[N//2, :]); v_mid = 0.5 * (v[:, N//2 - 1] + v[:, N//2])
    np.savetxt(f"{args.out}_u_x0.5.csv", np.column_stack([c, u_mid / U]), delimiter=",", header="y_over_H,u", comments="")
    np.savetxt(f"{args.out}_v_y0.5.csv", np.column_stack([c, v_mid / U]), delimiter=",", header="x_over_H,v", comments="")
    print(f"saved {args.out}_u_x0.5.csv / {args.out}_v_y0.5.csv  (velocities divided by U)")


if __name__ == "__main__":
    main()

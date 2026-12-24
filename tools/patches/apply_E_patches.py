"""Partial boundary conditions (E): per-node boundary type along each outer edge.

Edits envs/lbm_datacenter/lbm_core.py and lbm_func.py (or lbm_func_1.py).  LF/CRLF safe, idempotent, writes .bak.
usage: python apply_E_patches.py [path/to/envs/lbm_datacenter]
Backward compatible: nodes without a per-node setting (-1, the default) behave exactly as before.
"""
import pathlib, shutil, sys

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "envs/lbm_datacenter")

# ───────── lbm_core.py ─────────
CORE_A_OLD = "    bc_value : wp.array1d(dtype=wp.vec2)\n"
CORE_A_NEW = CORE_A_OLD + (
    "    # per-node boundary setting along each outer edge [left, top, right, bottom]; shape (4, max(nx, ny))\n"
    "    bc_node_type : wp.array2d(dtype=wp.int32)    # -1: use the edge default (bc_type / bc_value); 0: Dirichlet velocity; 1: zero gradient (open); 2: pressure outlet\n"
    "    bc_node_value : wp.array2d(dtype=wp.vec2)    # type 0: velocity (ux, uy); type 2: density in .x\n")
CORE_B_OLD = ("                                        wp.vec2(0., 0.), # bottom\n"
              "                                        ), dtype=wp.vec2)\n")
CORE_B_NEW = CORE_B_OLD + (
    "        self.bc_node_type = wp.full((4, max(nx, ny)), -1, dtype=wp.int32)\n"
    "        self.bc_node_value = wp.zeros((4, max(nx, ny)), dtype=wp.vec2)\n")
CORE_C_OLD = "    def configure_solid(\n"
CORE_C_NEW = '''    def set_bc_segments(self, edge, segments):
        """Per-node boundary conditions along ONE outer edge (partial inlet / outlet / wall).

        edge: 0/'left', 1/'top', 2/'right', 3/'bottom'   (same order as bc_type)
        segments: list of (start, end, kind, value); [start, end) are node indices along the edge
                  (y for left/right edges, x for top/bottom edges; the two corner nodes are 0 and n-1).
        kind: 0/'dirichlet' -> velocity = value (wall: (0,0); inlet: (ux,uy))
              1/'neumann'   -> zero gradient (open outlet)
              2/'pressure'  -> density = value[0] (fixed pressure p = rho*cs^2), zero-gradient velocity
        Nodes not covered by any segment keep the edge default (bc_type / bc_value).  segments=[] clears the edge.
        Safe to call before the first solver.step() and also later (the arrays are written in place).
        """
        import numpy as np
        names = {"left": 0, "top": 1, "right": 2, "bottom": 3}
        kinds = {"dirichlet": 0, "neumann": 1, "pressure": 2}
        e = names[edge] if isinstance(edge, str) else int(edge)
        t = np.array(self.bc_node_type.numpy(), copy=True)
        v = np.array(self.bc_node_value.numpy(), copy=True)
        t[e, :] = -1
        v[e, :, :] = 0.0
        n = self.ny if e in (0, 2) else self.nx
        for (a, b, kind, val) in segments:
            k = kinds[kind] if isinstance(kind, str) else int(kind)
            a = max(int(a), 0)
            b = min(int(b), n)
            if isinstance(val, (int, float)):
                val = (float(val), 0.0)
            t[e, a:b] = k
            v[e, a:b, 0] = float(val[0])
            v[e, a:b, 1] = float(val[1])
        self.bc_node_type.assign(t)
        self.bc_node_value.assign(v)

''' + CORE_C_OLD

# ───────── lbm_func.py ─────────
FUNC_OLD = (
"    if outer == 1:  # handle outer boundary\n"
"        if flow.bc_type[dr] == 0:\n"
"            flow.u_post[ibc, jbc][0] = flow.bc_value[dr][0]\n"
"            flow.u_post[ibc, jbc][1] = flow.bc_value[dr][1]\n"
"        elif flow.bc_type[dr] == 1:\n"
"            flow.u_post[ibc, jbc][0] = flow.u_post[inb, jnb][0]\n"
"            flow.u_post[ibc, jbc][1] = flow.u_post[inb, jnb][1]\n"
"    flow.rho_post[ibc, jbc] = flow.rho_post[inb, jnb]\n")
FUNC_NEW = (
"    # position of this node along its edge (y for left/right, x for top/bottom)\n"
"    k = jbc\n"
"    if dr == 1 or dr == 3:\n"
"        k = ibc\n"
"    nt = wp.int32(-1)  # per-node boundary type; -1 = use the edge default (bc_type / bc_value), exactly as before\n"
"    if outer == 1:  # handle outer boundary\n"
"        nt = flow.bc_node_type[dr, k]\n"
"        if nt < 0:\n"
"            if flow.bc_type[dr] == 0:\n"
"                flow.u_post[ibc, jbc][0] = flow.bc_value[dr][0]\n"
"                flow.u_post[ibc, jbc][1] = flow.bc_value[dr][1]\n"
"            elif flow.bc_type[dr] == 1:\n"
"                flow.u_post[ibc, jbc][0] = flow.u_post[inb, jnb][0]\n"
"                flow.u_post[ibc, jbc][1] = flow.u_post[inb, jnb][1]\n"
"        elif nt == 0:  # Dirichlet velocity (wall or inlet)\n"
"            flow.u_post[ibc, jbc][0] = flow.bc_node_value[dr, k][0]\n"
"            flow.u_post[ibc, jbc][1] = flow.bc_node_value[dr, k][1]\n"
"        else:  # 1: zero gradient (open outlet); 2: pressure outlet (zero-gradient velocity, fixed density)\n"
"            flow.u_post[ibc, jbc][0] = flow.u_post[inb, jnb][0]\n"
"            flow.u_post[ibc, jbc][1] = flow.u_post[inb, jnb][1]\n"
"    if nt == 2:\n"
"        flow.rho_post[ibc, jbc] = flow.bc_node_value[dr, k][0]\n"
"    else:\n"
"        flow.rho_post[ibc, jbc] = flow.rho_post[inb, jnb]\n")


def edit(p, fn):
    raw = p.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    txt = raw.replace("\r\n", "\n")
    new, status = fn(txt)
    if status == "applied":
        shutil.copy(p, str(p) + ".bak")
        p.write_bytes((new.replace("\n", "\r\n") if crlf else new).encode("utf-8"))
    print(f"{p.name}: {status}  ({'CRLF' if crlf else 'LF'})")
    return status


def core(t):
    if "bc_node_type" in t: return t, "already applied"
    for old in (CORE_A_OLD, CORE_B_OLD, CORE_C_OLD):
        if t.count(old) != 1: return t, "NOT FOUND - edit by hand (anchor missing or not unique)"
    t = t.replace(CORE_A_OLD, CORE_A_NEW, 1).replace(CORE_B_OLD, CORE_B_NEW, 1).replace(CORE_C_OLD, CORE_C_NEW, 1)
    return t, "applied"


def func(t):
    if "bc_node_type" in t: return t, "already applied"
    if t.count(FUNC_OLD) != 1: return t, "NOT FOUND - edit by hand (apply_bc_core differs from the expected text)"
    return t.replace(FUNC_OLD, FUNC_NEW, 1), "applied"


ok = edit(d / "lbm_core.py", core)
fn = d / "lbm_func.py"
if not fn.exists(): fn = d / "lbm_func_1.py"
ok2 = edit(fn, func)
sys.exit(0 if (ok in ("applied", "already applied") and ok2 in ("applied", "already applied")) else 1)

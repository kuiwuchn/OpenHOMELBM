"""Apply the two small D edits to envs/lbm_datacenter/{lbm_core,lbm_solver}.py (LF or CRLF files, idempotent, makes .bak).
usage: python apply_D_patches.py [path/to/envs/lbm_datacenter]
"""
import pathlib, shutil, sys

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "envs/lbm_datacenter")

CORE_OLD = "        max_radius = (max_dist + math.sqrt(2.0))**2\n"
CORE_NEW = ("        # max_dist is in un-scaled vertex units, get_cutcell multiplies the radius by (solid_scale*nx).\n"
            "        # Express the sqrt(2) margin in LATTICE cells so culling actually works for normalised vertices.\n"
            "        scale_cells = float(scale) * float(self.nx)\n"
            "        max_radius = (max_dist + math.sqrt(2.0) / scale_cells)**2\n")
SOLV_IMPORT = "from .mujoco_to_lbm import extract_lbm_polygon_from_mujoco\n"
SOLV_CALL_OLD = "        polygon_info = extract_lbm_polygon_from_mujoco(\n"
SOLV_CALL_NEW = ("        # lazy import: the solver core must not require MuJoCo unless this MuJoCo path is used\n"
                 "        from .mujoco_to_lbm import extract_lbm_polygon_from_mujoco\n" + SOLV_CALL_OLD)


def edit(name, fn):
    p = d / name
    raw = p.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    txt = raw.replace("\r\n", "\n")
    new, status = fn(txt)
    if status == "applied":
        shutil.copy(p, str(p) + ".bak")
        p.write_bytes((new.replace("\n", "\r\n") if crlf else new).encode("utf-8"))
    print(f"{name}: {status}  ({'CRLF' if crlf else 'LF'})")


def core(t):
    if "scale_cells" in t: return t, "already applied"
    if CORE_OLD not in t: return t, "NOT FOUND - edit by hand (see notes)"
    return t.replace(CORE_OLD, CORE_NEW), "applied"


def solver(t):
    if "lazy import" in t: return t, "already applied"
    if SOLV_IMPORT not in t or SOLV_CALL_OLD not in t: return t, "NOT FOUND - edit by hand (see notes)"
    t = t.replace(SOLV_IMPORT, "", 1)
    return t.replace(SOLV_CALL_OLD, SOLV_CALL_NEW, 1), "applied"


edit("lbm_core.py", core)
edit("lbm_solver.py", solver)

"""E2: free-slip (specular) wall for the outer frame = per-node boundary type 3.   Run AFTER apply_E_patches.py.

Edits envs/lbm_datacenter/lbm_func.py (or lbm_func_1.py) and lbm_core.py.  LF/CRLF safe, idempotent, writes .bak.
usage: python apply_E2_patches.py [path/to/envs/lbm_datacenter]

Type 3 (free_slip): normal velocity = 0, tangential velocity copied from the inner neighbour, density copied.
(left/right edges: normal = x;  top/bottom edges: normal = y.)  Types 0, 1, 2 and the legacy per-edge behaviour are unchanged.
"""
import pathlib, shutil, sys

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "envs/lbm_datacenter")

FUNC_A_OLD = "ML_INVALID = wp.constant(wp.int32(6))\n"
FUNC_A_NEW = FUNC_A_OLD + "BC_FREE_SLIP_SUPPORTED = True   # boundary_spec.py checks for this name before using kind 'free_slip'\n"
FUNC_B_OLD = (
    "        else:  # 1: zero gradient (open outlet); 2: pressure outlet (zero-gradient velocity, fixed density)\n"
    "            flow.u_post[ibc, jbc][0] = flow.u_post[inb, jnb][0]\n"
    "            flow.u_post[ibc, jbc][1] = flow.u_post[inb, jnb][1]\n")
FUNC_B_NEW = (
    "        elif nt == 3:  # free-slip wall: zero normal velocity, tangential velocity copied from the inner neighbour\n"
    "            if dr == 0 or dr == 2:  # left / right edge: normal = x\n"
    "                flow.u_post[ibc, jbc][0] = 0.0\n"
    "                flow.u_post[ibc, jbc][1] = flow.u_post[inb, jnb][1]\n"
    "            else:  # top / bottom edge: normal = y\n"
    "                flow.u_post[ibc, jbc][0] = flow.u_post[inb, jnb][0]\n"
    "                flow.u_post[ibc, jbc][1] = 0.0\n" + FUNC_B_OLD)

CORE_A_OLD = "        kinds = {\"dirichlet\": 0, \"neumann\": 1, \"pressure\": 2}\n"
CORE_A_NEW = "        kinds = {\"dirichlet\": 0, \"neumann\": 1, \"pressure\": 2, \"free_slip\": 3}\n"
CORE_B_OLD = "              2/'pressure'  -> density = value[0] (fixed pressure p = rho*cs^2), zero-gradient velocity\n"
CORE_B_NEW = CORE_B_OLD + "              3/'free_slip' -> zero normal velocity, tangential velocity copied from the neighbour (free-slip wall)\n"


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


def func(t):
    if "BC_FREE_SLIP_SUPPORTED" in t: return t, "already applied"
    if "bc_node_type" not in t: return t, "NOT FOUND - apply_E_patches.py must be applied first"
    for old in (FUNC_A_OLD, FUNC_B_OLD):
        if t.count(old) != 1: return t, "NOT FOUND - edit by hand (anchor missing or not unique)"
    return t.replace(FUNC_A_OLD, FUNC_A_NEW, 1).replace(FUNC_B_OLD, FUNC_B_NEW, 1), "applied"


def core(t):
    if '"free_slip": 3' in t: return t, "already applied"
    if "bc_node_type" not in t: return t, "NOT FOUND - apply_E_patches.py must be applied first"
    for old in (CORE_A_OLD, CORE_B_OLD):
        if t.count(old) != 1: return t, "NOT FOUND - edit by hand (anchor missing or not unique)"
    return t.replace(CORE_A_OLD, CORE_A_NEW, 1).replace(CORE_B_OLD, CORE_B_NEW, 1), "applied"


fn = d / "lbm_func.py"
if not fn.exists(): fn = d / "lbm_func_1.py"
ok1 = edit(fn, func)
ok2 = edit(d / "lbm_core.py", core)
sys.exit(0 if (ok1 in ("applied", "already applied") and ok2 in ("applied", "already applied")) else 1)

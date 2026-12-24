"""Hook boundary_spec.BoundaryTimeline into the environment (used by DataCenter2DEnv through the Karman env module).

Edits envs/lbm_datacenter/karman/karman_lbm_env.py :
  (1) apply_lbm_flow_config        -> after reset, build the timeline from flow_config["boundary_segments"] and write t = 0 values
  (2) apply_lbm_runtime_flow_config -> every LBM sub-step, write the time-dependent values for the current step
  (3) optional  --fix-initial-S     -> uniform-flow initial state: S = u u  (the original kernel gives (0, -ux^2, ...) when u != 0)
Without a "boundary_segments" block in the json nothing changes (the hooks do nothing).   LF/CRLF safe, idempotent, writes .bak.
Needs: envs/lbm_datacenter/boundary_spec.py (copy it first), and apply_E_patches.py (+ apply_E2_patches.py for free_slip).
usage: python apply_boundary_env_patch.py [path/to/envs/lbm_datacenter] [--fix-initial-S]
"""
import pathlib, shutil, sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
fix_s = "--fix-initial-S" in sys.argv
d = pathlib.Path(args[0] if args else "envs/lbm_datacenter")

H1_OLD = ('    env.solver.flows_wp = wp.array(\n'
          '        env.solver.flows, dtype=HomeFlow, device=env.solver.device\n'
          '    )\n'
          '    if "initial_velocity" in flow_config:\n')
H1_NEW = ('    # per-node boundary segments (+ time functions): see boundary_spec.py\n'
          '    env._boundary_timeline = None\n'
          '    if flow_config.get("boundary_segments"):\n'
          '        from ..boundary_spec import BoundaryTimeline\n'
          '\n'
          '        env._boundary_timeline = BoundaryTimeline(flow_config["boundary_segments"], env.nx, env.ny)\n'
          '        env._boundary_timeline.apply(env.solver.flows, 0)\n') + H1_OLD

H2_OLD = '    perturbation = flow_config.get("inlet_perturbation") or flow_config.get(\n'
H2_NEW = ('    timeline = getattr(env, "_boundary_timeline", None)\n'
          '    if timeline is not None and timeline.time_dependent:\n'
          '        timeline.apply(env.solver.flows, step)\n') + H2_OLD

H3_OLD = ('    cs2_local = pixx\n'
          '    pixx = pixx * inv_rho - cs2_local\n'
          '    piyy = piyy * inv_rho - cs2_local\n'
          '    pixy = pixy * inv_rho\n')
H3_NEW = ('    # S = Pi/rho - cs^2*delta = u u for the equilibrium state; written directly so it is also right for u != 0\n'
          '    pixx = ux * ux\n'
          '    piyy = uy * uy\n'
          '    pixy = ux * uy\n')


def edit(p, fn):
    raw = p.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    txt = raw.replace("\r\n", "\n")
    new, status = fn(txt)
    if status.startswith("applied"):
        shutil.copy(p, str(p) + ".bak")
        p.write_bytes((new.replace("\n", "\r\n") if crlf else new).encode("utf-8"))
    print(f"{p.name}: {status}  ({'CRLF' if crlf else 'LF'})")
    return status


def patch(t):
    done = []
    if "_boundary_timeline = None" in t:
        done.append("hooks already applied")
    else:
        for old in (H1_OLD, H2_OLD):
            if t.count(old) != 1:
                return t, "NOT FOUND - edit by hand (anchor missing or not unique)"
        t = t.replace(H1_OLD, H1_NEW, 1).replace(H2_OLD, H2_NEW, 1)
        done.append("hooks applied")
    if fix_s:
        if "pixx = ux * ux" in t:
            done.append("initial-S fix already applied")
        elif t.count(H3_OLD) != 1:
            return t, "NOT FOUND - initial-S anchor missing or not unique (hooks were NOT written either)"
        else:
            t = t.replace(H3_OLD, H3_NEW, 1)
            done.append("initial-S fix applied")
    changed = any(x.endswith("applied") and "already" not in x for x in done)
    return t, ("applied: " if changed else "already applied: ") + ", ".join(done)


f = d / "karman" / "karman_lbm_env.py"
if not (d / "boundary_spec.py").exists():
    print("WARNING: envs/lbm_datacenter/boundary_spec.py not found - copy it there before running the environment")
st = edit(f, patch)
sys.exit(0 if st.startswith(("applied", "already applied")) else 1)

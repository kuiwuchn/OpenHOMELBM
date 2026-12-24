"""Custom solids (physical.geometry) for DataCenter2DEnv.

Edits envs/lbm_datacenter/datacenter/datacenter_lbm_env.py :
  * reads server_config["custom_solids"]  (list of {"vertices": [[x, y], ...] in cells relative to "position", "position": [cx, cy]})
  * solid count = servers + custom solids (placeholders, LBM_Solver size, configure_solid, buffers, zero-velocity loop)
Without "custom_solids" in the json nothing changes.   LF/CRLF safe, idempotent, writes .bak.
usage: python apply_geometry_env_patch.py [path/to/envs/lbm_datacenter]
"""
import pathlib, shutil, sys

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "envs/lbm_datacenter")

EDITS = []   # (old, new)

EDITS.append((
    '        self.bc_top_bottom = sc.get("bc_top_bottom",     "no_slip")\n',
    '        self.bc_top_bottom = sc.get("bc_top_bottom",     "no_slip")\n'
    '        # 自訂固體（physical.geometry 產生）：頂點是「相對於 position 的格數」\n'
    '        self.custom_solids = list(sc.get("custom_solids", []))\n'))
EDITS.append((
    '        solid_config = [\n            {\n                "solid_id":          i,\n',
    '        positions   = list(positions) + [tuple(cs["position"]) for cs in self.custom_solids]\n'
    '        solid_config = [\n            {\n                "solid_id":          i,\n'))
EDITS.append((
    '            for i in range(n_servers)\n        ]\n',
    '            for i in range(n_servers + len(self.custom_solids))\n        ]\n'))
EDITS.append((
    '    @property\n    def n_servers(self) -> int:\n        return self.n_rows * self.n_cols\n',
    '    @property\n    def n_servers(self) -> int:\n        return self.n_rows * self.n_cols\n\n'
    '    @property\n    def n_solids(self) -> int:\n        """機箱 + 自訂形狀的固體總數。"""\n        return self.n_rows * self.n_cols + len(self.custom_solids)\n'))
EDITS.append((
    '        self.solid_num = self.n_servers\n        self.solver = LBM_Solver(\n            nx=self.nx, ny=self.ny,\n            solid_num=self.n_servers, nworld=self.nworld,\n        )\n',
    '        if self.n_solids == 0:\n            raise ValueError("沒有任何固體：n_rows × n_cols = 0 而且沒有 custom_solids")\n'
    '        self.solid_num = self.n_solids\n        self.solver = LBM_Solver(\n            nx=self.nx, ny=self.ny,\n            solid_num=self.n_solids, nworld=self.nworld,\n        )\n'))
EDITS.append((
    '        self.solid_ids_list = list(range(self.n_servers))\n        self.solver.finalize_mappings(self.solid_ids_list)\n',
    '        # 自訂形狀：頂點（格）除以 nx 歸一化，scale=1；編號接在機箱後面\n'
    '        all_positions = list(positions)\n'
    '        for k, cs in enumerate(self.custom_solids):\n'
    '            sid = self.n_servers + k\n'
    '            verts = np.asarray(cs["vertices"], dtype=np.float32) / float(self.nx)\n'
    '            pos = (float(cs["position"][0]), float(cs["position"][1]))\n'
    '            for flow in self.solver.flows:\n'
    '                flow.configure_solid(solid_id=sid, lines=verts, position=pos, angle=0.0, scale=1.0)\n'
    '            self.solver.mujoco_mappings[sid] = {\n'
    "                'mujoco_origin': np.array(pos, dtype=np.float32),\n"
    "                'lbm_origin':    np.array(pos, dtype=np.float32),\n"
    "                'scale':         1.0,\n"
    '            }\n'
    '            all_positions.append(pos)\n'
    '        positions = all_positions\n\n'
    '        self.solid_ids_list = list(range(self.n_solids))\n        self.solver.finalize_mappings(self.solid_ids_list)\n'))
EDITS.append(('        initial_angles    = np.zeros(self.n_servers, dtype=np.float32)\n', '        initial_angles    = np.zeros(self.n_solids, dtype=np.float32)\n'))
EDITS.append(('        self.body_ids_list  = [0] * self.n_servers\n', '        self.body_ids_list  = [0] * self.n_solids\n'))
EDITS.append(('        self.positions_buffer   = wp.zeros((self.nworld, self.n_servers, 3), dtype=wp.float32)\n',
              '        self.positions_buffer   = wp.zeros((self.nworld, self.n_solids, 3), dtype=wp.float32)\n'))
EDITS.append(('        self.quaternions_buffer = wp.zeros((self.nworld, self.n_servers, 4), dtype=wp.float32)\n',
              '        self.quaternions_buffer = wp.zeros((self.nworld, self.n_solids, 4), dtype=wp.float32)\n'))
EDITS.append(('            for solid_id in range(self.n_servers):\n', '            for solid_id in range(self.n_solids):\n'))


def patch(t):
    if "custom_solids" in t:
        return t, "already applied"
    for old, _ in EDITS:
        if t.count(old) != 1:
            return t, f"NOT FOUND - edit by hand (anchor missing or not unique): {old.strip().splitlines()[0][:70]}"
    for old, new in EDITS:
        t = t.replace(old, new, 1)
    return t, "applied"


p = d / "datacenter" / "datacenter_lbm_env.py"
raw = p.read_bytes().decode("utf-8")
crlf = "\r\n" in raw
new, status = patch(raw.replace("\r\n", "\n"))
if status == "applied":
    shutil.copy(p, str(p) + ".bak")
    p.write_bytes((new.replace("\n", "\r\n") if crlf else new).encode("utf-8"))
print(f"{p.name}: {status}  ({'CRLF' if crlf else 'LF'})")
sys.exit(0 if status in ("applied", "already applied") else 1)

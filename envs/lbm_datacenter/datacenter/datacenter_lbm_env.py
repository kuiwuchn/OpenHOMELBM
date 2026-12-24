"""Data Center 2-D Isothermal Cooling Environment.

繼承自 LBMFluidEnv，固體採 prescribed motion（速度為零）。
支援 n_rows × n_cols 的二維機箱排列，可在暫停後動態重設。

放置路徑：envs/lbm_datacenter/datacenter/datacenter_lbm_env.py
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import warp as wp

from ..lbm_core import HomeFlow
from ..lbm_fluid_env import LBMFluidEnv
from ..karman.karman_lbm_env import (
    apply_lbm_flow_config,
    apply_lbm_runtime_flow_config,
    advance_prescribed_solid_motion_kernel,
)


# ─────────────────────────────────────────────────────────────────
# 輔助函式：計算所有機箱的中心位置
# ─────────────────────────────────────────────────────────────────

def _compute_server_positions(
    nx: int,
    ny: int,
    n_rows: int,
    n_cols: int,
    server_width: int,
    server_length: int,
    spacing_x: int,
    spacing_y: int,
    x_offset: int,
) -> List[Tuple[float, float]]:
    """計算每個機箱的中心位置（LBM 格子座標）。

    排列方式：
        x 方向（流動方向）排 n_cols 列
        y 方向（垂直流動）排 n_rows 排
        整體 y 方向置中對齊計算域

    Returns:
        [(cx, cy), ...] 共 n_rows × n_cols 個位置，
        順序為 row-major（先 y 再 x）
    """
    # 整體排列的 y 方向總高度
    total_height = n_rows * server_length + (n_rows - 1) * spacing_y
    # 整體置中的起始 y（第一排的中心）
    y_start = (ny - total_height) / 2.0 + server_length / 2.0

    positions = []
    for row in range(n_rows):
        cy = y_start + row * (server_length + spacing_y)
        for col in range(n_cols):
            cx = x_offset + server_width / 2.0 + col * (server_width + spacing_x)
            positions.append((cx, cy))
    return positions


# ─────────────────────────────────────────────────────────────────
# 環境主體
# ─────────────────────────────────────────────────────────────────

class DataCenter2DEnv(LBMFluidEnv):
    """2D 資料中心冷卻流場模擬環境（Isothermal LBM）。

    機箱排列為 n_rows × n_cols 的二維矩陣，固體採 prescribed motion。

    Usage:
        env = DataCenter2DEnv(
            xml_path="envs/lbm_datacenter/datacenter/datacenter_2d.xml",
            nx=100, ny=60, lbm_scale=0.1,
            server_config={...},
            flow_config={...},
        )

    鍵盤控制（由 datacenter2d_control.py 處理）：
        P   暫停 → 終端機輸入新機箱參數 → reset + warmup
        R   直接 reset（保留目前參數）
        Q   結束
    """

    def __init__(
        self,
        xml_path: Optional[str] = None,
        nx: int = 100,
        ny: int = 60,
        lbm_scale: float = 0.1,
        flow_config: Optional[Dict[str, Any]] = None,
        server_config: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        # ── 機箱參數 ─────────────────────────────────────────────
        sc = server_config or {}
        self.n_rows        = int(sc.get("n_rows",        3))
        self.n_cols        = int(sc.get("n_cols",        2))
        self.server_width  = int(sc.get("server_width",  6))
        self.server_length = int(sc.get("server_length", 20))
        self.spacing_x     = int(sc.get("spacing_x",     10))
        self.spacing_y     = int(sc.get("spacing_y",     5))
        self.x_offset      = int(sc.get("x_offset",      80))
        self.bc_top_bottom = sc.get("bc_top_bottom",     "no_slip")
        # 自訂固體（physical.geometry 產生）：頂點是「相對於 position 的格數」
        self.custom_solids = list(sc.get("custom_solids", []))

        self.nx       = nx
        self.ny       = ny
        self.lbm_scale = lbm_scale

        # ── XML placeholder ──────────────────────────────────────
        if xml_path is None:
            xml_path = os.path.join(os.path.dirname(__file__), "datacenter_2d.xml")

        # ── 流場預設 ─────────────────────────────────────────────
        if flow_config is None:
            flow_config = {
                "initial_velocity": [0.05, 0.0],
                "viscosity":        0.001866,
                "bc_type":          self._make_bc_type(),
                "bc_value": [
                    [0.05, 0.0],
                    [0.0,  0.0],
                    [0.0,  0.0],
                    [0.0,  0.0],
                ],
            }
        self.flow_config = dict(flow_config)

        # solid_config placeholder（實際幾何在 _reset_lbm_solver 動態建立）
        n_servers   = self.n_rows * self.n_cols
        positions   = _compute_server_positions(
            nx, ny,
            self.n_rows, self.n_cols,
            self.server_width, self.server_length,
            self.spacing_x, self.spacing_y,
            self.x_offset,
        )
        positions   = list(positions) + [tuple(cs["position"]) for cs in self.custom_solids]
        solid_config = [
            {
                "solid_id":          i,
                "body_id":           1,
                "body_or_geom_name": f"server_geom_{i}",
                "lbm_position":      list(positions[i]),
                "is_body":           False,
                "n_samples":         4,
            }
            for i in range(n_servers + len(self.custom_solids))
        ]

        super().__init__(
            xml_path=xml_path,
            solid_config=solid_config,
            nx=nx,
            ny=ny,
            lbm_scale=lbm_scale,
            **kwargs,
        )

    # ─────────────────────────────────────────────────────────────
    # 輔助方法
    # ─────────────────────────────────────────────────────────────

    @property
    def n_servers(self) -> int:
        return self.n_rows * self.n_cols

    @property
    def n_solids(self) -> int:
        """機箱 + 自訂形狀的固體總數。"""
        return self.n_rows * self.n_cols + len(self.custom_solids)

    def _make_bc_type(self) -> List[int]:
        """[左, 上, 右, 下]"""
        tb = 0 if self.bc_top_bottom == "no_slip" else 1
        return [0, tb, 1, tb]

    def _generate_xml(self) -> str:
        """動態產生包含所有機箱的 MuJoCo XML string。"""
        positions = _compute_server_positions(
            self.nx, self.ny,
            self.n_rows, self.n_cols,
            self.server_width, self.server_length,
            self.spacing_x, self.spacing_y,
            self.x_offset,
        )
        hw = self.server_width  / 2.0
        hl = self.server_length / 2.0

        bodies = ""
        for i, (cx, cy) in enumerate(positions):
            mx = cx   # 直接用格子座標
            my = cy
            bodies += f"""

    <body name="server_{i}" pos="{mx:.4f} {my:.4f} 0">
      <geom name="server_geom_{i}" type="box"
            size="{hw:.4f} {hl:.4f} {hw:.4f}"
            rgba="0.3 0.6 0.9 1"/>
    </body>"""

        return f"""<mujoco model="datacenter_2d">
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody>{bodies}
  </worldbody>
</mujoco>"""

    # ─────────────────────────────────────────────────────────────
    # Override：reset 時動態建立固體幾何
    # ─────────────────────────────────────────────────────────────

    def _reset_lbm_solver(self) -> None:
        import mujoco_warp as mjw
        from ..lbm_solver import LBM_Solver

        # MuJoCo 只需要 placeholder，不用真實幾何
        xml_str = self._generate_xml()
        mujoco_model = mujoco.MjModel.from_xml_string(xml_str)
        self.mujoco_model = mujoco_model
        self.model = mjw.put_model(mujoco_model)
        self.data  = mjw.make_data(mujoco_model, self.nworld)
        mjw.forward(self.model, self.data)

        from ..lbm_solver import LBM_Solver
        if self.n_solids == 0:
            raise ValueError("沒有任何固體：n_rows × n_cols = 0 而且沒有 custom_solids")
        self.solid_num = self.n_solids
        self.solver = LBM_Solver(
            nx=self.nx, ny=self.ny,
            solid_num=self.n_solids, nworld=self.nworld,
        )

        positions = _compute_server_positions(
            self.nx, self.ny,
            self.n_rows, self.n_cols,
            self.server_width, self.server_length,
            self.spacing_x, self.spacing_y,
            self.x_offset,
        )

        # 手動產生歸一化頂點（以質心為原點，單位是「相對於 nx」）
        # 乘以 scale × nx 後要等於格子大小
        # 所以頂點 = 格子半寬 / nx
        hw = (self.server_width  / 2.0) / self.nx   # x 方向半寬（歸一化）
        hl = (self.server_length / 2.0) / self.nx   # y 方向半高（歸一化）
        box_vertices = np.array([
            [-hw, -hl],
            [ hw, -hl],
            [ hw,  hl],
            [-hw,  hl],
        ], dtype=np.float32)

        for i in range(self.n_servers):
            # 直接呼叫 configure_solid，不透過 MuJoCo 投影
            for flow in self.solver.flows:
                flow.configure_solid(
                    solid_id=i,
                    lines=box_vertices,
                    position=positions[i],
                    angle=0.0,
                    scale=1.0,   # 頂點已歸一化，scale=1 讓 scale×nx=nx
                )
            self.solver.mujoco_mappings[i] = {
                'mujoco_origin': np.array(positions[i], dtype=np.float32),
                'lbm_origin':    np.array(positions[i], dtype=np.float32),
                'scale':         1.0,
            }

        # 自訂形狀：頂點（格）除以 nx 歸一化，scale=1；編號接在機箱後面
        all_positions = list(positions)
        for k, cs in enumerate(self.custom_solids):
            sid = self.n_servers + k
            verts = np.asarray(cs["vertices"], dtype=np.float32) / float(self.nx)
            pos = (float(cs["position"][0]), float(cs["position"][1]))
            for flow in self.solver.flows:
                flow.configure_solid(solid_id=sid, lines=verts, position=pos, angle=0.0, scale=1.0)
            self.solver.mujoco_mappings[sid] = {
                'mujoco_origin': np.array(pos, dtype=np.float32),
                'lbm_origin':    np.array(pos, dtype=np.float32),
                'scale':         1.0,
            }
            all_positions.append(pos)
        positions = all_positions

        self.solid_ids_list = list(range(self.n_solids))
        self.solver.finalize_mappings(self.solid_ids_list)

        # 更新緩衝區
        initial_positions = np.array(positions, dtype=np.float32)
        initial_angles    = np.zeros(self.n_solids, dtype=np.float32)
        self.init_solid_positions_wp = wp.array(initial_positions, dtype=wp.vec2)
        self.init_solid_angles_wp    = wp.array(initial_angles,    dtype=wp.float32)
        self.body_ids_list  = [0] * self.n_solids
        self.body_ids_wp    = wp.array(self.body_ids_list,  dtype=wp.int32)
        self.solid_ids_wp   = wp.array(self.solid_ids_list, dtype=wp.int32)
        self.positions_buffer   = wp.zeros((self.nworld, self.n_solids, 3), dtype=wp.float32)
        self.quaternions_buffer = wp.zeros((self.nworld, self.n_solids, 4), dtype=wp.float32)
        self.graph_initialized  = False

    def reset(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Override：重置後套用流場設定。"""
        self.flow_config["bc_type"] = self._make_bc_type()
        observation = super().reset(*args, **kwargs)
        apply_lbm_flow_config(self, self.flow_config)
        return observation

    # ─────────────────────────────────────────────────────────────
    # Override：simulation step（prescribed motion）
    # ─────────────────────────────────────────────────────────────

    def _simulation_step(self) -> None:
        """固體速度為零的 prescribed motion step。"""
        for substep in range(self.per_frame_steps):
            step = int(self.current_steps[0]) * self.per_frame_steps + substep
            apply_lbm_runtime_flow_config(self, self.flow_config, step)

            for solid_id in range(self.n_solids):
                wp.launch(
                    advance_prescribed_solid_motion_kernel,
                    dim=self.nworld,
                    inputs=[self.solver.flows_wp, solid_id, 0.0, 0.0, 0.0],
                    device=self.solver.device,
                )

            self.solver.step()
            wp.synchronize()

    # ─────────────────────────────────────────────────────────────
    # Reward / Terminated（無 RL，固定回傳零）
    # ─────────────────────────────────────────────────────────────

    def _compute_reward(self, instability_mask=None) -> np.ndarray:
        return np.zeros(self.nworld, dtype=np.float32)

    def _is_terminated(self, instability_mask=None) -> np.ndarray:
        if instability_mask is None:
            return np.zeros(self.nworld, dtype=bool)
        return np.asarray(instability_mask, dtype=bool)

    # ─────────────────────────────────────────────────────────────
    # 動態重設（由 datacenter2d_control.py 的暫停介面呼叫）
    # ─────────────────────────────────────────────────────────────

    def reconfigure_servers(
        self,
        n_rows:        Optional[int] = None,
        n_cols:        Optional[int] = None,
        server_width:  Optional[int] = None,
        server_length: Optional[int] = None,
        spacing_x:     Optional[int] = None,
        spacing_y:     Optional[int] = None,
        x_offset:      Optional[int] = None,
        bc_top_bottom: Optional[str] = None,
    ) -> None:
        """更新機箱參數並完整重置環境。"""
        if n_rows        is not None: self.n_rows        = n_rows
        if n_cols        is not None: self.n_cols        = n_cols
        if server_width  is not None: self.server_width  = server_width
        if server_length is not None: self.server_length = server_length
        if spacing_x     is not None: self.spacing_x     = spacing_x
        if spacing_y     is not None: self.spacing_y     = spacing_y
        if x_offset      is not None: self.x_offset      = x_offset
        if bc_top_bottom is not None: self.bc_top_bottom = bc_top_bottom

        print(f"\n[DataCenter2DEnv] 重新設定：")
        print(f"  排列        n_rows × n_cols  = {self.n_rows} × {self.n_cols}"
              f"（共 {self.n_servers} 個機箱）")
        print(f"  機箱寬度    server_width     = {self.server_width} 格（x 方向）")
        print(f"  機箱長度    server_length    = {self.server_length} 格（y 方向）")
        print(f"  x 間距      spacing_x        = {self.spacing_x} 格")
        print(f"  y 間距      spacing_y        = {self.spacing_y} 格")
        print(f"  x 偏移      x_offset         = {self.x_offset} 格")
        print(f"  上下邊界    bc_top_bottom    = {self.bc_top_bottom}")
        print(f"  開始 reset + warmup ...\n")

        self.reset()
"""Data Center 2-D Isothermal Cooling – Realtime Control Tool.

使用方式：
    # 用 json 的 default 參數
    python tools/datacenter2d_control.py

    # 啟動時用 CLI 覆蓋機箱參數
    python tools/datacenter2d_control.py \\
        --n-rows 3 --n-cols 2 \\
        --server-width 6 --server-length 20 \\
        --spacing-x 10 --spacing-y 5 \\
        --x-offset 80 --bc-top-bottom no_slip

鍵盤：
    P   暫停 → 終端機輸入新機箱參數 → reset（暫態提示重新計數）
    R   直接 reset（保留目前參數）
    Q   結束
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, Optional

import cv2
import numpy as np
import warp as wp

# ── 路徑設定 ────────────────────────────────────────────────────
SCRIPT_DIR   = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for p in [str(SCRIPT_DIR), str(PROJECT_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from envs.lbm_datacenter.datacenter.datacenter_lbm_env import DataCenter2DEnv
from envs.lbm_datacenter.lbm_func import get_vorticity_with_solid_img, get_u_img


# ── 視覺化輔助 ───────────────────────────────────────────────────

def get_frame(env: DataCenter2DEnv, render_type: str = "vorticity") -> np.ndarray:
    """從 LBM solver 取出一幀彩色圖（ndarray, uint8, RGB）。"""
    import matplotlib.pyplot as plt
    flow = env.solver.flows[0]

    if render_type == "vorticity":
        wp.launch(get_vorticity_with_solid_img,
                  dim=(flow.nx, flow.ny), inputs=[flow, 1.0])
    else:
        wp.launch(get_u_img, dim=(flow.nx, flow.ny), inputs=[flow])
    wp.synchronize()

    raw  = np.flipud(flow.u_img.numpy().T)
    vmax = 0.35

    if render_type == "vorticity":
        solid_mask = raw >= 999.0
        fluid = raw.copy(); fluid[solid_mask] = 0.0
        norm  = np.clip((fluid / max(vmax, 1e-8) + 1.0) * 0.5, 0.0, 1.0)
        rgb   = (plt.get_cmap("RdBu_r")(norm)[:, :, :3] * 255).astype(np.uint8)
        rgb[solid_mask] = [200, 200, 200]
    else:
        norm = np.clip(raw / max(vmax, 1e-8), 0.0, 1.0)
        rgb  = (plt.get_cmap("magma")(norm)[:, :, :3] * 255).astype(np.uint8)
    return rgb


def draw_info_panel(
    frame: np.ndarray,
    env: DataCenter2DEnv,
    paused: bool,
    step: int,
    transient_remaining: int,
    panel_width: int = 300,
) -> np.ndarray:
    """在視窗右側加上資訊面板。"""
    h = frame.shape[0]
    panel = np.ones((h, panel_width, 3), dtype=np.uint8) * 40

    def put(text: str, row: int, color=(220, 220, 220)):
        cv2.putText(panel, text, (8, 20 + row * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)

    put("Data Center 2D", 0, (100, 220, 255))
    put(f"Step: {step}", 1)
    if transient_remaining > 0:
        put(f"Transient (hint): {transient_remaining} left", 2, (255, 200, 80))
    else:
        put("Hint done (count only)", 2, (255, 200, 80))      # 只是暫態提示的步數到了，不是穩態判斷
    put("---", 3)
    put(f"Grid: {env.nx} x {env.ny}", 4)
    put(f"Rows x Cols: {env.n_rows} x {env.n_cols}", 5)
    put(f"Total servers: {env.n_servers}", 6)
    if env.n_servers > 0:
        put(f"Width  (x): {env.server_width} cells", 7)
        put(f"Length (y): {env.server_length} cells", 8)
        put(f"Spacing x : {env.spacing_x} cells", 9)
        put(f"Spacing y : {env.spacing_y} cells", 10)
        put(f"x_offset  : {env.x_offset} cells", 11)
    else:
        put("Servers: none (custom geometry)", 7)
        put(f"Custom solids: {len(getattr(env, 'custom_solids', []))}", 8)
    put(f"BC top/bot: {env.bc_top_bottom}", 12)
    put("---", 13)
    put(f"nu_lbm: {env.flow_config.get('viscosity', 0):.5f}", 14)
    _segs = env.flow_config.get("boundary_segments")
    if _segs:      # boundaries 模式：inlet 的速度寫在分段裡（initial_velocity 是靜止的 0）
        _u = max([math.hypot(*sg["value"]) for _e in _segs.values() for sg in _e if sg["kind"] == "inlet"] or [0.0])
        put(f"U_lbm (inlet): {_u:.3f}", 15)
    else:
        put(f"U_lbm : {env.flow_config.get('initial_velocity',[0])[0]:.3f}", 15)
    put("---", 16)
    if paused:
        put("PAUSED", 17, (80, 80, 255))
        put("(check terminal)", 18, (160, 160, 255))
    else:
        put("P:pause  R:reset  Q:quit", 17, (180, 180, 180))

    return np.concatenate([frame, panel], axis=1)


# ── 暫停 → 終端機輸入 ───────────────────────────────────────────

def _prompt_int(label: str, current: int) -> int:
    raw = input(f"  {label} (目前: {current}): ").strip()
    if not raw:
        return current
    try:
        return int(raw)
    except ValueError:
        print(f"    → 無效輸入，保留 {current}")
        return current


def _prompt_choice(label: str, choices: list, current: str) -> str:
    raw = input(f"  {label} {choices} (目前: {current}): ").strip()
    if not raw:
        return current
    if raw in choices:
        return raw
    print(f"    → 無效選項，保留 {current}")
    return current


def interactive_reconfigure(env: DataCenter2DEnv) -> None:
    """暫停時的終端機互動介面。"""
    print("\n" + "=" * 55)
    print("  機箱參數設定（直接 Enter 保留目前值）")
    print("=" * 55)
    n_rows        = _prompt_int("排數   n_rows",        env.n_rows)
    n_cols        = _prompt_int("列數   n_cols",        env.n_cols)
    server_width  = _prompt_int("寬度   server_width",  env.server_width)
    server_length = _prompt_int("長度   server_length", env.server_length)
    spacing_x     = _prompt_int("x間距  spacing_x",     env.spacing_x)
    spacing_y     = _prompt_int("y間距  spacing_y",     env.spacing_y)
    x_offset      = _prompt_int("x偏移  x_offset",      env.x_offset)
    bc_top_bottom = _prompt_choice(
        "上下邊界 bc_top_bottom", ["no_slip", "slip"], env.bc_top_bottom
    )
    print("=" * 55)
    env.reconfigure_servers(
        n_rows=n_rows, n_cols=n_cols,
        server_width=server_width, server_length=server_length,
        spacing_x=spacing_x, spacing_y=spacing_y,
        x_offset=x_offset, bc_top_bottom=bc_top_bottom,
    )


# ── 主程式 ───────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Data Center 2D Isothermal LBM – Realtime Control"
    )
    parser.add_argument("--config", default="configs/realtime_2d/datacenter2d.json")
    # 機箱參數（CLI 優先於 json）
    parser.add_argument("--n-rows",        type=int, default=None)
    parser.add_argument("--n-cols",        type=int, default=None)
    parser.add_argument("--server-width",  type=int, default=None)
    parser.add_argument("--server-length", type=int, default=None)
    parser.add_argument("--spacing-x",     type=int, default=None)
    parser.add_argument("--spacing-y",     type=int, default=None)
    parser.add_argument("--x-offset",      type=int, default=None)
    parser.add_argument("--bc-top-bottom", type=str, default=None,
                        choices=["no_slip", "slip"])
    parser.add_argument("--render",   default="vorticity",
                        choices=["vorticity", "velocity"])
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    # ── 讀取 json ────────────────────────────────────────────────
    config_path = PROJECT_ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    lbm_cfg    = cfg.get("lbm", {})
    flow_cfg   = lbm_cfg.get("flow", {})
    server_cfg = cfg.get("env", {}).get("server_config", {})
    render_cfg = cfg.get("render", {})
    ctrl_cfg   = cfg.get("control", {})
    xml_path   = PROJECT_ROOT / cfg.get("env", {}).get(
        "xml_path", "envs/lbm_datacenter/datacenter/datacenter_2d.xml"
    )

    # CLI 覆蓋 json
    if args.n_rows        is not None: server_cfg["n_rows"]        = args.n_rows
    if args.n_cols        is not None: server_cfg["n_cols"]        = args.n_cols
    if args.server_width  is not None: server_cfg["server_width"]  = args.server_width
    if args.server_length is not None: server_cfg["server_length"] = args.server_length
    if args.spacing_x     is not None: server_cfg["spacing_x"]     = args.spacing_x
    if args.spacing_y     is not None: server_cfg["spacing_y"]     = args.spacing_y
    if args.x_offset      is not None: server_cfg["x_offset"]      = args.x_offset
    if args.bc_top_bottom is not None: server_cfg["bc_top_bottom"] = args.bc_top_bottom

    transient_hint_steps  = int(ctrl_cfg.get("transient_hint_steps", 2000))
    output_height = int(render_cfg.get("output_height", 360))
    panel_width   = int(render_cfg.get("control_panel_width", 300))
    window_name   = render_cfg.get("window_name", "2D Data Center Cooling")

    # ── 初始化 ───────────────────────────────────────────────────
    wp.init()

    print("[datacenter2d_control] 初始化環境...")
    env = DataCenter2DEnv(
        xml_path=str(xml_path),
        nx=int(lbm_cfg.get("nx", 100)),
        ny=int(lbm_cfg.get("ny", 60)),
        lbm_scale=float(lbm_cfg.get("lbm_scale", 0.1)),
        flow_config=flow_cfg,
        server_config=server_cfg,
        nworld=1,
        per_frame_steps=int(lbm_cfg.get("per_frame_steps", 5)),
    )
    env.reset()
    print("[datacenter2d_control] 初始化完成，開始暫態提示計數...")

    # ── 主迴圈 ───────────────────────────────────────────────────
    paused           = False
    step             = 0
    transient_remaining = transient_hint_steps

    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            key = cv2.waitKey(1) & 0xFF if not args.headless else 0xFF

            if key in (ord('q'), ord('Q')):
                print("\n[datacenter2d_control] 使用者結束。")
                break

            if key in (ord('p'), ord('P')) and not paused:
                paused = True
                print("\n[datacenter2d_control] 暫停，進入參數設定...")
                interactive_reconfigure(env)
                transient_remaining = transient_hint_steps
                step = 0
                paused = False
                print("[datacenter2d_control] 重新開始暫態提示計數...")

            if key in (ord('r'), ord('R')):
                print("\n[datacenter2d_control] Reset...")
                env.reset()
                transient_remaining = transient_hint_steps
                step = 0

            if not paused:
                env.step(action=None)
                step += 1
                if transient_remaining > 0:
                    transient_remaining -= 1
                if transient_remaining == 0 and step == transient_hint_steps + 1:
                    print(f"[datacenter2d_control] Step {step}：暫態提示計數結束（只是步數，不是收斂判斷）。")

            if not args.headless:
                frame = get_frame(env, args.render)
                h, w, _ = frame.shape
                new_w   = int(w * output_height / h)
                frame   = cv2.resize(frame, (new_w, output_height))
                canvas  = draw_info_panel(
                    cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                    env, paused, step, transient_remaining, panel_width,
                )
                cv2.imshow(window_name, canvas)

    finally:
        if not args.headless:
            cv2.destroyAllWindows()
        print("[datacenter2d_control] 結束。")


if __name__ == "__main__":
    main()

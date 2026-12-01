"""CUDA regressions for 2D rendering and an optional before/after benchmark.

Run with ``python tests/test_lbm2d_render_state.py``. Use ``--benchmark``
or ``--fingerprint`` to compare against a baseline selected with the
``OPENHOMELBM_TEST_ROOT`` environment variable.
"""

import hashlib
import os
from pathlib import Path
import statistics
import sys
import time
import unittest
from unittest.mock import MagicMock

import numpy as np
import warp as wp

SOURCE_ROOT = Path(os.environ.get("OPENHOMELBM_TEST_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(SOURCE_ROOT.resolve()))

from envs.lbm import HomeFlow, Karman2DEnv
from tools.lbm2d_realtime_control import OpenGLInteropDisplay, get_raw_frame_2d


@wp.kernel
def snapshot_moments(flows: wp.array(dtype=HomeFlow), out: wp.array4d(dtype=wp.float32)):
    world, x, y = wp.tid()
    flow = flows[world]
    out[world, x, y, 0] = flow.u[x, y][0]
    out[world, x, y, 1] = flow.u[x, y][1]
    out[world, x, y, 2] = flow.rho[x, y]
    out[world, x, y, 3] = flow.Sxx[x, y]
    out[world, x, y, 4] = flow.Syy[x, y]
    out[world, x, y, 5] = flow.Sxy[x, y]


def read_moments(env):
    dim = (env.nworld, env.nx, env.ny)
    device = env.solver.device
    out = wp.empty((*dim, 6), dtype=wp.float32, device=device)
    wp.launch(snapshot_moments, dim=dim, inputs=[env.solver.flows_wp, out], device=device)
    wp.synchronize_stream(device)
    return out.numpy()


def make_env(per_frame_steps=5, nx=64, ny=32, nworld=2, lbm_scale=0.06):
    env = Karman2DEnv(
        nx=nx, ny=ny, lbm_scale=lbm_scale, nworld=nworld,
        per_frame_steps=per_frame_steps, render_mode="rgb_array",
    )
    env.reset(seed=0)
    # Different forces distinguish worlds without changing any pointer in HomeFlow.
    for world, flow in enumerate(env.solver.flows):
        flow.forcey.fill_(0.0004 * (world + 1))
    return env


def step_frame(env):
    env.step(np.zeros(env.action_space.shape, dtype=np.float32))


def display_order(field):
    return np.flipud(field.T)


def vorticity(velocity):
    spacing = 1.0 / velocity.shape[0]
    return np.gradient(velocity[..., 1], spacing, axis=0) - np.gradient(velocity[..., 0], spacing, axis=1)


def simulation_trace(render):
    env = make_env()
    trace = []
    for _ in range(8):
        step_frame(env)
        if render:
            get_raw_frame_2d(env, "velocity", 0)
            get_raw_frame_2d(env, "vorticity", 1)
        trace.append(read_moments(env))
    return np.stack(trace)


class RenderStateTest(unittest.TestCase):
    def assert_current_velocity(self, env, world, moments):
        actual = get_raw_frame_2d(env, "velocity", world)
        self.assertEqual(actual.shape, (env.ny, env.nx))
        self.assertEqual(actual.dtype, np.float32)
        expected = display_order(np.linalg.norm(moments[world, ..., :2], axis=-1))
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)

    def test_odd_and_even_swaps(self):
        env = make_env()
        env.solver.step()  # Capture the simulation graph before counting replays.
        previous = read_moments(env)
        for advances in range(1, 7):
            with self.subTest(advances=advances):
                env.solver.step()
                active = read_moments(env)
                self.assertFalse(np.array_equal(previous[..., :2], active[..., :2]))
                self.assertFalse(np.array_equal(active[0, ..., :2], active[1, ..., :2]))
                for world, flow in enumerate(env.solver.flows):
                    host = flow.u.numpy()
                    device = active[world, ..., :2]
                    print(f"swaps={advances} world={world} max |host u - active u|="
                          f"{np.max(np.abs(host - device)):.9g}")
                    self.assert_current_velocity(env, world, active)
                previous = active

    def test_per_frame_steps_1_to_6(self):
        for per_frame_steps in range(1, 7):
            with self.subTest(per_frame_steps=per_frame_steps):
                env = make_env(per_frame_steps)
                initial = read_moments(env)
                for frame in range(1, 5):
                    with self.subTest(frame=frame):
                        step_frame(env)
                        active = read_moments(env)
                        for world in range(env.nworld):
                            self.assert_current_velocity(env, world, active)
                self.assertFalse(np.array_equal(initial, read_moments(env)))

    def test_modes_and_repeated_renders(self):
        env = make_env(per_frame_steps=2)
        step_frame(env)
        active = read_moments(env)
        for world in range(env.nworld):
            boundary = get_raw_frame_2d(env, "solid_boundary", world)
            np.testing.assert_array_equal(np.unique(boundary), [0.0, 1.0])
            curl = vorticity(active[world, ..., :2])
            for mode, expected in (
                ("velocity", display_order(np.linalg.norm(active[world, ..., :2], axis=-1))),
                ("vorticity", np.where(boundary == 1.0, 1000.0, display_order(curl))),
                ("solid_boundary", boundary),
            ):
                with self.subTest(world=world, mode=mode):
                    actual = get_raw_frame_2d(env, mode, world)
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
                    np.testing.assert_array_equal(get_raw_frame_2d(env, mode, world), actual)

        np.testing.assert_allclose(env.render(), np.linalg.norm(active[0, ..., :2], axis=-1).T, atol=1e-7)
        env.render_vorticity = True
        np.testing.assert_allclose(env.render(), vorticity(active[0, ..., :2]).T, atol=1e-7)
        env.render_solid_boundary = True
        np.testing.assert_array_equal(np.unique(env.render()), [0.0, 1.0])
        np.testing.assert_array_equal(read_moments(env), active)

    def test_opengl_staging(self):
        env = make_env(per_frame_steps=2)
        step_frame(env)
        world = 1
        active = read_moments(env)[world, ..., :2]
        display = OpenGLInteropDisplay.__new__(OpenGLInteropDisplay)
        display.glfw, display.GL, display.cu = MagicMock(), MagicMock(), MagicMock()
        display.window = display.lbm_pbo = display.lbm_tex = display.cuda_resource = 1
        display.lbm_width, display.lbm_height = env.nx, env.ny
        display.lbm_rgba = wp.empty((env.ny, env.nx, 4), dtype=wp.uint8, device=env.solver.device)
        display.cu.cuGraphicsResourceGetMappedPointer.return_value = (0, 1, display.lbm_rgba.size)
        display._cu_check = MagicMock()

        boundary = get_raw_frame_2d(env, "solid_boundary", world)[::-1].T
        for mode, expected in (
            ("velocity", np.linalg.norm(active, axis=-1)),
            ("vorticity", np.where(boundary == 1.0, 1000.0, vorticity(active))),
            ("solid_boundary", boundary),
        ):
            with self.subTest(mode=mode):
                env.solver.flows[world].u_img.fill_(-1.0)
                display.update_lbm_texture(env.solver, mode, vmax=1.0, world_idx=world)
                np.testing.assert_allclose(env.solver.flows[world].u_img.numpy(), expected, atol=1e-7)
                rgba = display.lbm_rgba.numpy()
                self.assertEqual(rgba.shape, (env.ny, env.nx, 4))
                self.assertEqual(rgba.dtype, np.uint8)
                np.testing.assert_array_equal(rgba[..., 3], 255)
                if mode == "solid_boundary":
                    for channel in range(3):
                        np.testing.assert_array_equal(rgba[..., channel], ((1.0 - boundary) * 255).T)

    def test_graph_replay_on_nondefault_stream(self):
        from tools.lbm2d_realtime_control import _launch_lbm_scalar_field

        env = make_env()
        solver = env.solver
        wp.synchronize()
        stream = wp.Stream(solver.device)
        with wp.ScopedStream(stream):
            solver.step()
            with wp.ScopedCapture(stream=stream) as capture:
                _launch_lbm_scalar_field(solver, "velocity", 1)
            for _ in range(3):
                solver.step()
                wp.capture_launch(capture.graph, stream=stream)
                active = read_moments(env)[1, ..., :2]
                np.testing.assert_allclose(
                    solver.flows[1].u_img.numpy(), np.linalg.norm(active, axis=-1), atol=1e-7
                )

    def test_full_and_partial_reset(self):
        env = make_env(per_frame_steps=2)
        initial = read_moments(env)
        step_frame(env)
        active = read_moments(env)
        self.assertFalse(np.array_equal(active, initial))
        env.partial_reset(np.array([False, True]))
        partial = read_moments(env)
        np.testing.assert_array_equal(partial[0], active[0])
        np.testing.assert_array_equal(partial[1, ..., :2], 0.0)
        self.assert_current_velocity(env, 1, partial)

        old_solver = env.solver
        env.reset(seed=0)
        self.assertIsNot(env.solver, old_solver)
        reset = read_moments(env)
        np.testing.assert_array_equal(reset, initial)
        for world in range(env.nworld):
            self.assert_current_velocity(env, world, reset)
        step_frame(env)
        self.assert_current_velocity(env, 0, read_moments(env))

    def test_rendering_preserves_simulation(self):
        rendered = simulation_trace(render=True)
        self.assertTrue(np.isfinite(rendered).all())
        np.testing.assert_array_equal(rendered, simulation_trace(render=False))


def benchmark():
    env = make_env(nx=600, ny=200, nworld=1, lbm_scale=0.016)
    step_frame(env)
    frames_per_batch = 100
    for mode in ("velocity", "vorticity", "solid_boundary"):
        for _ in range(30):
            get_raw_frame_2d(env, mode)
        batch_ms = []
        for _ in range(7):
            start = time.perf_counter()
            for _ in range(frames_per_batch):
                get_raw_frame_2d(env, mode)
            batch_ms.append((time.perf_counter() - start) * 1000 / frames_per_batch)
        wp.timing_begin(wp.TIMING_KERNEL)
        for _ in range(frames_per_batch):
            get_raw_frame_2d(env, mode)
        kernel_us = [item.elapsed * 1_000 for item in wp.timing_end()]
        print(f"{mode}: raw median {statistics.median(batch_ms):.4f} ms/frame "
              f"(batches {min(batch_ms):.4f} to {max(batch_ms):.4f})")
        if kernel_us:
            print(f"{mode}: CUDA kernel median {statistics.median(kernel_us):.3f} us (n={len(kernel_us)})")
        else:
            print(f"{mode}: CUDA kernel timing unavailable")


if __name__ == "__main__":
    if not wp.is_cuda_available():
        raise SystemExit("CUDA is required for these rendering regressions")
    with wp.ScopedDevice("cuda:0"):
        if sys.argv[1:] == ["--benchmark"]:
            benchmark()
        elif sys.argv[1:] == ["--fingerprint"]:
            trace = simulation_trace(render=True)
            print(f"{trace.shape} {trace.dtype} SHA256 {hashlib.sha256(trace.tobytes()).hexdigest()}")
        else:
            unittest.main(verbosity=2)

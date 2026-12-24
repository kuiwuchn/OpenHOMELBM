"""Tests for physical_config.py（不需要 GPU）。
usage: python test_physical_config.py [datacenter_lbm_env.py 的路徑（可選）] [datacenter2d_phys.jsonc 的路徑（可選，預設與本檔同資料夾）]"""
import ast, copy, math, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physical_config import resolve, load_jsonc, ConfigError

HERE = os.path.dirname(os.path.abspath(__file__))
PHYS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "datacenter2d_phys.jsonc")
BASE = load_jsonc(PHYS)
fails = []
def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"：{msg}" if msg else ""))
    if not ok: fails.append(name)
def close(a, b, rel=1e-6): return abs(a - b) <= rel * max(1.0, abs(b))
def variant(**kw):
    c = copy.deepcopy(BASE)
    for k, v in kw.items():
        sec, key = k.split("__"); c[sec][key] = v
    return c
def has(w, text): return any(text in x for x in w)

# 1) 基準：Δx = 0.1 m、Δt = 0.002 s（手算：U = 2.68×0.002/0.1，ν = 0.01×0.002/0.1²）
out, r, w = resolve(BASE)
check("U_LBM = U_phys·Δt/Δx = 0.0536", close(r["U_lbm"], 2.68 * 0.002 / 0.1), f"{r['U_lbm']:.6f}")
check("ν_LBM = ν_phys·Δt/Δx² = 0.002", close(r["nu_lbm"], 0.01 * 0.002 / 0.1 ** 2), f"{r['nu_lbm']:.6f}")
check("Re = 2.68×4.5/0.01 = 1206（換算前後相同）", close(r["Re"], 1206.0))
check("Ma = √3·U_LBM、τ = 3ν+0.5", close(r["Ma"], math.sqrt(3) * r["U_lbm"]) and close(r["tau"], 3 * r["nu_lbm"] + 0.5), f"Ma={r['Ma']:.4f} τ={r['tau']:.4f}")
check("節點 451×46、牆間 45 格", (r["nx"], r["ny"], r["H_cells"]) == (451, 46, 45))
check("機箱 6×20 格、x_offset 20", r["server_cells"]["width"] == 6 and r["server_cells"]["length"] == 20 and r["server_cells"]["x_offset"] == 20)
ip = out["lbm"]["flow"]["inlet_perturbation"]
check("擾動：振幅 = 4%·U_LBM、週期 336 步", close(ip["amplitude"][1], 0.04 * r["U_lbm"]) and ip["period_steps"] == 336)
check("格子 json 的 initial_velocity、bc_value[0]、擾動 base 都是 U_LBM", all(close(x, r["U_lbm"]) for x in (out["lbm"]["flow"]["initial_velocity"][0], out["lbm"]["flow"]["bc_value"][0][0], ip["base"][0])))
check("暫態提示 = ceil(3·t_adv/per_frame_steps) = 5038 env.step", out["control"].get("transient_hint_steps") == 5038, str(out["control"].get("transient_hint_steps")))
check("格子 json 的 control 不再有舊的 warmup_steps", "warmup_steps" not in out["control"])
check("反推：ν_phys、U_phys 等於輸入", close(r["check_nu_phys_from_lattice"], 0.01) and close(r["check_U_phys_from_lattice"], 2.68))
check("基準：τ 有警告、Ma 沒有警告", has(w, "τ") and not has(w, "Ma ="))

# 2) 與「U_LBM = 0.05」的舊寫法等價：Δt = 0.05·Δx/U_phys
_, r2, _ = resolve(variant(numerics__dt_s=0.05 * 0.1 / 2.68))
check("Δt = 0.05Δx/U_phys → U_LBM = 0.05、ν_LBM = 0.0018657", close(r2["U_lbm"], 0.05) and close(r2["nu_lbm"], 0.0018656716, 1e-6))

# 3) Δt 加倍 → U_LBM×2、ν_LBM×2、Re 不變、Ma 超標要警告
_, r3, w3 = resolve(variant(numerics__dt_s=0.004))
check("Δt×2：U_LBM×2、ν_LBM×2、Re 不變", close(r3["U_lbm"], 2 * r["U_lbm"]) and close(r3["nu_lbm"], 2 * r["nu_lbm"]) and close(r3["Re"], r["Re"]))
check("Δt×2：Ma 超過 0.1 → 警告，並給出 Δt 上限", has(w3, "Ma =") and has(w3, "Δt ≤"), f"Ma={r3['Ma']:.3f}")
# 4) Δx、Δt 同時減半 → U_LBM 不變、ν_LBM×2、Re 不變
o4, r4, _ = resolve(variant(numerics__dx_m=0.05, numerics__dt_s=0.001))
check("Δx、Δt 同減半：U_LBM 不變、ν_LBM×2、Re 不變", close(r4["U_lbm"], r["U_lbm"]) and close(r4["nu_lbm"], 2 * r["nu_lbm"]) and close(r4["Re"], r["Re"]))
check("Δx、Δt 同減半：節點 901×91、機箱 12×40 格", (r4["nx"], r4["ny"]) == (901, 91) and r4["server_cells"]["width"] == 12 and r4["server_cells"]["length"] == 40)
# 5) 只把 Δx 減半（Δt 不變）→ U_LBM×2、ν_LBM×4，Ma 超標
_, r5, w5 = resolve(variant(numerics__dx_m=0.05))
check("只把 Δx 減半：U_LBM×2、ν_LBM×4、Ma 警告", close(r5["U_lbm"], 2 * r["U_lbm"]) and close(r5["nu_lbm"], 4 * r["nu_lbm"]) and has(w5, "Ma ="))
# 6) 動力相似：U_phys、ν_phys 同乘 10，Δt 取 1/10 → 格子參數完全相同
ob, rb, _ = resolve(variant(physical__U_phys_mps=26.8, physical__nu_phys_m2ps=0.1, numerics__dt_s=0.0002))
check("U_phys、ν_phys ×10 且 Δt÷10：U_LBM、ν_LBM、Re、節點數都相同", close(rb["U_lbm"], r["U_lbm"]) and close(rb["nu_lbm"], r["nu_lbm"]) and close(rb["Re"], r["Re"]) and (rb["nx"], rb["ny"]) == (r["nx"], r["ny"]))
# 7) 你原本的 ν_LBM ≈ 0.01866：ν_phys 取 0.1、Δt = 0.001866
_, r7, _ = resolve(variant(physical__nu_phys_m2ps=0.1, numerics__dt_s=0.05 * 0.1 / 2.68))
check("ν_phys=0.1 → ν_LBM=0.018657；Re(房高)=120.6", close(r7["nu_lbm"], 0.018657, 2e-4) and close(r7["Re"], 120.6, 1e-3), f"{r7['nu_lbm']:.6f}")

# 8) 錯誤與警告
def raises(c):
    try: resolve(c); return False
    except ConfigError: return True
check("機箱放不進去 → 報錯", raises(variant(physical__servers={**BASE["physical"]["servers"], "x_offset_m": 44.9})))
check("機箱太長塞不進高度 → 報錯", raises(variant(physical__servers={**BASE["physical"]["servers"], "length_m": 4.4})))
check("U_phys ≤ 0 → 報錯", raises(variant(physical__U_phys_mps=0)))
check("dt_s ≤ 0 → 報錯", raises(variant(numerics__dt_s=0)))
check("bc_top_bottom 寫錯 → 報錯", raises(variant(physical__bc_top_bottom="free_slip")))
c = copy.deepcopy(BASE); c["numerics"]["U_lbm"] = 0.05
check("numerics 裡還有舊的 U_lbm → 報錯（避免兩個地方都寫）", raises(c))
c2 = copy.deepcopy(BASE); c2["numerics"]["warmup_flow_throughs"] = 3
check("numerics 裡還有舊的 warmup_flow_throughs → 報錯（已改名 transient_flow_throughs）", raises(c2))

_, _, w9 = resolve(variant(numerics__dx_m=0.07))
check("Δx 不整除 → 警告", has(w9, "整數倍"))
# 9) jsonc
p = tempfile.mktemp(suffix=".jsonc"); open(p, "w", encoding="utf-8").write('{"u": "http://x/y", // 註解\n "n": 1}')
check("jsonc：字串內的 // 保留、行註解去掉", load_jsonc(p) == {"u": "http://x/y", "n": 1})
# 10) 與 DataCenter2DEnv 的排列函式比對（可選）
env_py = sys.argv[1] if len(sys.argv) > 1 else ""
if env_py and os.path.exists(env_py):
    src = open(env_py, encoding="utf-8").read().replace("\r", "")
    fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_compute_server_positions"][0]
    ns = {"List": list, "Tuple": tuple}; exec(compile(ast.Module([fn], []), "x", "exec"), ns)
    for c in (BASE, variant(physical__servers={**BASE["physical"]["servers"], "n_rows": 2, "n_cols": 3, "length_m": 0.8, "x_offset_m": 5.0})):
        o, rr, _ = resolve(c); s = o["env"]["server_config"]
        pos = ns["_compute_server_positions"](o["lbm"]["nx"], o["lbm"]["ny"], s["n_rows"], s["n_cols"], s["server_width"], s["server_length"], s["spacing_x"], s["spacing_y"], s["x_offset"])
        xs = [q[0] for q in pos]; ys = [q[1] for q in pos]
        ok = min(xs) - s["server_width"] / 2 >= 1 and max(xs) + s["server_width"] / 2 <= o["lbm"]["nx"] - 2 and min(ys) - s["server_length"] / 2 >= 1 and max(ys) + s["server_length"] / 2 <= o["lbm"]["ny"] - 2
        check(f"環境排列函式：{s['n_rows']}排×{s['n_cols']}列 放得進計算域", ok)
else:
    print("[SKIP] 「環境排列函式」的 2 項檢查沒有執行："
          + (f"找不到環境檔 {env_py}（請給 datacenter_lbm_env.py 的實際路徑作為第一個參數）" if env_py else "沒有給環境檔路徑（第一個參數）；給了才會多跑這 2 項"))

# ───────────────────── physical.boundaries ─────────────────────
def bvar(b, **ph_extra):
    c = copy.deepcopy(BASE); c["physical"]["boundaries"] = b; c["physical"].update(ph_extra); return c
def raises_cfg(c):
    try: resolve(c)
    except ConfigError: return True
    return False
check("沒有 boundaries → 導出的 json 沒有 boundary_segments（舊行為不變）", "boundary_segments" not in resolve(BASE)[0]["lbm"]["flow"])
BSEC = {"left": [{"kind": "inlet", "from_m": 2.3, "to_m": 4.5, "speed_mps": 2.68, "time": {"type": "ramp", "duration_s": 2.0},
                  "perturbation": {"amplitude_rel": 0.04, "period_s": 0.672}}],
        "right": [{"kind": "pressure_outlet", "from_m": 0.0, "to_m": 2.3}]}
ob, rb, wb = resolve(bvar(BSEC)); fb = ob["lbm"]["flow"]; seg = fb["boundary_segments"]; NXB, NYB = ob["lbm"]["nx"], ob["lbm"]["ny"]
kinds = lambda e: [(q["nodes"], q["kind"]) for q in seg[e]]
check("節點範圍：左邊上半 inlet = 節點 23～44、右邊下半 = 節點 1～22", kinds("left") == [([0, 23], "wall"), ([23, 45], "inlet"), ([45, 46], "wall")] and kinds("right") == [([0, 1], "wall"), ([1, 23], "pressure_outlet"), ([23, 46], "wall")], str(kinds("left")))
def covered(e):
    n = NYB if e in ("left", "right") else NXB; cur = 0
    for q in seg[e]:
        if q["nodes"][0] != cur: return False
        cur = q["nodes"][1]
    return cur == n
check("四條邊都被完整覆蓋（沒寫的補成牆），沒有縫隙或重疊", all(covered(e) for e in ("left", "top", "right", "bottom")) and kinds("top") == [([0, NXB], "wall")])
check("角落節點（0 與 n-1）一定是牆", all(seg[e][0]["kind"] == "wall" and seg[e][-1]["kind"] == "wall" for e in ("left", "right", "top", "bottom")))
inl = seg["left"][1]
check("inlet 速度換算：2.68 m/s → 0.0536（沿 +x）", close(inl["value"][0], 0.0536) and inl["value"][1] == 0.0)
chk = {e: resolve(bvar({e: [{"kind": "inlet", "speed_mps": 1.0}], "left" if e != "left" else "right": [{"kind": "pressure_outlet"}]}))[0]["lbm"]["flow"]["boundary_segments"][e][1]["value"] for e in ("left", "right", "top", "bottom")}
check("各邊的流入方向：左 +x、右 −x、下 +y、上 −y（1 m/s → 0.02）", chk == {"left": [0.02, 0.0], "right": [-0.02, 0.0], "bottom": [0.0, 0.02], "top": [0.0, -0.02]}, str(chk))
check("ramp：2 s / 0.002 s = 1000 步", inl["gain"] == {"type": "ramp", "steps": 1000.0})
check("擾動換算：振幅 = 0.04×0.0536 沿邊（y）、週期 0.672 s = 336 步", close(inl["perturbation"]["amplitude"][1], 0.002144) and inl["perturbation"]["amplitude"][0] == 0.0 and inl["perturbation"]["period_steps"] == 336.0)
tp = resolve(bvar({"top": [{"kind": "inlet", "speed_mps": 1.0, "perturbation": {"amplitude_rel": 0.1, "period_s": 0.4, "phase": 0.5, "active_s": 2.0}}], "right": [{"kind": "pressure_outlet"}]}))[0]["lbm"]["flow"]["boundary_segments"]["top"][1]["perturbation"]
check("上邊 inlet 的擾動沿 x 方向；phase、active_s（秒→步）", close(tp["amplitude"][0], 0.002) and tp["amplitude"][1] == 0.0 and tp["phase"] == 0.5 and tp["active_steps"] == 1000.0)
def gain_of(tm): return resolve(bvar({"left": [{"kind": "inlet", "time": tm}], "right": [{"kind": "pressure_outlet"}]}))[0]["lbm"]["flow"]["boundary_segments"]["left"][1].get("gain")
check("sine / square / pulse / table / smoothstep 的秒→步換算",
      gain_of({"type": "sine", "period_s": 0.4, "amplitude_rel": 0.2, "phase": 0.1}) == {"type": "sine", "period_steps": 200.0, "amplitude": 0.2, "phase": 0.1}
      and gain_of({"type": "square", "period_s": 0.2, "duty": 0.25, "low_rel": 0.1}) == {"type": "square", "period_steps": 100.0, "duty": 0.25, "low": 0.1}
      and gain_of({"type": "pulse", "start_s": 1.0, "end_s": 2.0}) == {"type": "pulse", "start_steps": 500.0, "end_steps": 1000.0, "low": 0.0}
      and gain_of({"type": "table", "points": [[0, 0], [1, 1], [3, 0.5]]}) == {"type": "table", "points": [[0.0, 0], [500.0, 1], [1500.0, 0.5]]}
      and gain_of({"type": "smoothstep", "duration_s": 0.4}) == {"type": "smoothstep", "steps": 200.0} and gain_of({"type": "constant"}) is None)
po = lambda **kw: resolve(bvar({"left": [{"kind": "inlet"}], "right": [{"kind": "pressure_outlet", **kw}]}))[0]["lbm"]["flow"]["boundary_segments"]["right"][1]["value"]
check("pressure_outlet：rho 預設 1.0、可自訂", po() == [1.0, 0.0] and po(rho=1.01) == [1.01, 0.0])
mw = resolve(bvar({"top": [{"kind": "wall", "velocity_mps": [1.0, 0.0]}], "left": [{"kind": "inlet"}], "right": [{"kind": "pressure_outlet"}]}))[0]["lbm"]["flow"]["boundary_segments"]["top"][1]
check("移動牆：velocity_mps → 格子速度；一般 wall 為 0", mw["value"] == [0.02, 0.0] and seg["top"][0]["value"] == [0.0, 0.0])
check("boundaries 模式：初始速度預設靜止、bc_type 全 0、bc_value 全 0", fb["initial_velocity"] == [0.0, 0.0] and fb["bc_type"] == [0, 0, 0, 0] and fb["bc_value"] == [[0.0, 0.0]] * 4)
check("initial_velocity_mps 可改：2.68 m/s → 0.0536", close(resolve(bvar(BSEC, initial_velocity_mps=[2.68, 0.0]))[0]["lbm"]["flow"]["initial_velocity"][0], 0.0536))
check("報告含邊界摘要", len(rb.get("boundaries", [])) == 4 and has(rb["boundaries"], "inlet 2.68 m/s") and has(rb["boundaries"], "pressure_outlet"))
# 警告
check("有 inlet 沒有 pressure_outlet → 警告（密度漂移）", has(resolve(bvar({"left": [{"kind": "inlet"}], "right": [{"kind": "outlet"}]}))[2], "pressure_outlet") and not has(wb, "沒有壓力基準"))
check("沒有 inlet → 警告", has(resolve(bvar({"right": [{"kind": "pressure_outlet"}]}))[2], "沒有任何 inlet"))
check("舊的 inlet_perturbation 在 boundaries 模式被忽略 → 警告", has(wb, "inlet_perturbation 被忽略"))
check("inlet 峰值速度太大 → Ma 警告（8 m/s → Ma≈0.28）", has(resolve(bvar({"left": [{"kind": "inlet", "speed_mps": 8.0}], "right": [{"kind": "pressure_outlet"}]}))[2], "對應 Ma"))
check("端點不是 Δx 的整數倍 → 警告，並取節點", has(resolve(bvar({"left": [{"kind": "inlet", "from_m": 2.25}], "right": [{"kind": "pressure_outlet"}]}))[2], "不是 Δx 的整數倍"))
check("舊寫法（右邊零梯度出口＋上下牆）→ 密度漂移警告", has(resolve(BASE)[2], "沒有壓力基準") and not has(resolve(variant(physical__bc_top_bottom="slip"))[2], "沒有壓力基準"))
# 錯誤要報出來（拼錯欄位名不能悄悄忽略）
bad = {
  "未知的邊": {"north": []}, "未知的 kind": {"left": [{"kind": "magic"}]}, "拼錯欄位（speed_m_s）": {"left": [{"kind": "inlet", "speed_m_s": 2.0}]},
  "from_m ≥ to_m": {"left": [{"kind": "wall", "from_m": 2.0, "to_m": 1.0}]}, "to_m 超出邊長": {"left": [{"kind": "wall", "to_m": 9.0}]},
  "分段重疊": {"left": [{"kind": "wall", "from_m": 0.5, "to_m": 2.0}, {"kind": "inlet", "from_m": 1.5, "to_m": 3.0}]},
  "兩個節點之間沒有節點": {"left": [{"kind": "wall", "from_m": 0.11, "to_m": 0.19}]},
  "speed_mps 與 velocity_mps 同時寫": {"left": [{"kind": "inlet", "speed_mps": 1.0, "velocity_mps": [1.0, 0.0]}]},
  "未知的時間函數": {"left": [{"kind": "inlet", "time": {"type": "zigzag"}}]}, "ramp 缺 duration_s": {"left": [{"kind": "inlet", "time": {"type": "ramp"}}]},
  "ramp 時間 ≤ 0": {"left": [{"kind": "inlet", "time": {"type": "ramp", "duration_s": 0.0}}]},
  "table 時間未遞增": {"left": [{"kind": "inlet", "time": {"type": "table", "points": [[1, 0], [1, 1]]}}]},
  "wall 上寫 perturbation": {"left": [{"kind": "wall", "perturbation": {"amplitude_rel": 0.1, "period_s": 1.0}}]},
  "outlet 上寫 time": {"right": [{"kind": "outlet", "time": {"type": "ramp", "duration_s": 1.0}}]},
}
failed = [k for k, b in bad.items() if not raises_cfg(bvar(b))]
check(f"輸入錯誤都會報錯（{len(bad)} 種）", not failed, "沒報錯的：" + str(failed) if failed else "")
# 兩端接起來：解析器的輸出要能被 BoundaryTimeline 接受，值要和公式一致
import importlib.util
bsp = os.path.join(HERE, "..", "envs", "lbm_datacenter", "boundary_spec.py")
if os.path.exists(bsp):
    sp = importlib.util.spec_from_file_location("boundary_spec", bsp); bsm = importlib.util.module_from_spec(sp); sys.modules["boundary_spec"] = bsm; sp.loader.exec_module(bsm)
    tl = bsm.BoundaryTimeline(seg, NXB, NYB); v = tl.values_at("left", 500)[1][3]
    check("解析器輸出 → BoundaryTimeline：第 500 步的 inlet = 0.0536×0.5 + 擾動", close(v[0], 0.0536 * 0.5) and close(v[1], 0.002144 * math.sin(2 * math.pi * 500 / 336)) and tl.time_dependent)
else:
    print("[INFO] 找不到 envs/lbm_datacenter/boundary_spec.py，略過「解析器輸出 → BoundaryTimeline」的檢查")


# ───────────────────── physical.geometry ─────────────────────
import numpy as _np, tempfile as _tf
def gvar(geometry, servers="keep", **ph_extra):
    c = copy.deepcopy(BASE); c["physical"]["geometry"] = geometry
    if servers is None: c["physical"].pop("servers", None)
    elif servers != "keep": c["physical"]["servers"] = servers
    c["physical"].update(ph_extra); return c
def cs_of(c, base_dir=None): return resolve(c, base_dir=base_dir)[0]["env"]["server_config"].get("custom_solids", [])
def area_cells(cs): V = _np.array(cs["vertices"]); x, y = V[:, 0], V[:, 1]; return 0.5 * abs(float(_np.sum(x * _np.roll(y, -1) - _np.roll(x, -1) * y)))
def extent(cs): V = _np.array(cs["vertices"]); return float(_np.ptp(V[:, 0])), float(_np.ptp(V[:, 1]))
check("沒有 geometry → server_config 沒有 custom_solids（舊行為不變）", "custom_solids" not in resolve(BASE)[0]["env"]["server_config"])
G = {"solids": [{"name": "p", "shape": "circle", "center_m": [20.0, 2.0], "radius_m": 0.5}, {"name": "b", "shape": "box", "center_m": [10.0, 2.25], "width_m": 0.6, "length_m": 2.0},
                {"name": "e", "shape": "ellipse", "center_m": [30.0, 2.0], "rx_m": 1.0, "ry_m": 0.4, "angle_deg": 0}]}
cs = cs_of(gvar(G))
check("三個障礙物 → 3 個 custom_solids（kind=obstacle）；機箱陣列照舊存在", len(cs) == 3 and all(q["kind"] == "obstacle" for q in cs) and resolve(gvar(G))[0]["env"]["server_config"]["n_rows"] == 1)
check("position = 中心（公尺 / Δx = 格）：圓 (20,2)m → (200,20)、方塊 (10,2.25)m → (100,22.5)", _np.allclose(cs[0]["position"], [200, 20], atol=1e-3) and _np.allclose(cs[1]["position"], [100, 22.5], atol=1e-3))
check("頂點是相對於質心（質心 ≈ 0）", all(_np.allclose(_np.mean(_np.array(q["vertices"]), axis=0), 0, atol=0.2) for q in cs))
check("圓的面積 = π r²/Δx² = 78.54 格²（誤差 < 1e-4）", abs(area_cells(cs[0]) / (math.pi * 25) - 1) < 1e-4)
check("方塊：x 方向 = width = 6 格、y 方向 = length = 20 格", _np.allclose(extent(cs[1]), [6, 20], atol=1e-4))
ex = extent(cs_of(gvar({"solids": [{"shape": "box", "center_m": [10, 2.25], "width_m": 0.6, "length_m": 2.0, "angle_deg": 90}]}))[0])
check("方塊 angle_deg = 90：x、y 範圍對調（20 × 6）", _np.allclose(ex, [20, 6], atol=1e-3), str(ex))
pg = cs_of(gvar({"solids": [{"shape": "polygon", "vertices_m": [[0, 0], [2, 0], [2, 1], [0, 1]], "origin_m": [5.0, 1.5]}]}))[0]
check("polygon：頂點相對於 origin_m；2×1 m → 質心 (6,2) m、面積 200 格²", _np.allclose(pg["position"], [60, 20], atol=1e-4) and abs(area_cells(pg) - 200) < 1e-3)
pa = cs_of(gvar({"solids": [{"shape": "polygon", "vertices_m": [[0, 0], [2, 0], [2, 1], [0, 1]], "origin_m": [5.0, 1.5], "angle_deg": 90}]}))[0]
check("polygon：angle_deg 繞 origin_m 旋轉（2×1 → 1×2；質心 (4.5,2.5) m = (45,25) 格）", _np.allclose(extent(pa), [10, 20], atol=1e-3) and _np.allclose(pa["position"], [45, 25], atol=1e-3), str(pa["position"]))
rg = cs_of(gvar({"domain": {"solid_regions": [{"name": "r", "shape": "polygon", "vertices_m": [[30.0, 2.0], [50.0, 2.0], [50.0, 6.0], [30.0, 6.0]]}]}}))
w_reg = resolve(gvar({"domain": {"solid_regions": [{"shape": "polygon", "vertices_m": [[30.0, 2.0], [50.0, 2.0], [50.0, 6.0], [30.0, 6.0]]}]}}))[2]
check("domain.solid_regions → kind=region；可以超出計算域（x 到 50 m > 45 m）而不警告", len(rg) == 1 and rg[0]["kind"] == "region" and not has(w_reg, "超出"))
w_part = resolve(gvar({"solids": [{"shape": "circle", "center_m": [44.8, 2.0], "radius_m": 0.5}]}))[2]
check("障礙物部分超出計算域 → 警告；完全在外面 → 報錯", has(w_part, "超出或貼到") and raises_cfg(gvar({"solids": [{"shape": "circle", "center_m": [60.0, 2.0], "radius_m": 0.5}]})))
# 沒有機箱
ns = gvar(G, servers=None); o_ns = resolve(ns)[0]["env"]["server_config"]
check("不寫 servers + 有 geometry → n_rows = n_cols = 0、仍有 custom_solids", o_ns["n_rows"] == 0 and o_ns["n_cols"] == 0 and len(o_ns["custom_solids"]) == 3)
check("n_rows = 0 + 有 geometry → 也算沒有機箱", resolve(gvar(G, servers={**BASE["physical"]["servers"], "n_rows": 0}))[0]["env"]["server_config"]["n_rows"] == 0)
c_ns = copy.deepcopy(BASE); c_ns["physical"].pop("servers")
check("沒有 servers 也沒有 geometry → 報錯；n_rows = 0 但沒有 geometry → 報錯", raises_cfg(c_ns) and raises_cfg(variant(physical__servers={**BASE["physical"]["servers"], "n_rows": 0})))
check("沒有機箱時，Re 的特徵長度 server_length → 改用房高並警告", has(resolve(gvar(G, servers=None, Re_length="server_length"))[2], "改用房高"))
rr = resolve(gvar(G, servers=None))
from physical_config import format_report
check("報告：沒有機箱時印出「沒有機箱陣列」與幾何摘要", "沒有機箱陣列" in format_report(rr[1], rr[2]) and len(rr[1].get("geometry", [])) == 3)
# 輸入錯誤
badg = {
  "未知的 shape": {"solids": [{"shape": "star", "center_m": [1, 1]}]}, "拼錯欄位（radius）": {"solids": [{"shape": "circle", "center_m": [5, 2], "radius": 0.5}]},
  "缺 center_m": {"solids": [{"shape": "circle", "radius_m": 0.5}]}, "半徑 ≤ 0": {"solids": [{"shape": "circle", "center_m": [5, 2], "radius_m": 0.0}]},
  "比 1/4 格還小": {"solids": [{"shape": "circle", "center_m": [5, 2], "radius_m": 0.01}]}, "多邊形少於 3 點": {"solids": [{"shape": "polygon", "vertices_m": [[0, 0], [1, 1]]}]},
  "多邊形含 NaN": {"solids": [{"shape": "polygon", "vertices_m": [[0, 0], [1, 0], [float("nan"), 1]]}]}, "檔案不存在（mask）": {"solids": [{"shape": "mask", "file": "/no/such.png", "size_m": [1, 1], "center_m": [5, 2]}]},
  "檔案不存在（svg）": {"solids": [{"shape": "svg", "file": "/no/such.svg", "center_m": [5, 2]}]}, "檔案不存在（stl）": {"solids": [{"shape": "stl", "file": "/no/such.stl", "slice_z": 0.0, "center_m": [5, 2]}]},
  "anchor 寫錯": {"solids": [{"shape": "svg", "file": "/no/such.svg", "center_m": [5, 2], "anchor": "middle"}]}, "geometry 有未知欄位": {"solid": []}, "domain 有未知欄位": {"domain": {"holes": []}},
  "center_m 不是兩個數": {"solids": [{"shape": "circle", "center_m": [5], "radius_m": 0.5}]},
}
failed = [k for k, g in badg.items() if not raises_cfg(gvar(g))]
check(f"幾何的輸入錯誤都會報錯（{len(badg)} 種）", not failed, "沒報錯的：" + str(failed) if failed else "")
# 警告
bowtie = {"solids": [{"shape": "polygon", "vertices_m": [[1, 1], [2, 2], [2, 1], [1, 2]]}]}
check("自交的多邊形 → 警告", has(resolve(gvar(bowtie))[2], "互相交叉"))
t = _np.linspace(0, 2 * math.pi, 600, endpoint=False)
circ600 = [[5 + math.cos(a), 2 + math.sin(a)] for a in _np.linspace(0, 2 * math.pi, 600, endpoint=False)]
check("頂點超過 400 個 → 效能警告", has(resolve(gvar({"solids": [{"shape": "polygon", "vertices_m": circ600}]}))[2], "頂點"))
many = {"solids": [{"shape": "box", "center_m": [1.0 + 0.5 * k, 1.0 + 0.3 * (k % 3)], "width_m": 0.2, "length_m": 0.2} for k in range(70)]}
check("自訂固體超過 64 個 → 警告；超過 400 個 → 報錯", has(resolve(gvar(many))[2], "自訂固體有") and raises_cfg(gvar({"solids": [{"shape": "box", "center_m": [0.6 + 0.1 * (k % 440), 1.0 + 0.3 * (k // 440)], "width_m": 0.1, "length_m": 0.1} for k in range(401)]})))
# 檔案類形狀（臨時檔案；相對路徑以 base_dir 為基準）
tmpd = _tf.mkdtemp()
svg_txt = '<svg xmlns="http://www.w3.org/2000/svg"><rect x="0" y="0" width="20" height="10"/></svg>'
open(os.path.join(tmpd, "r.svg"), "w").write(svg_txt)
sv = cs_of(gvar({"solids": [{"shape": "svg", "file": "r.svg", "scale_m_per_unit": 0.1, "center_m": [10.0, 3.0]}]}), base_dir=tmpd)
check("svg：相對路徑以 base_dir 為基準；20×10 單位 × 0.1 m = 2×1 m → 200 格²、中心 (10,3) m", len(sv) == 1 and abs(area_cells(sv[0]) - 200) < 1e-3 and _np.allclose(sv[0]["position"], [100, 30], atol=1e-3))
def box_tris(x0, x1, y0, y1, z0, z1):
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return [[v[i] for i in tri] for tri in f]
open(os.path.join(tmpd, "b.stl"), "w").write("solid t\n" + "".join("facet normal 0 0 0\n outer loop\n" + "".join(f"  vertex {a} {b} {c}\n" for a, b, c in t_) + " endloop\nendfacet\n" for t_ in box_tris(0, 4, 0, 1, 0, 2)) + "endsolid t\n")
st = cs_of(gvar({"solids": [{"shape": "stl", "file": "b.stl", "slice_z": 1.0, "unit_m": 0.5, "center_m": [10.0, 3.0]}]}), base_dir=tmpd)
check("stl：長方體 4×1×2 單位（×0.5 m）在 z=1 的截面 = 2×0.5 m → 100 格²", len(st) == 1 and abs(area_cells(st[0]) - 100) < 1e-3)
try:
    import cv2
    img = _np.full((100, 200), 255, _np.uint8); img[20:70, 40:80] = 0; cv2.imwrite(os.path.join(tmpd, "m.png"), img)
    mk = cs_of(gvar({"solids": [{"shape": "mask", "file": "m.png", "size_m": [4.0, 2.0], "center_m": [10.0, 3.0]}]}), base_dir=tmpd)
    check("mask（障礙物）：黑色 40×50 px = 0.8×1.0 m → 約 80 格²（誤差 < 3%）；質心 = 圖中心 (10,3) m + 圖內偏移 (−0.8, +0.1) m = (92, 31) 格", len(mk) == 1 and abs(area_cells(mk[0]) / 80 - 1) < 0.03 and _np.allclose(mk[0]["position"], [92, 31], atol=0.6), f"面積 {area_cells(mk[0]):.1f}、質心 {mk[0]['position']}")
    corner = _np.full((100, 200), 255, _np.uint8); corner[0:50, 100:200] = 0; cv2.imwrite(os.path.join(tmpd, "d.png"), corner)
    dm = cs_of(gvar({"domain": {"mask": {"file": "d.png"}}}), base_dir=tmpd)
    Pm = _np.array(dm[0]["vertices"]) + _np.array(dm[0]["position"]); lo, hi = Pm.min(0), Pm.max(0)
    check("domain.mask：整張圖對應整個計算域；右上角黑色 → 1 個 region；左緣 x≈225、下緣 y≈22.5（格），右緣與上緣延伸到計算域（450×45 格）外面",
          len(dm) == 1 and dm[0]["kind"] == "region" and abs(lo[0] - 225) < 3 and abs(lo[1] - 22.5) < 1.5 and hi[0] > 450 and hi[1] > 45, f"x ∈ [{lo[0]:.1f}, {hi[0]:.1f}]、y ∈ [{lo[1]:.1f}, {hi[1]:.1f}]")
    white = _np.full((100, 200), 255, _np.uint8); cv2.imwrite(os.path.join(tmpd, "white.png"), white)
    def mask_cfg(fname, **extra): return gvar({"solids": [{"shape": "mask", "file": os.path.join(tmpd, fname), "size_m": [4.0, 2.0], "center_m": [10.0, 3.0], **extra}]})
    check("mask（對照組）：同樣的呼叫用正確的圖與參數會成功", not raises_cfg(mask_cfg("m.png")))
    check("mask：整張圖都是背景 → 報錯（沒有找到輪廓），不是悄悄變成「沒有固體」", raises_cfg(mask_cfg("white.png")))
    check("mask：min_area_cells 大到濾掉所有輪廓 → 報錯", raises_cfg(mask_cfg("m.png", min_area_cells=1e9)))
    check("mask：solid_is 寫錯 → 報錯", raises_cfg(mask_cfg("m.png", solid_is="gray")))
except ImportError:
    print("[INFO] 沒有 opencv，略過 mask 的解析器測試")

print(f"\n{'全部通過' if not fails else '失敗：' + ', '.join(fails)}")
sys.exit(1 if fails else 0)

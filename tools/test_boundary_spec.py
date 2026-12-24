"""Unit tests for envs/lbm_datacenter/boundary_spec.py（不需要 GPU、不需要 MuJoCo）。
usage: python tools/test_boundary_spec.py        （放在 tools/，它靠資料夾名稱找 repo 根目錄）"""
import importlib.util, math, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1] if pathlib.Path(__file__).parent.name == "tools" else pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("boundary_spec", ROOT / "envs" / "lbm_datacenter" / "boundary_spec.py")
bs = importlib.util.module_from_spec(spec); sys.modules["boundary_spec"] = bs; spec.loader.exec_module(bs)
fails = []
def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"：{msg}" if msg else "")); 
    if not ok: fails.append(name)
def close(a, b, t=1e-12): return abs(a - b) <= t
def raises(fn):
    try: fn()
    except bs.BoundarySpecError: return True
    return False

# ── 時間函數 ──
g = bs.gain_at
check("constant / None = 1", g(None, 123) == 1.0 and g({"type": "constant"}, 5) == 1.0)
r = {"type": "ramp", "steps": 500}
check("ramp：0、250、500、1000 → 0、0.5、1、1", [g(r, s) for s in (0, 250, 500, 1000)] == [0.0, 0.5, 1.0, 1.0])
sm = {"type": "smoothstep", "steps": 400}
check("smoothstep：0、100、200、400 → 0、0.15625、0.5、1", close(g(sm, 0), 0) and close(g(sm, 100), 0.15625) and close(g(sm, 200), 0.5) and close(g(sm, 400), 1.0))
sn = {"type": "sine", "period_steps": 400, "amplitude": 0.2, "phase": 0.0}
check("sine：g = 1 + a·sin(2πs/P)", close(g(sn, 0), 1.0) and close(g(sn, 100), 1.2) and close(g(sn, 300), 0.8))
sp = {"type": "sine", "period_steps": 400, "amplitude": 0.2, "phase": math.pi / 2}
check("sine：相位 ≠ 0（相位 π/2：g(0)=1.2、g(200)=0.8；相位 0.7：g(100)=1+0.2·cos0.7）",
      close(g(sp, 0), 1.2) and close(g(sp, 200), 0.8) and close(g({**sn, "phase": 0.7}, 100), 1.0 + 0.2 * math.cos(0.7)))
sq = {"type": "square", "period_steps": 100, "duty": 0.25, "low": 0.1}
check("square：前 25% 為 1，其餘為 low", [g(sq, s) for s in (0, 24, 25, 99, 100, 124, 125)] == [1.0, 1.0, 0.1, 0.1, 1.0, 1.0, 0.1])
pl = {"type": "pulse", "start_steps": 100, "end_steps": 200}
check("pulse：[100,200) 為 1，其餘為 0", [g(pl, s) for s in (0, 99, 100, 199, 200, 999)] == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
tb = {"type": "table", "points": [[0, 0.0], [100, 1.0], [300, 0.5]]}
check("table：線性內插、兩端夾住", close(g(tb, 50), 0.5) and close(g(tb, 200), 0.75) and close(g(tb, -10), 0.0) and close(g(tb, 999), 0.5))

# ── 擾動（與 Kármán 環境的公式一致：sin(2πs/P + phase)，active_steps 之後為 0）──
pert = {"amplitude": [0.0, 0.002144], "period_steps": 336, "phase": 0.3}
ax, ay = bs.perturbation_at(pert, 100)
check("perturbation = amplitude·sin(2πs/P + phase)", close(ax, 0.0) and close(ay, 0.002144 * math.sin(2 * math.pi * 100 / 336 + 0.3)))
check("perturbation 在 active_steps 之後是 0", bs.perturbation_at({**pert, "active_steps": 50}, 100) == (0.0, 0.0) and bs.perturbation_at({**pert, "active_steps": 150}, 100)[1] != 0.0)

# ── values_at ──
NX, NY = 451, 46
S = {"left": [{"nodes": [0, 1], "kind": "wall"},
              {"nodes": [1, 23], "kind": "wall", "value": [0.01, 0.0]},
              {"nodes": [23, 45], "kind": "inlet", "value": [0.0536, 0.0], "gain": {"type": "ramp", "steps": 1000}, "perturbation": pert},
              {"nodes": [45, 46], "kind": "wall"}],
     "right": [{"nodes": [0, 1], "kind": "wall"}, {"nodes": [1, 23], "kind": "pressure_outlet", "value": [1.0, 0.0]},
               {"nodes": [23, 45], "kind": "free_slip"}, {"nodes": [45, 46], "kind": "wall"}]}
T = bs.BoundaryTimeline(S, NX, NY)
v = T.values_at("left", 500)
check("inlet：value×gain + perturbation", close(v[2][3][0], 0.0536 * 0.5) and close(v[2][3][1], 0.002144 * math.sin(2 * math.pi * 500 / 336 + 0.3)) and v[2][2] == 0)
check("moving wall：value 當作牆速度；一般 wall 為 0", v[1][3] == (0.01, 0.0) and v[0][3] == (0.0, 0.0) and v[1][2] == 0)
w = T.values_at("right", 0)
check("pressure_outlet → code 2、value=(rho,0)；free_slip → code 3；outlet/free_slip 速度為 0", w[1][2] == 2 and w[1][3] == (1.0, 0.0) and w[2][2] == 3 and w[2][3] == (0.0, 0.0))
check("kind → code：wall/inlet=0、outlet=1、pressure_outlet=2、free_slip=3", bs.KIND_CODE == {"wall": 0, "inlet": 0, "outlet": 1, "pressure_outlet": 2, "free_slip": 3})
check("time_dependent / uses_free_slip 旗標", T.time_dependent and T.uses_free_slip and not bs.BoundaryTimeline({"right": [{"nodes": [1, 5], "kind": "outlet"}]}, NX, NY).time_dependent)

# ── 驗證（錯誤要報出來，不能悄悄忽略）──
def tl(spec): return lambda: bs.BoundaryTimeline(spec, NX, NY)
check("未知的邊 → 報錯", raises(tl({"north": []})))
check("未知的 kind → 報錯", raises(tl({"left": [{"nodes": [1, 5], "kind": "magic"}]})))
check("節點超出範圍 → 報錯", raises(tl({"left": [{"nodes": [1, 47], "kind": "wall"}]})) and raises(tl({"top": [{"nodes": [1, 452], "kind": "wall"}]})))
check("i0 ≥ i1（空的分段）→ 報錯", raises(tl({"left": [{"nodes": [5, 5], "kind": "wall"}]})))
check("同一條邊分段重疊 → 報錯", raises(tl({"left": [{"nodes": [1, 10], "kind": "wall"}, {"nodes": [9, 20], "kind": "inlet", "value": [0.1, 0]}]})))
check("gain 用在 outlet → 報錯", raises(tl({"right": [{"nodes": [1, 5], "kind": "outlet", "gain": {"type": "ramp", "steps": 10}}]})))
check("perturbation 用在 wall → 報錯", raises(tl({"left": [{"nodes": [1, 5], "kind": "wall", "perturbation": pert}]})))
check("gain 型別未知／參數錯 → 報錯", all(raises(tl({"left": [{"nodes": [1, 5], "kind": "inlet", "value": [0.1, 0], "gain": gg}]})) for gg in
      ({"type": "zigzag"}, {"type": "ramp"}, {"type": "sine", "period_steps": 0}, {"type": "square", "period_steps": 10, "duty": 1.5},
       {"type": "pulse", "start_steps": 5, "end_steps": 5}, {"type": "table", "points": [[0, 0], [0, 1]]}, {"type": "table", "points": []})))

# ── apply：只在值改變時才寫入、寫到每個 flow ──
class Fake:
    def __init__(self): self.calls = []
    def set_bc_segments(self, edge, segs): self.calls.append((edge, tuple(segs)))
f1, f2 = Fake(), Fake()
S2 = {"left": [{"nodes": [1, 20], "kind": "inlet", "value": [0.05, 0.0], "gain": {"type": "ramp", "steps": 100}}],
      "right": [{"nodes": [1, 20], "kind": "pressure_outlet", "value": [1.0, 0.0]}]}
T2 = bs.BoundaryTimeline(S2, NX, NY)
T2.apply([f1, f2], 0)
check("第一次 apply：每個 flow、每條邊各寫一次", len(f1.calls) == 2 and len(f2.calls) == 2)
T2.apply([f1, f2], 0)
check("同一步再 apply：不重複寫入", len(f1.calls) == 2)
T2.apply([f1, f2], 50)
check("時間改變：只有隨時間變化的那條邊（left）重寫", len(f1.calls) == 3 and f1.calls[-1][0] == "left" and close(f1.calls[-1][1][0][3][0], 0.025))
T2.apply([f1, f2], 500); T2.apply([f1, f2], 600)
check("ramp 結束後值不再變：不重複寫入", len(f1.calls) == 4)
check("與 Kármán 的 inlet_perturbation 等價：base + amplitude·sin", close(bs.BoundaryTimeline({"left": [{"nodes": [1, 20], "kind": "inlet", "value": [0.0536, 0.0], "perturbation": {"amplitude": [0.0, 0.002144], "period_steps": 336, "phase": 0.0}}]}, NX, NY).values_at("left", 84)[0][3][1], 0.002144 * math.sin(2 * math.pi * 84 / 336)))
print(f"\n{'全部通過' if not fails else '失敗：' + ', '.join(fails)}")
sys.exit(1 if fails else 0)

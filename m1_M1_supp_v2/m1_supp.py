#!/usr/bin/env python3
"""M1 補做實驗（12/29 報告用）：同一組指令、同一種對齊方式，依你 E1.5.5 實際跑過的流程。

放在  ~/OpenFOAM/luminer-14/run/  底下，用 dreamer 環境執行（要能找到 foamRun、blockMesh）：
  python m1_supp.py --list                 看有哪些任務與預估量
  python m1_supp.py time --dry-run         只印出指令，不執行
  python m1_supp.py time                   運算時間（n = 60、120，兩邊各量一次牆鐘時間）
  python m1_supp.py k120                   n = 120 重測夾制與 KEEP
  python m1_supp.py u025                   U_LBM = 0.025（檢驗出流延遲是否來自弱可壓縮）
  python m1_supp.py n240                   n = 240（最重，約 n = 120 的 8 倍運算量）
  python m1_supp.py stab                   Re 範圍：ν 掃描，兩邊各自是否發散

每個任務結束後自動執行 compare_aligned.py，輸出存成 m1_compare_<標籤>.txt；
牆鐘時間與硬體資訊存在 m1_timing.jsonl。已經跑完的案例會跳過，要重跑加 --force。

對齊規則（和 E1.5.5 相同）：格距 Δx、Δt = u_lbm·Δx / 2.68、ν、入口終速 2.68 m/s、smoothstep 升速 1 s、
物理時間 6.84079602 s，入口補成 n 個節點（--inlet-extra 0.5）。
"""
import argparse, json, os, pathlib, platform, shutil, subprocess, sys, time

LBM_DIR = pathlib.Path("/mnt/c/junior-1/VMlab/OpenHOMELBM")      # tools/lbm_hotaisle.py 所在
def find_run_dir():
    here = pathlib.Path(__file__).resolve().parent
    for d in (here, here.parent, pathlib.Path.cwd()):
        if (d / "make_foam_case.py").exists(): return d
    sys.exit("找不到 make_foam_case.py：請把這幾個檔案放在你的 run/ 資料夾（和 make_foam_case.py、compare_aligned.py 同一層）再執行")
RUN_DIR = find_run_dir()                                          # make_foam_case.py、foam_dynamic.py、compare_aligned.py 所在
PY = sys.executable
U_PHYS, T_END, DX60, DT60 = 2.68, 6.84079602, 0.03666666667, 6.84079602e-4   # n = 60、u_lbm = 0.05 的格距與 Δt
PROBES = "1.6868,1.3193;0.8434,1.3193;1.6868,2.4186;0.33,1.0627"

def grid(n, u_lbm=0.05):
    dx = DX60 * 60 / n
    dt = u_lbm * dx / U_PHYS                     # 與 E1.5.5 一致：n = 60 → 6.8408e-4、n = 120 → 3.4204e-4
    return dx, dt

def hw():
    d = {"host": platform.node(), "cpu": platform.processor() or platform.machine(), "python": sys.version.split()[0]}
    try:
        d["cpu"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
        d["cores"] = os.cpu_count()
    except Exception: pass
    try: d["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception: d["gpu"] = None
    return d

def log_time(rec):
    rec.update(hw()); rec["when"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(RUN_DIR / "m1_timing.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def sh(cmd, cwd, env=None, logf=None, dry=False, what=""):
    print(f"\n$ {' '.join(map(str, cmd))}   （在 {cwd}）", flush=True)
    if dry: return 0, 0.0
    e = os.environ.copy()
    for k, v in (env or {}).items():
        if v is None: e.pop(k, None)
        else: e[k] = v
    t0 = time.perf_counter()
    with open(logf, "w", encoding="utf-8") if logf else open(os.devnull, "w") as lf:
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=e, stdout=lf, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    print(f"   結束碼 {r.returncode}，牆鐘 {wall:.1f} s" + (f"（log：{logf}）" if logf else ""), flush=True)
    return r.returncode, wall

def run_lbm(out, n, nu=0.01, u_lbm=0.05, tmax=T_END, snap=0, clamp=False, keep=0.8, a=None, tag=""):
    if (RUN_DIR / f"{out}.npz").exists() and not a.force: print(f"[略過] {out}.npz 已存在"); return True
    if (LBM_DIR / f"{out}.npz").exists() and not a.force and not a.dry_run:          # 上次已跑完，只是還沒複製過來
        for f in (f"{out}.npz", f"{out}_snaps.npz"):
            if (LBM_DIR / f).exists(): shutil.copy2(LBM_DIR / f, RUN_DIR / f)
        print(f"[略過] {out}.npz 已在 {LBM_DIR}，已複製到 {RUN_DIR}"); return True
    # 工作設定 = 不夾制（HOME_OUTFLOW_ONLY=0）+ KEEP；夾制 = 不設 HOME_OUTFLOW_ONLY（None＝連 shell 裡原本的值也移除，回到原版行為）
    env = {"HOME_BULK_KEEP": str(keep), "HOME_OUTFLOW_ONLY": None if clamp else "0"}
    cmd = [PY, "tools/lbm_hotaisle.py", "--n-inlet", n, "--inlet-extra", 0.5, "--exact-coords", "--u-lbm", u_lbm, "--nu", nu,
           "--ramp-type", "smoothstep", "--ramp-s", 1.0, "--max-time-s", f"{tmax:.8f}", "--tol", 0, "--window", 2000, "--series-every", 10, "--out", out]
    if snap: cmd += ["--snap-every", snap]
    rc, wall = sh(cmd, LBM_DIR, env, RUN_DIR / f"{out}.lbm.log", a.dry_run)
    if a.dry_run: return True
    for f in (f"{out}.npz", f"{out}_snaps.npz"):
        if (LBM_DIR / f).exists(): shutil.copy2(LBM_DIR / f, RUN_DIR / f)
    ok = rc == 0 and (RUN_DIR / f"{out}.npz").exists()
    if ok:                                          # 序列裡有 NaN 或密度離 1 太遠，也算發散
        import numpy as np
        S = np.load(RUN_DIR / f"{out}.npz")["series"]; ok = bool(np.all(np.isfinite(S)) and abs(S[-1, 4] - 1) < 0.5)
    log_time({"task": tag, "solver": "LBM", "out": out, "n": n, "nu": nu, "u_lbm": u_lbm, "steps": round(tmax / grid(n, u_lbm)[1]), "rc": rc,
              "wall_s": round(wall, 2), "clamp": clamp, "keep": keep, "ok": ok})
    return ok

def run_foam(case, n, nu=0.01, u_lbm=0.05, tmax=T_END, snap=0, a=None, tag=""):
    c = RUN_DIR / case
    if (c / "log.foamRun").exists() and not a.force: print(f"[略過] {case} 已跑過"); return True
    dx, dt = grid(n, u_lbm)
    if c.exists() and not a.dry_run:
        if not a.force: print(f"[停止] {case} 已存在但沒有 log.foamRun（可能是你之前的案例）。不會刪除；確定要覆蓋請加 --force，或換名"); return False
        shutil.rmtree(c)
    steps = round(tmax / dt)
    if sh([PY, "make_foam_case.py", "--out", case, "--mode", "transient", "--dx", f"{dx:.12g}", "--end-time", f"{tmax:.8f}", "--dialect", "foundation",
           "--div-scheme", "linearUpwind", "--nu", nu], RUN_DIR, dry=a.dry_run)[0]: return False
    fd = [PY, "foam_dynamic.py", case, "--ramp-s", 1.0, "--dt", f"{dt:.9e}", "--end-time", f"{tmax:.8f}", "--every", 10, "--probes", PROBES]
    if snap: fd += ["--write-steps", snap]
    if sh(fd, RUN_DIR, dry=a.dry_run)[0]: return False
    if sh(["blockMesh"], c, logf=c / "log.blockMesh" if not a.dry_run else None, dry=a.dry_run)[0]: return False
    rc, wall = sh(["foamRun"], c, logf=c / "log.foamRun" if not a.dry_run else None, dry=a.dry_run)
    if a.dry_run: return True
    txt = (c / "log.foamRun").read_text(errors="ignore").lower()
    bad = rc != 0 or " nan" in txt or "floating point exception" in txt
    log_time({"task": tag, "solver": "OpenFOAM", "case": case, "n": n, "nu": nu, "u_lbm_equiv": u_lbm, "steps": steps, "rc": rc, "wall_s": round(wall, 2), "diverged": bad})
    return not bad

def compare(tag, lbm, foam, a, snaps=True):
    if a.dry_run: return
    cmd = [PY, "compare_aligned.py", "--lbm", f"{lbm}.npz", "--foam", foam, "--ramp-s", 1.0, "--png", f"m1_compare_{tag}.png"]
    if snaps and (RUN_DIR / f"{lbm}_snaps.npz").exists(): cmd += ["--snaps", f"{lbm}_snaps.npz"]
    sh(cmd, RUN_DIR, logf=RUN_DIR / f"m1_compare_{tag}.txt")

# ───────── 任務 ─────────
def t_time(a):      # 運算時間：不改任何設定，只量牆鐘時間（n = 60、120）
    for n in (60, 120):
        ok1 = run_lbm(f"time{n}_lbm", n, a=a, tag="time"); ok2 = run_foam(f"time{n}_foam", n, a=a, tag="time")
        if ok1 and ok2: compare(f"time{n}", f"time{n}_lbm", f"time{n}_foam", a, snaps=False)

def t_k120(a):      # n = 120：夾制 + KEEP 0（原版）、夾制 + KEEP 0.8；不夾制 + KEEP 0.8 就是既有的 al120_lbm_ie5
    snap = 5000
    ok = run_foam("al120_foam", 120, a=a, tag="k120", snap=snap) if not (RUN_DIR / "al120_foam").exists() else True
    for name, clamp, keep in (("al120_lbm_ie5_ctl", True, 0.0), ("al120_lbm_ie5_k8clamp", True, 0.8)):
        if run_lbm(name, 120, snap=snap, clamp=clamp, keep=keep, a=a, tag="k120"): compare(name, name, "al120_foam", a)

def t_u025(a):      # n = 60、U_LBM = 0.025（Δt 減半、Ma 減半），OpenFOAM 同步用 Δt = 3.42e-4
    ok1 = run_lbm("al_lbm_ie5_u025", 60, u_lbm=0.025, snap=5000, a=a, tag="u025"); ok2 = run_foam("al_foam_u025", 60, u_lbm=0.025, snap=5000, a=a, tag="u025")
    if ok1 and ok2: compare("u025", "al_lbm_ie5_u025", "al_foam_u025", a)
    elif not ok1: print("⚠ LBM 沒有跑完：τ 約 0.5076，可能不穩定；這本身就是結果（記在表裡的穩定性）")

def t_n240(a):      # n = 240；快照每 10000 步一張（共 4 張），避免檔案太大
    ok1 = run_lbm("al240_lbm_ie5", 240, snap=10000, a=a, tag="n240"); ok2 = run_foam("al240_foam", 240, snap=10000, a=a, tag="n240")
    if ok1 and ok2: compare("n240", "al240_lbm_ie5", "al240_foam", a)

def t_stab(a):      # Re 範圍：n = 60，只跑到 3 s，兩邊各自 ν 掃描；Re = 2.68×3.41/ν
    rows = []
    for nu in (0.01, 0.005, 0.002, 0.001):
        ok1 = run_lbm(f"stab_lbm_nu{nu}", 60, nu=nu, tmax=3.0, a=a, tag="stab"); ok2 = run_foam(f"stab_foam_nu{nu}", 60, nu=nu, tmax=3.0, a=a, tag="stab")
        rows.append({"nu": nu, "Re": round(U_PHYS * 3.41 / nu), "LBM穩定": ok1, "OpenFOAM穩定": ok2})
    if not a.dry_run:
        (RUN_DIR / "m1_stab.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(rows, ensure_ascii=False, indent=1))

TASKS = {"time": (t_time, "n = 60、120 各跑兩邊，量牆鐘時間", "約為你 E1.5.5 原本兩個案例的總時間"),
         "k120": (t_k120, "n = 120 夾制 + KEEP 0、夾制 + KEEP 0.8（兩次 LBM）", "每次約等於 al120_lbm 的時間"),
         "u025": (t_u025, "n = 60、U_LBM = 0.025（LBM 與 OpenFOAM 各一次，步數 ×2）", "約 n = 120 的一半運算量"),
         "n240": (t_n240, "n = 240（LBM 與 OpenFOAM 各一次，40000 步、網格 ×4）", "約 n = 120 的 8 倍，最重，建議最後跑"),
         "stab": (t_stab, "ν = 0.01、0.005、0.002、0.001，n = 60，跑到 3 s", "四組、每組兩邊各一次短跑；發散會提早結束")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("task", nargs="?", choices=list(TASKS) + ["all"]); ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    if a.list or not a.task:
        for k, (_, d, c) in TASKS.items(): print(f"{k:6s} {d}\n       量：{c}")
        sys.exit(0)
    if not a.dry_run:
        for need in ("foamRun", "blockMesh"):
            if not shutil.which(need): sys.exit(f"找不到 {need}：請先在這個 shell 載入 OpenFOAM（和你平常跑 run_e155_movie.py 時一樣）")
        if not (LBM_DIR / "tools" / "lbm_hotaisle.py").exists(): sys.exit(f"找不到 {LBM_DIR}/tools/lbm_hotaisle.py：請改檔案開頭的 LBM_DIR")
    for t in (["time", "k120", "u025", "n240"] if a.task == "all" else [a.task]): print(f"\n===== 任務 {t} ====="); TASKS[t][0](a)

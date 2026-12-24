#!/usr/bin/env python3
"""把 compare_aligned.py 的輸出、m1_timing.jsonl、m1_stab.json 整理成 12/29 要用的兩張表：
  表 1  對齊／無法對齊的參數      表 2  LBM vs OpenFOAM 結果（row = 項目，column = LBM、OpenFOAM、差）
輸出：m1_table.md、m1_table1.csv、m1_table2.csv，以及 m1_table.png（有中文字型才畫）。

先把 n = 60、120 的 compare 輸出存起來（只需做一次，既有結果）：
  python m1_table.py --make-base
之後跑完 m1_supp.py 的任務，再執行：
  python m1_table.py
缺的資料會寫「待補」，不會亂填。
"""
import argparse, csv, json, pathlib, re, subprocess, sys
def find_run_dir():
    here = pathlib.Path(__file__).resolve().parent
    for d in (here, here.parent, pathlib.Path.cwd()):
        if (d / "make_foam_case.py").exists(): return d
    sys.exit("找不到 make_foam_case.py：請把這幾個檔案放在你的 run/ 資料夾（和 make_foam_case.py、compare_aligned.py 同一層）再執行")
RUN = find_run_dir()
NUM = r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"

def parse_compare(path):
    r = {}
    if not path.exists(): return r
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(rf"^(入流|天花板出流) \(m²/s\)\s+({NUM})\s+({NUM})\s+({NUM})\s+(\d+)%", ln)       # [1b] L、α
        if m: k = "" if m[1] == "入流" else "_ceil"; r["L" + k] = float(m[2]); r["alpha" + k] = float(m[4]); continue
        m = re.match(r"^(入流|天花板出流) \(m²/s\)\s+(.*)$", ln)                                         # [1] 時間序列
        if m:
            v = [float(x) for x in re.findall(NUM, m[2])]
            if len(v) >= 10:
                k = "in" if m[1] == "入流" else "ceil"; r[f"{k}_peak_of"] = v[8]; r[f"{k}_peak_lbm"] = v[9]
            continue
        m = re.match(rf"^\s*(\d+)\s+({NUM})\s+({NUM})%\s+({NUM})\s+\(([^)]*)\)\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})", ln)   # [2] 場（取最後一張）
        if m: r.update(field_rel=float(m[3]), field_t=float(m[2]), dp=float(m[9]))
    return r

def timing():
    f = RUN / "m1_timing.jsonl"; out = {}
    if f.exists():
        for ln in f.read_text(encoding="utf-8").splitlines():
            d = json.loads(ln)
            if d.get("task") == "time": out[(d["solver"], d["n"])] = d
    return out

def fmt(x, p="{:.3g}", d="待補"): return d if x is None else p.format(x)

def build():
    t = timing(); cmp_ = {n: parse_compare(RUN / f"m1_compare_n{n}.txt") for n in (60, 120, 240)}
    hw = next(iter(t.values()), {}) if t else {}
    t1 = [["Δx（格距）", "n = 60 → 0.0367 m，n = 120 → 0.0183 m", "同左", "對齊"],
          ["Δt（時間步）", "u_lbm·Δx / 2.68：6.84×10⁻⁴ s（n = 60）", "同左，固定步長", "對齊"],
          ["ν（黏滯係數）", "0.01 m²/s", "0.01 m²/s", "對齊"],
          ["入口終速", "2.68 m/s", "2.68 m/s", "對齊"],
          ["升速", "smoothstep，1 s", "smoothstep，1 s", "對齊"],
          ["幾何與物理時間", "無機箱，寬 3.41 m；6.84 s", "同左", "對齊"],
          ["入口節點數", "補成 n 個（inlet-extra 0.5）", "—", "對齊（通量一致）"],
          ["可壓縮性", "弱可壓縮，Ma = 0.087", "不可壓縮", "無法對齊（降 Ma 只能趨近）"],
          ["壓力的求法", "由密度，p = (ρ − 1)/3", "解壓力方程", "無法對齊"],
          ["體積黏滯 KEEP", "0.8（數值阻尼，非真實物理）", "無", "無法對齊"],
          ["出口條件", "不夾制（回流不強制為 0）", "待查設定檔", "待確認"],
          ["離散格式", "格子 Boltzmann 碰撞 + 遷移", "有限體積 linearUpwind + 暫態格式（待查）", "無法對齊"],
          ["硬體", (f"CPU（Warp）：{hw.get('cpu', '待補')}" if not hw.get("gpu") else f"GPU：{hw['gpu']}"), f"CPU：{hw.get('cpu', '待補')}（核心數待補）", "同一台電腦，皆 CPU"]]
    c60 = cmp_[60]
    t2 = [[f"速度場相對差（n = {n}）", "—", "基準", fmt(cmp_[n].get("field_rel"), "{:.2f}%")] for n in (60, 120, 240)]
    t2 += [["去平均壓力差 rms（n = 60；m²/s²）", "—", "基準", fmt(c60.get("dp"), "{:.2f}")],
           ["入口升速：時間差 L（步）", "—", "—", fmt(c60.get("L"), "{:+.1f}")],
           ["天花板出流：時間差 L（步；n = 60 / 120 / 240）", "—", "—", " / ".join(fmt(cmp_[n].get("L_ceil"), "{:+.1f}", "?") for n in (60, 120, 240))],
           ["天花板出流：振幅比 α（n = 60 / 120 / 240）", "—", "—", " / ".join(fmt(cmp_[n].get("alpha_ceil"), "{:.3f}", "?") for n in (60, 120, 240))],
           ["天花板出流峰值（n = 60；m²/s）", fmt(c60.get("ceil_peak_lbm")), fmt(c60.get("ceil_peak_of")), "—"]]
    for n in (60, 120):
        a, b = t.get(("LBM", n)), t.get(("OpenFOAM", n))
        ratio = f"{a['wall_s'] / b['wall_s']:.2f}×" if a and b and b["wall_s"] else "待補"
        t2.append([f"運算時間（n = {n}，{a['steps'] if a else '?'} 步）", fmt(a and a["wall_s"], "{:.0f} s"), fmt(b and b["wall_s"], "{:.0f} s"), ratio])
    sf = RUN / "m1_stab.json"
    if sf.exists():
        S = json.loads(sf.read_text(encoding="utf-8")); ok = lambda k: max((s["Re"] for s in S if s[k]), default=None)
        t2.append(["穩定性：測試中最高穩定 Re（n = 60）", fmt(ok("LBM穩定"), "{:.0f}"), fmt(ok("OpenFOAM穩定"), "{:.0f}"), "ν = 0.01、0.005、0.002、0.001"])
    else: t2.append(["穩定性：最高穩定 Re（n = 60）", "待補（m1_supp.py stab）", "待補", "—"])
    return t1, t2

def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--make-base", action="store_true"); a = ap.parse_args()
    if a.make_base:
        for n, lbm, foam in ((60, "al_lbm_ie5", "al_foam"), (120, "al120_lbm_ie5", "al120_foam")):
            cmd = [sys.executable, "compare_aligned.py", "--lbm", f"{lbm}.npz", "--snaps", f"{lbm}_snaps.npz", "--foam", foam, "--ramp-s", "1.0"]
            with open(RUN / f"m1_compare_n{n}.txt", "w", encoding="utf-8") as f: subprocess.run(cmd, cwd=RUN, stdout=f, stderr=subprocess.STDOUT)
            print("已存", f"m1_compare_n{n}.txt")
        sys.exit(0)
    t1, t2 = build(); h1 = ["參數", "LBM", "OpenFOAM", "狀態"]; h2 = ["項目", "LBM", "OpenFOAM", "差（LBM 對 OpenFOAM）"]
    (RUN / "m1_table.md").write_text("## 表 1　對齊與無法對齊的參數\n\n" + md(h1, t1) + "\n\n## 表 2　LBM vs OpenFOAM（data center）\n\n" + md(h2, t2) + "\n", encoding="utf-8")
    for nm, h, r in (("m1_table1.csv", h1, t1), ("m1_table2.csv", h2, t2)):
        with open(RUN / nm, "w", newline="", encoding="utf-8-sig") as f: w = csv.writer(f); w.writerow(h); w.writerows(r)
    print((RUN / "m1_table.md").read_text(encoding="utf-8"))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
        have = {f.name for f in fm.fontManager.ttflist}
        cjk = [n for n in ("Noto Sans CJK TC", "Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft JhengHei", "PingFang TC", "WenQuanYi Zen Hei") if n in have]
        if not cjk: print("（沒有中文字型，略過 m1_table.png；sudo apt install fonts-noto-cjk 後清 ~/.cache/matplotlib 再跑）")
        else:
            plt.rcParams["font.sans-serif"] = cjk
            fig, axs = plt.subplots(2, 1, figsize=(15, 0.42 * (len(t1) + len(t2)) + 3), gridspec_kw={"height_ratios": [len(t1) + 1, len(t2) + 1]})
            for ax, h, r, ttl, cw in zip(axs, (h1, h2), (t1, t2), ("對齊與無法對齊的參數", "LBM vs OpenFOAM（data center）"), ([.2, .33, .32, .15], [.34, .17, .17, .32])):
                ax.axis("off"); ax.set_title(ttl, fontsize=15, loc="left"); tb = ax.table(cellText=r, colLabels=h, loc="upper center", cellLoc="left", colWidths=cw)
                tb.auto_set_font_size(False); tb.set_fontsize(11); tb.scale(1, 1.5)
                for (i, j), c in tb.get_celld().items():
                    if i == 0: c.set_facecolor("#0E7C73"); c.set_text_props(color="w")
            fig.tight_layout(); fig.savefig(RUN / "m1_table.png", dpi=130); print("已存 m1_table.png")
    except Exception as e: print("畫表格圖失敗（不影響 md／csv）：", e)

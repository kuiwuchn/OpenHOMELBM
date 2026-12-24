"""共用函式：字型、讀 OpenFOAM 案例（blockMeshDict、各時間資料夾的 U）、內插到規則格點、LBM 結果的讀取。
被 plot_*.py 與 make_flow_video.py 使用，請和它們放在同一個資料夾。
語言：預設中文；若找不到中文字型會自動改英文標籤。強制英文：環境變數 SLIDE_FIG_LANG=en
"""
import os, re, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.tri import Triangulation, LinearTriInterpolator
from scipy.spatial import cKDTree

_CJK = ["Noto Sans CJK TC", "Noto Sans CJK HK", "Noto Sans CJK JP", "Noto Sans CJK SC", "Microsoft JhengHei", "Microsoft YaHei",
        "PingFang TC", "Heiti TC", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "Droid Sans Fallback", "Source Han Sans TW", "AR PL UMing TW"]
def setup_fonts():
    plt.rcParams["axes.unicode_minus"] = False
    if os.environ.get("SLIDE_FIG_LANG", "").lower() == "en": return False
    have = {f.name for f in fm.fontManager.ttflist}
    for n in _CJK:
        if n in have:
            plt.rcParams["font.family"] = [n, "DejaVu Sans"]; return True
    print("（找不到中文字型，圖上的文字改用英文。想用中文：安裝 fonts-noto-cjk，例如 sudo apt install fonts-noto-cjk，再清掉 matplotlib 字型快取 rm -rf ~/.cache/matplotlib）")
    return False
ZH = setup_fonts()
def T(zh, en): return zh if ZH else en

# ── OpenFOAM ──
_NUM = re.compile(r"^[0-9]+(\.[0-9]+)?(e[-+]?[0-9]+)?$")
def numeric_dirs(case, include_zero=False):
    ds = [d for d in os.listdir(case) if _NUM.match(d) and (include_zero or float(d) != 0)]
    return sorted(ds, key=float)

def blockmesh_info(case):
    """回傳 (格心座標 P[n,2]，範圍 (xmin,xmax,ymin,ymax))，格子順序與 OpenFOAM 的 internalField 相同（每個 block：x 最快、再 y）。"""
    t = (pathlib.Path(case) / "system" / "blockMeshDict").read_text(encoding="utf-8", errors="ignore")
    vs = re.search(r"vertices\s*\((.*?)\n\)\s*;", t, re.S)
    verts = [tuple(float(x) for x in m.split()) for m in re.findall(r"\(([^()]*)\)", vs.group(1))]
    P = []
    for m in re.finditer(r"hex\s*\(([^)]*)\)\s*\((\d+)\s+(\d+)\s+(\d+)\)", t):
        v = [int(x) for x in m.group(1).split()]; nx, ny = int(m.group(2)), int(m.group(3))
        xs = verts[v[0]][0] + (np.arange(nx) + 0.5) * (verts[v[1]][0] - verts[v[0]][0]) / nx
        ys = verts[v[0]][1] + (np.arange(ny) + 0.5) * (verts[v[3]][1] - verts[v[0]][1]) / ny
        X, Y = np.meshgrid(xs, ys); P.append(np.c_[X.ravel(), Y.ravel()])
    xs_ = [v[0] for v in verts]; ys_ = [v[1] for v in verts]
    return np.vstack(P), (min(xs_), max(xs_), min(ys_), max(ys_))

def read_U(case, tdir, n):
    """讀某個時間資料夾的 U（ASCII）。uniform 的（例如 0/）回傳全部一樣的值。回傳 (n,3)。"""
    t = open(pathlib.Path(case) / tdir / "U", encoding="utf-8", errors="ignore").read()
    m = re.search(r"internalField\s+uniform\s*\(([^)]*)\)", t)
    if m: return np.tile([float(x) for x in m.group(1).split()], (n, 1))
    m = re.search(r"internalField\s+nonuniform List<vector>\s*\n(\d+)\s*\n\(", t)
    if not m: raise SystemExit(f"{case}/{tdir}/U 不是 ASCII 格式（請確認 writeFormat ascii）")
    k = int(m.group(1)); vals = re.findall(r"\(([^)]*)\)", t[m.end():])[:k]
    return np.array([[float(x) for x in v.split()] for v in vals])

def is_steady(case):
    try: return "steadyState" in (pathlib.Path(case) / "system" / "fvSchemes").read_text(encoding="utf-8", errors="ignore")
    except Exception: return False

class CaseGrid:
    """把 OpenFOAM 格心值內插到規則格點；機箱（沒有格子的地方）設成 NaN。"""
    def __init__(self, case, nxg=420):
        self.P, (x0, x1, y0, y1) = blockmesh_info(case); self.bbox = (x0, x1, y0, y1)
        nyg = int(round(nxg * (y1 - y0) / (x1 - x0)))
        self.X, self.Z = np.meshgrid(np.linspace(x0, x1, nxg), np.linspace(y0, y1, nyg))
        self.tree = cKDTree(self.P); d, _ = self.tree.query(self.P, k=2); self.nnmax = float(d[:, 1].max())
        tri = Triangulation(self.P[:, 0], self.P[:, 1]); pts = self.P[tri.triangles]
        e = np.max([np.hypot(*(pts[:, i] - pts[:, (i + 1) % 3]).T) for i in range(3)], axis=0)
        tri.set_mask(e > 3 * self.nnmax); self.tri = tri
        q = np.c_[self.X.ravel(), self.Z.ravel()]; dist, self.idx = self.tree.query(q)
        self.near = (dist <= 1.0 * self.nnmax).reshape(self.X.shape)
    def field(self, vals):
        v = LinearTriInterpolator(self.tri, vals)(self.X, self.Z); v = np.ma.filled(v.astype(float), np.nan)
        nn = np.asarray(vals)[self.idx].reshape(self.X.shape); bad = np.isnan(v) & self.near; v[bad] = nn[bad]
        v[~self.near & np.isnan(v)] = np.nan; return v

# ── LBM ──
def load_lbm(path):
    d = np.load(path); out = {k: d[k] for k in d.files}
    return out

def solid_mask_lbm(d):
    sr = d.get("server_rect", np.zeros(0))
    if len(sr) == 4:
        XX, ZZ = np.meshgrid(d["X"], d["Z"], indexing="ij"); return (XX > sr[0]) & (XX < sr[1]) & (ZZ >= sr[2] - 1e-9) & (ZZ < sr[3])   # 底邊在地板（z=0）時，地板那一排節點也算機箱內
    return np.zeros((len(d["X"]), len(d["Z"])), bool)

def draw_bc_marks(ax, bbox, inlet_h=2.2, lw=4):
    x0, x1, y0, y1 = bbox
    ax.plot([x0, x0], [y0, y0 + inlet_h], color="#2563EB", lw=lw, solid_capstyle="butt")
    ax.plot([x1, x1], [y0, y0 + inlet_h], color="#DC2626", lw=lw, solid_capstyle="butt")
    ax.plot([x0, x1], [y1, y1], color="#16A34A", lw=lw, solid_capstyle="butt")


def ensure_dir(path):
    """輸出檔的資料夾不存在就建立（例如 slide_figs/）。"""
    pathlib.Path(path).resolve().parent.mkdir(parents=True, exist_ok=True)

"""Generate the Typst tables of the paper from results/*.csv (every number in the paper comes from here)."""
import os, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, OUT = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper", "gen")
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(os.path.join(RES, "all_results.csv"))
sp = pd.read_csv(os.path.join(RES, "speedup.csv"))
be = pd.read_csv(os.path.join(RES, "breakeven.csv"))
syn = df[df.dataset == "synthetic"]

NAME = {"webgpu-optimized": "WebGPU", "webgpu-naive": "ingenuo", "tfjs-webgpu": "TF.js-WG", "tfjs-webgl": "TF.js-GL",
        "cpu-js": "CPU-JS", "python-numpy": "NumPy", "python-torch": "PyTorch", "python-tensorflow": "TF-Py"}
NPOW = {1000: "$10^3$", 10000: "$10^4$", 100000: "$10^5$", 1000000: "$10^6$"}


def f(x, nd=None):
    if x is None or (isinstance(x, float) and (np.isnan(x))):
        return "—"
    if isinstance(x, float) and np.isinf(x):
        return "$infinity$"
    ax = abs(x)
    if ax >= 100: return f"{x:.0f}"
    if ax >= 10: return f"{x:.1f}"
    if ax >= 1: return f"{x:.2f}"
    if ax >= 0.1: return f"{x:.3f}"
    return f"{x:.4f}".rstrip("0") if ax >= 0.01 else f"{x:.4f}"


def cell(plat, n, d, col="msPerEpoch", dataset="synthetic"):
    r = df[(df.platform == plat) & (df.n == n) & (df.d == d) & (df.dataset == dataset)]
    if r.empty: return "—"
    r = r.iloc[0]
    if r.status == "invalid": return "inv."
    if r.status == "error": return "err."
    return f(float(r[col]))


def table(cols, rows, aligns, header, widths=None, fs="7.5pt"):
    ncol = len(header)
    s = f"#text(size: {fs})[#table(columns: {ncol}, align: ({', '.join(aligns)}),\n  stroke: none, inset: (x: 3pt, y: 2.2pt),\n"
    s += "  table.hline(stroke: 0.7pt),\n  " + ", ".join(f"[*{h}*]" for h in header) + ",\n  table.hline(stroke: 0.4pt),\n"
    for r in rows:
        s += "  " + ", ".join(f"[{c}]" for c in r) + ",\n"
    s += "  table.hline(stroke: 0.7pt),\n)]\n"
    return s


# ---- Table 1: ms/epoch ------------------------------------------------------------
plats = ["webgpu-optimized", "webgpu-naive", "tfjs-webgpu", "tfjs-webgl", "cpu-js", "python-numpy", "python-torch", "python-tensorflow"]
rows = []
for n in [1000, 10000, 100000, 1000000]:
    for d in [2, 10, 100]:
        rows.append([NPOW[n], str(d)] + [("*" + cell(p, n, d) + "*") if p == "webgpu-optimized" else cell(p, n, d) for p in plats])
open(os.path.join(OUT, "t_ms.typ"), "w").write(table(None, rows, ["center", "center"] + ["right"] * 8, ["N", "D"] + [NAME[p] for p in plats]))

# ---- Table 2: speed-up S (per epoch) at the large sizes ---------------------------------------
sp_pl = ["tfjs-webgpu", "tfjs-webgl", "cpu-js", "python-tensorflow", "python-torch", "python-numpy"]
rows = []
for n in [10000, 1000000]:
    for d in [2, 10, 50, 100]:
        r = [NPOW[n], str(d)]
        for p in sp_pl:
            x = sp[(sp.platform == p) & (sp.n == n) & (sp.d == d)]
            r.append(f(float(x.S_epoch.iloc[0])) if len(x) else "—")
        rows.append(r)
open(os.path.join(OUT, "t_speedup.typ"), "w").write(table(None, rows, ["center", "center"] + ["right"] * 6, ["N", "D"] + [NAME[p] for p in sp_pl]))

# ---- Table 3: break-even in epochs E* ----------------------------------------------------------
be_pl = ["tfjs-webgpu", "python-tensorflow", "python-numpy"]
rows = []
for n in [1000, 10000, 100000, 1000000]:
    for d in [10, 100]:
        r = [NPOW[n], str(d)]
        for p in be_pl:
            x = be[(be.platform == p) & (be.n == n) & (be.d == d)]
            if x.empty: r.append("—"); continue
            e = float(x.E_star.iloc[0])
            r.append("$infinity$" if np.isinf(e) else (f"{e:.0f}" if e >= 10 else f"{e:.1f}"))
        rows.append(r)
open(os.path.join(OUT, "t_breakeven.typ"), "w").write(table(None, rows, ["center", "center", "right", "right", "right"], ["N", "D"] + [NAME[p] for p in be_pl]))

# ---- Table 4: cold start -------------------------------------------------------------------------
def med(p, col):
    x = syn[(syn.platform == p) & (syn.status == "ok")]
    return float(x[col].median())
rows = []
for p in ["webgpu-optimized", "webgpu-naive", "tfjs-webgpu", "tfjs-webgl"]:
    setup = f(med(p, "deviceInitMs") + med(p, "compileMs")) if p.startswith("webgpu") else "—"
    rows.append([NAME[p], setup, cell(p, 1000, 10, "warmupMs"), cell(p, 1000000, 50, "warmupMs")])
open(os.path.join(OUT, "t_cold.typ"), "w").write(table(None, rows, ["left", "right", "right", "right"],
    ["Plataforma", "Arranque único", "Calent. $10^3 times 10$", "Calent. $10^6 times 50$"]))

# ---- Table 5: real data ------------------------------------------------------------------------
rd = pd.read_csv(os.path.join(RES, "real.csv"))
rows = []
order = ["webgpu-optimized", "webgpu-naive", "tfjs-webgpu", "tfjs-webgl", "cpu-js", "python-tensorflow", "python-torch", "python-numpy"]
for ds, lab in [("california", "California Housing ($N=20640$, $D=8$)"), ("covertype", "Covertype ($N=581012$, $D=53$)")]:
    rows.append([("SPAN", lab)])
    for p in order:
        x = rd[(rd.dataset == ds) & (rd.platform == p)]
        if x.empty: continue
        x = x.iloc[0]
        rows.append([NAME[p], f(float(x.msPerEpoch)), f(float(x.warmupMs)) if not np.isnan(x.warmupMs) else "—", f"{x.mse:.5f}", f"{x.r2:.5f}"])
def table_span(rows, aligns, header, fs="7.5pt"):
    ncol = len(header)
    t = f"#text(size: {fs})[#table(columns: {ncol}, align: ({', '.join(aligns)}),\n  stroke: none, inset: (x: 3pt, y: 2.2pt),\n"
    t += "  table.hline(stroke: 0.7pt),\n  " + ", ".join(f"[*{h}*]" for h in header) + ",\n  table.hline(stroke: 0.4pt),\n"
    for r in rows:
        if isinstance(r[0], tuple):
            t += f"  table.cell(colspan: {ncol}, align: left)[_{r[0][1]}_],\n"
        else:
            t += "  " + ", ".join(f"[{c}]" for c in r) + ",\n"
    t += "  table.hline(stroke: 0.7pt),\n)]\n"
    return t
open(os.path.join(OUT, "t_real.typ"), "w").write(table_span(rows, ["left", "right", "right", "right", "right"],
    ["Plataforma", "ms/época", "1ª corrida (ms)", "MSE", "$R^2$"]))

# ---- Table 6: precision ----------------------------------------------------------------------
pt = pd.read_csv(os.path.join(RES, "precision.csv"))
rows = []
for p in order:
    x = pt[pt.platform == p]
    if x.empty: continue
    x = x.iloc[0]
    rows.append([NAME[p], str(int(x.cases)), str(int(x.invalid_cases)), f"{x.median_rel_mse_diff:.1e}", f"{x.max_rel_mse_diff:.1e}", f"{x.max_abs_r2_diff:.1e}"])
open(os.path.join(OUT, "t_precision.typ"), "w").write(table(None, rows, ["left", "right", "right", "right", "right", "right"],
    ["Plataforma", "Casos válidos", "Inválidos", "Dif. rel. MSE (mediana)", "Dif. rel. MSE (máx.)", "Dif. abs. $R^2$ (máx.)"]))

# ---- Table 7: stability -------------------------------------------------------------------------
st = pd.read_csv(os.path.join(RES, "stability.csv"))
rows = []
for n in [1000, 10000, 100000, 1000000]:
    x = st[st.n == n].ratio
    rows.append([NPOW[n], f"{x.median():.3f}", f"{x.min():.3f}", f"{x.max():.3f}"])
open(os.path.join(OUT, "t_stability.typ"), "w").write(table(None, rows, ["center", "right", "right", "right"], ["N", "Mediana $T_2/T_1$", "Mín.", "Máx."]))

# ---- scalar facts for the text -----------------------------------------------------------------------
g = syn[(syn.platform == "webgpu-optimized") & (syn.status == "ok")].set_index(["n", "d"])
bw = pd.read_csv(os.path.join(RES, "bandwidth.csv"))
facts = dict(
    bw_max=bw.GBps.max(), bw_1e6_100=float(bw[(bw.n == 1000000) & (bw.d == 100)].GBps.iloc[0]),
    ms_1e6_100=float(g.loc[(1000000, 100), "msPerEpoch"]), ms_1e3_2=float(g.loc[(1000, 2), "msPerEpoch"]),
    gpu_share_min=float((g.gpuMs / g.trainMs).min()), gpu_share_1e6=float((g.loc[1000000].gpuMs / g.loc[1000000].trainMs).min()),
)
pd.Series(facts).to_csv(os.path.join(RES, "facts.csv"), header=False)
print(pd.Series(facts))

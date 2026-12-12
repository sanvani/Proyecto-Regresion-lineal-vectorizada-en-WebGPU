"""Merge all raw results, compute speed-ups / break-even points and draw the figures of the paper.

Inputs  (relative to the repository root):
  results/browser/*.csv     in-browser runs (WebGPU, TF.js, plain JS) exported by bench/browser/export.md recipe
  results/python_cloud*.json  Python baselines (bench/python/run_baselines.py)
Outputs:
  results/all_results.csv, results/speedup.csv, results/breakeven.csv, results/tables/*.tex-ready csv
  paper/fig/*.pdf
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "fig")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})

LABEL = {
    "webgpu-optimized": "WebGPU (este trabajo)",
    "webgpu-naive": "WebGPU ingenua (ablación)",
    "tfjs-webgpu": "TF.js WebGPU",
    "tfjs-webgl": "TF.js WebGL",
    "cpu-js": "CPU-JS (misma máquina)",
    "python-tensorflow": "TensorFlow (Py, CPU en nube)",
    "python-torch": "PyTorch (Py, CPU en nube)",
    "python-numpy": "NumPy (Py, CPU en nube)",
}
COLOR = {
    "webgpu-optimized": "#d62728", "webgpu-naive": "#ff9896", "tfjs-webgpu": "#1f77b4", "tfjs-webgl": "#17becf",
    "cpu-js": "#7f7f7f", "python-tensorflow": "#2ca02c", "python-torch": "#9467bd", "python-numpy": "#8c564b",
}
MARK = {"webgpu-optimized": "o", "webgpu-naive": "o", "tfjs-webgpu": "s", "tfjs-webgl": "s", "cpu-js": "^",
        "python-tensorflow": "D", "python-torch": "v", "python-numpy": "x"}


def load():
    frames = []
    for f in sorted(glob.glob(os.path.join(RES, "browser", "*.csv"))):
        df = pd.read_csv(f)
        df["machine"] = "browser (Qualcomm adreno-7xx, Windows ARM)"
        frames.append(df)
    for f in sorted(glob.glob(os.path.join(RES, "python_cloud*.json"))):
        j = json.load(open(f))
        rows = []
        for r in j["results"]:
            m = r.get("median") or {}
            reps = r.get("reps") or []
            ms = [x["msPerEpoch"] for x in reps] or [np.nan]
            rows.append(dict(platform=r["platform"], dataset=r["dataset"], n=r["n"], d=r["d"], epochs=r["epochs"], alpha=r["alpha"],
                             status=r["status"], transferInMs=m.get("transferInMs"), trainMs=m.get("trainMs"), msPerEpoch=m.get("msPerEpoch"),
                             gpuMs=None, transferOutMs=m.get("transferOutMs"), totalMs=m.get("totalMs"), msMin=min(ms), msMax=max(ms),
                             nReps=len(reps), deviceInitMs=0, compileMs=0, warmupMs=(r.get("setup") or {}).get("warmupMs"),
                             backendInitMs=None, mse=r.get("mse"), r2=r.get("r2"), thetaNorm=r.get("thetaNorm"), error=r.get("error"),
                             machine="cloud x86-64 CPU (2 vCPU)"))
        frames.append(pd.DataFrame(rows))
    df = pd.concat(frames, ignore_index=True)
    df["setupMs"] = df[["deviceInitMs", "compileMs"]].fillna(0).sum(axis=1)
    # Validity gate: a run whose final MSE disagrees with the NumPy reference by more than 1e-3 (relative)
    # produced a wrong result (e.g. a buffer-size limit hit silently) and is excluded from every timing table.
    # Reference = NumPy (float64); where no NumPy run exists (Covertype was loaded in the browser only) the
    # single-thread float64-accumulating cpu-js run is used instead.
    ref = df[df.platform == "python-numpy"].set_index(["dataset", "n", "d"]).mse
    ref2 = df[df.platform == "cpu-js"].set_index(["dataset", "n", "d"]).mse
    key = list(zip(df.dataset, df.n, df.d))
    refmse = pd.Series([ref.get(k, ref2.get(k, np.nan)) for k in key], index=df.index)
    bad = (df.status == "ok") & ((df.mse - refmse).abs() / refmse > 1e-3)
    df["status_raw"] = df.status
    df.loc[bad, "status"] = "invalid"
    return df


def speedups(df):
    ok = df[(df.status == "ok") & (df.dataset == "synthetic")]
    g = ok[ok.platform == "webgpu-optimized"].set_index(["n", "d"])
    rows = []
    for plat in [p for p in ok.platform.unique() if p != "webgpu-optimized"]:
        r = ok[ok.platform == plat].set_index(["n", "d"])
        for key in g.index.intersection(r.index):
            a, b = g.loc[key], r.loc[key]
            rows.append(dict(platform=plat, n=key[0], d=key[1], ref_ms=b.msPerEpoch, gpu_ms=a.msPerEpoch,
                             S_epoch=b.msPerEpoch / a.msPerEpoch,
                             S_total100=(b.transferInMs + b.trainMs) / (a.transferInMs + a.trainMs + a.transferOutMs)))
    return pd.DataFrame(rows)


def breakeven(df, epochs_grid=(1, 10, 100, 1000)):
    """End-to-end model  T(E) = setup + transfer_in + E * ms_per_epoch + transfer_out.
    one-time WebGPU setup = device init + pipeline compile + warm-up run (cold start of the first call)."""
    ok = df[(df.status == "ok") & (df.dataset == "synthetic")]
    g = ok[ok.platform == "webgpu-optimized"].set_index(["n", "d"])
    rows = []
    for plat in [p for p in ok.platform.unique() if p != "webgpu-optimized"]:
        r = ok[ok.platform == plat].set_index(["n", "d"])
        for key in g.index.intersection(r.index):
            a, b = g.loc[key], r.loc[key]
            fixed_g = a.deviceInitMs + a.compileMs + a.transferInMs + a.transferOutMs
            fixed_r = (0 if plat.startswith(("cpu", "python")) else (b.backendInitMs if pd.notna(b.backendInitMs) else 0)) + b.transferInMs
            per_g, per_r = a.msPerEpoch, b.msPerEpoch
            if per_r > per_g:
                e_star = max(0.0, (fixed_g - fixed_r) / (per_r - per_g))
            else:
                e_star = np.inf
            rows.append(dict(platform=plat, n=key[0], d=key[1], fixed_gpu_ms=fixed_g, fixed_ref_ms=fixed_r, E_star=e_star))
    return pd.DataFrame(rows)


def fig_scaling(df):
    ok = df[(df.status == "ok") & (df.dataset == "synthetic")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=False)
    for ax, d in zip(axes, [2, 10, 100]):
        for plat in LABEL:
            s = ok[(ok.platform == plat) & (ok.d == d)].sort_values("n")
            if s.empty:
                continue
            ax.errorbar(s.n, s.msPerEpoch, yerr=[s.msPerEpoch - s.msMin, s.msMax - s.msPerEpoch], color=COLOR[plat], marker=MARK[plat],
                        ms=3, lw=1, capsize=1.5, label=LABEL[plat], ls="--" if plat.startswith("python") else "-")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("N (muestras)"); ax.set_title(f"D = {d}")
    axes[0].set_ylabel("ms por época (mediana)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "scaling.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_speedup_heat(sp):
    refs = [p for p in ["tfjs-webgpu", "tfjs-webgl", "cpu-js", "python-tensorflow", "python-torch", "python-numpy"] if p in sp.platform.unique()]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.0))
    for ax, plat in zip(axes.ravel(), refs):
        s = sp[sp.platform == plat].pivot(index="d", columns="n", values="S_epoch").sort_index(ascending=False)
        im = ax.imshow(np.log2(s.values), cmap="RdBu_r", vmin=-4, vmax=4, aspect="auto")
        ax.set_xticks(range(len(s.columns))); ax.set_xticklabels([f"1e{int(round(np.log10(c)))}" for c in s.columns])
        ax.set_yticks(range(len(s.index))); ax.set_yticklabels(s.index)
        for i in range(s.shape[0]):
            for j in range(s.shape[1]):
                v = s.values[i, j]
                if np.isnan(v):
                    ax.text(j, i, "inv.", ha="center", va="center", fontsize=6, color="black")
                    continue
                ax.text(j, i, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=6, color="white" if abs(np.log2(v)) > 2.5 else "black")
        ax.set_title(f"S frente a {LABEL[plat]}", fontsize=7); ax.grid(False)
        ax.set_xlabel("N"); ax.set_ylabel("D")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "speedup_heatmap.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_breakdown(df):
    ok = df[(df.status == "ok") & (df.dataset == "synthetic") & (df.platform == "webgpu-optimized")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5))
    for ax, d in zip(axes, [10, 100]):
        s = ok[ok.d == d].sort_values("n")
        x = np.arange(len(s))
        ax.bar(x, s.transferInMs, label="transferencia CPU→GPU (por ajuste)", color="#9ecae1")
        ax.bar(x, s.trainMs, bottom=s.transferInMs, label="entrenamiento (100 épocas)", color="#d62728")
        ax.bar(x, s.transferOutMs, bottom=s.transferInMs + s.trainMs, label="lectura GPU→CPU", color="#fdae6b")
        ax.plot(x, s.warmupMs, "k_", ms=10, mew=1.5, label="calentamiento (1.ª ejecución)")
        ax.set_xticks(x); ax.set_xticklabels([f"1e{int(round(np.log10(n)))}" for n in s.n]); ax.set_yscale("log")
        ax.set_xlabel("N"); ax.set_title(f"D = {d}"); ax.set_ylabel("ms")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "breakdown.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_bandwidth(df):
    ok = df[(df.status == "ok") & (df.dataset == "synthetic") & (df.platform == "webgpu-optimized")].copy()
    # residual + gradient each stream X once per epoch: bytes ≈ 2 * 4 * N * (D+1) (+ y, r traffic, negligible)
    ok["GBps"] = 2 * 4 * ok.n * (ok.d + 1) / (ok.msPerEpoch * 1e-3) / 1e9
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for d, c in zip([2, 10, 50, 100], ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]):
        s = ok[ok.d == d].sort_values("n")
        ax.plot(s.n, s.GBps, marker="o", ms=3, color=c, label=f"D = {d}")
    ax.set_xscale("log"); ax.set_xlabel("N"); ax.set_ylabel("ancho de banda efectivo (GB/s)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "bandwidth.pdf"), bbox_inches="tight")
    plt.close(fig)
    return ok[["n", "d", "GBps"]]


def fig_convergence():
    """Training-loss history recorded on the GPU (results/browser/convergence_*.json: {'mse': [...]})."""
    files = sorted(glob.glob(os.path.join(RES, "browser", "convergence_*.json")))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for f in files:
        j = json.load(open(f))
        ax.plot(range(len(j["mse"])), j["mse"], lw=1.4, label=f'{j["dataset"]} (α={j["alpha"]:.3g})')
    ax.set_yscale("log"); ax.set_xlabel("época"); ax.set_ylabel("MSE de entrenamiento"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "convergence.pdf"), bbox_inches="tight")
    plt.close(fig)


def precision_table(df):
    """MSE / R2 agreement between every platform and the float64-accurate Python/NumPy reference."""
    ok = df[(df.status == "ok")]
    ref = ok[ok.platform == "python-numpy"].set_index(["dataset", "n", "d"])
    rows = []
    for plat in ok.platform.unique():
        r = ok[ok.platform == plat].set_index(["dataset", "n", "d"])
        keys = r.index.intersection(ref.index)
        if len(keys) == 0:
            continue
        rel = (r.loc[keys, "mse"] - ref.loc[keys, "mse"]).abs() / ref.loc[keys, "mse"]
        rows.append(dict(platform=plat, cases=len(keys), invalid_cases=int(((df.platform == plat) & (df.status == "invalid")).sum()), max_rel_mse_diff=rel.max(), median_rel_mse_diff=rel.median(),
                         max_abs_r2_diff=(r.loc[keys, "r2"] - ref.loc[keys, "r2"]).abs().max()))
    return pd.DataFrame(rows)


def real_table(df):
    """Real data sets: per-platform time per epoch, end-to-end time (100 epochs), accuracy and speed-up vs each platform."""
    ok = df[(df.dataset != "synthetic") & (df.status.isin(["ok", "invalid", "error"]))].copy()
    base = ok[(ok.platform == "webgpu-optimized") & (ok.status == "ok")].set_index("dataset")
    rows = []
    for _, r in ok.iterrows():
        g = base.loc[r.dataset] if r.dataset in base.index else None
        rows.append(dict(dataset=r.dataset, n=r.n, d=r.d, platform=r.platform, status=r.status, msPerEpoch=r.msPerEpoch,
                         totalMs=r.totalMs, mse=r.mse, r2=r.r2, warmupMs=r.warmupMs,
                         S_epoch=(r.msPerEpoch / g.msPerEpoch) if g is not None and r.status == "ok" else np.nan, error=r.error))
    return pd.DataFrame(rows)


def stability():
    """Run-to-run stability: the WebGPU-optimized grid was measured in two independent GPU sessions."""
    a = pd.read_csv(os.path.join(RES, "browser", "webgpu-optimized_synthetic.csv"))
    f = os.path.join(RES, "browser", "repeat", "webgpu-optimized_synthetic_session2.csv")
    if not os.path.exists(f):
        return pd.DataFrame()
    b = pd.read_csv(f)
    m = a.merge(b, on=["n", "d"], suffixes=("_s1", "_s2"))
    m["ratio"] = m.msPerEpoch_s2 / m.msPerEpoch_s1
    return m[["n", "d", "msPerEpoch_s1", "msPerEpoch_s2", "ratio"]]


def main():
    df = load()
    st = stability()
    if not st.empty:
        st.to_csv(os.path.join(RES, "stability.csv"), index=False)
    df.to_csv(os.path.join(RES, "all_results.csv"), index=False)
    sp = speedups(df); sp.to_csv(os.path.join(RES, "speedup.csv"), index=False)
    be = breakeven(df); be.to_csv(os.path.join(RES, "breakeven.csv"), index=False)
    pt = precision_table(df); pt.to_csv(os.path.join(RES, "precision.csv"), index=False)
    real_table(df).to_csv(os.path.join(RES, "real.csv"), index=False)
    fig_scaling(df)
    if not sp.empty:
        fig_speedup_heat(sp)
    fig_breakdown(df)
    bw = fig_bandwidth(df); bw.to_csv(os.path.join(RES, "bandwidth.csv"), index=False)
    fig_convergence()
    print(df.groupby("platform").size())
    print(pt.to_string(index=False))


if __name__ == "__main__":
    main()

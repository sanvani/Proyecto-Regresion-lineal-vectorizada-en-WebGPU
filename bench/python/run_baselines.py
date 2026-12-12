#!/usr/bin/env python3
"""
Python baselines for the linear-regression benchmark.

Runs the SAME algorithm as the WebGPU implementation -- full-batch gradient descent
    theta := theta - (alpha/m) X^T (X theta - y),   theta_0 = 0,  float32
on the SAME data (bench/python/datagen.py is bit-identical to src/ts/data.ts) with
    * TensorFlow  (CPU, or GPU/CUDA if TensorFlow sees one),
    * PyTorch     (optional, if installed),
    * NumPy       (float32 BLAS, reference).

Usage examples
    python bench/python/run_baselines.py --frameworks tensorflow numpy --out results/python.json
    python bench/python/run_baselines.py --quick                       # tiny smoke test
"""
import argparse, json, os, platform, statistics, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import datagen  # noqa: E402


def env_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(), "numpy": np.__version__}
    try:
        import tensorflow as tf
        info["tensorflow"] = tf.__version__
        info["tf_devices"] = [d.name for d in tf.config.list_physical_devices()]
    except Exception as e:  # pragma: no cover
        info["tensorflow"] = f"unavailable: {e}"
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_cuda"] = bool(torch.cuda.is_available())
    except Exception:
        info["torch"] = None
    return info


def median(xs):
    return statistics.median(xs)


# ----------------------------------------------------------------------------- frameworks
def run_numpy(X, y, alpha, epochs, reps):
    n, p = X.shape
    a = np.float32(alpha / n)
    out = []
    def one(E):
        t0 = time.perf_counter()
        theta = np.zeros(p, dtype=np.float32)
        t1 = time.perf_counter()
        for _ in range(E):
            r = X @ theta - y
            theta = theta - a * (X.T @ r)
        t2 = time.perf_counter()
        return theta, (t1 - t0) * 1e3, (t2 - t1) * 1e3
    one(2)
    for _ in range(reps):
        theta, tin, tr = one(epochs)
        out.append((tin, tr))
    r = X @ theta - y
    mse = float(np.mean(r.astype(np.float64) ** 2))
    return out, theta, mse


def run_tensorflow(X, y, alpha, epochs, reps):
    import tensorflow as tf
    n, p = X.shape
    a = tf.constant(alpha / n, dtype=tf.float32)

    def make():
        t0 = time.perf_counter()
        Xt = tf.constant(X)
        yt = tf.constant(y.reshape(-1, 1))
        theta = tf.Variable(tf.zeros([p, 1]))
        _ = Xt[0, 0].numpy()                   # make sure the data is materialised on the device
        return Xt, yt, theta, (time.perf_counter() - t0) * 1e3

    @tf.function
    def step(Xt, yt, theta):
        r = tf.matmul(Xt, theta) - yt           # n x 1
        g = tf.matmul(Xt, r, transpose_a=True)  # p x 1  (X^T r)
        theta.assign_sub(a * g)

    def one(E):
        Xt, yt, theta, tin = make()
        t1 = time.perf_counter()
        for _ in range(E):
            step(Xt, yt, theta)
        th = theta.numpy()                     # synchronise
        t2 = time.perf_counter()
        return Xt, yt, th, tin, (t2 - t1) * 1e3

    one(2)
    out = []
    for _ in range(reps):
        Xt, yt, th, tin, tr = one(epochs)
        out.append((tin, tr))
    r = (tf.matmul(Xt, tf.constant(th)) - yt).numpy().astype(np.float64)
    return out, th.ravel(), float(np.mean(r ** 2))


def run_torch(X, y, alpha, epochs, reps):
    import torch
    n, p = X.shape
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a = alpha / n

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def one(E):
        t0 = time.perf_counter()
        Xt = torch.from_numpy(X).to(dev)
        yt = torch.from_numpy(y).to(dev)
        theta = torch.zeros(p, dtype=torch.float32, device=dev)
        sync()
        t1 = time.perf_counter()
        for _ in range(E):
            r = Xt @ theta - yt
            theta -= a * (Xt.T @ r)
        sync()
        th = theta.cpu().numpy()
        t2 = time.perf_counter()
        return Xt, yt, th, (t1 - t0) * 1e3, (t2 - t1) * 1e3

    one(2)
    out = []
    for _ in range(reps):
        Xt, yt, th, tin, tr = one(epochs)
        out.append((tin, tr))
    r = (Xt @ torch.from_numpy(th).to(dev) - yt).double().cpu().numpy()
    return out, th, float(np.mean(r ** 2))


RUNNERS = {"numpy": run_numpy, "tensorflow": run_tensorflow, "torch": run_torch}


# ----------------------------------------------------------------------------- driver
def reps_for(n):
    return 10 if n <= 100_000 else 5


def run_case(name, X, y, alpha, epochs, reps, label):
    n, p = X.shape
    ybar = float(y.astype(np.float64).mean())
    sst = float(((y.astype(np.float64) - ybar) ** 2).sum())
    rec = {"platform": f"python-{name}", "dataset": label, "n": n, "d": p - 1, "p": p, "epochs": epochs, "alpha": alpha}
    try:
        out, theta, mse = RUNNERS[name](X, y, alpha, epochs, reps)
        repl = [{"transferInMs": tin, "trainMs": tr, "msPerEpoch": tr / epochs, "gpuMs": None, "transferOutMs": 0.0, "totalMs": tin + tr} for tin, tr in out]
        rec.update(status="ok", reps=repl,
                   median={k: (median([r[k] for r in repl]) if repl[0][k] is not None else None) for k in repl[0]},
                   mse=mse, r2=1 - mse * n / sst, thetaHead=[float(v) for v in theta[:5]], thetaNorm=float(np.linalg.norm(theta)))
    except Exception as e:
        rec.update(status="error", error=f"{type(e).__name__}: {e}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frameworks", nargs="+", default=["tensorflow", "numpy"])
    ap.add_argument("--ns", nargs="*", type=int, default=[1000, 10000, 100000, 1000000])
    ap.add_argument("--ds", nargs="*", type=int, default=[2, 10, 50, 100])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--real", nargs="*", default=[], help="npz files from bench/python/prepare_real.py")
    ap.add_argument("--out", default="results/python.json")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.ns, args.ds, args.epochs = [1000, 10000], [2, 10], 20

    results, env = [], env_info()
    print(json.dumps(env, indent=1))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    def save():
        with open(args.out, "w") as f:
            json.dump({"environment": env, "results": results}, f, indent=1)

    jobs = []
    for n in args.ns:
        for d in args.ds:
            jobs.append(("synthetic", n, d, None))
    for path in args.real:
        jobs.append(("real", None, None, path))

    for kind, n, d, path in jobs:
        if kind == "synthetic":
            t0 = time.perf_counter()
            X, y = datagen.generate(n, d)
            alpha, label, reps = args.alpha, "synthetic", reps_for(n)
            print(f"[data] n={n} d={d} generated in {time.perf_counter() - t0:.1f}s", flush=True)
        else:
            z = np.load(path)
            X, y, alpha = z["X"], z["y"], float(z["alpha"])
            label, reps = os.path.splitext(os.path.basename(path))[0], 10
        for fw in args.frameworks:
            rec = run_case(fw, X, y, alpha, args.epochs, reps, label)
            results.append(rec)
            m = rec.get("median")
            print(f"{rec['platform']:<18} {label:<10} n={X.shape[0]:>8} d={X.shape[1]-1:>3}  " + (f"{m['msPerEpoch']:.3f} ms/epoch  mse={rec['mse']:.5f} r2={rec['r2']:.5f}" if m else rec.get("error")), flush=True)
            save()
        del X, y
    print("saved", args.out)


if __name__ == "__main__":
    main()

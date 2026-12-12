"""Prepare the real data sets as .npz files (X with a trailing intercept column, y, alpha=1/L).

The preprocessing is mirrored exactly in bench/browser/real_data.ts so that every platform sees the
same numbers:
  california : 8 numeric features of the California Housing census data (Geron's copy), median
               imputation of total_bedrooms, z-score of every feature (population std, float64),
               target = median_house_value / 1e5.                           n = 20 640, d = 8
  covertype  : UCI Covertype, target = Elevation (z-scored), the other 53 columns are the features
               (z-scored, zero-variance columns left at 0).               n = 581 012, d = 53

Usage:  python bench/python/prepare_real.py --out data/real [--datasets california covertype]
Downloads are cached in --out.  (covertype needs access to archive.ics.uci.edu.)
"""
import argparse, gzip, os, urllib.request
import numpy as np

HOUSING_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
COVTYPE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz"


def fetch(url, path):
    if not os.path.exists(path):
        print("downloading", url)
        urllib.request.urlretrieve(url, path)
    return path


def zscore(a):
    mu = a.mean(axis=0, dtype=np.float64)
    sd = a.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    return (a - mu) / sd


def lipschitz(X, iters=60):
    """Largest eigenvalue of X^T X / n by power iteration (same recipe as src/ts/cpu_reference.ts)."""
    n, p = X.shape
    X64 = X.astype(np.float64)
    v = np.full(p, 1 / np.sqrt(p))
    lam = 0.0
    for _ in range(iters):
        w = X64.T @ (X64 @ v) / n
        lam = np.sqrt((w * w).sum())
        v = w / lam
    return lam


def california(out):
    import csv
    path = fetch(HOUSING_URL, os.path.join(out, "housing.csv"))
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms", "population", "households", "median_income"]
    X = np.array([[float(r[c]) if r[c] != "" else np.nan for c in cols] for r in rows], dtype=np.float64)
    y = np.array([float(r["median_house_value"]) for r in rows], dtype=np.float64) / 1e5
    j = cols.index("total_bedrooms")
    X[np.isnan(X[:, j]), j] = np.median(X[~np.isnan(X[:, j]), j])
    X = zscore(X)
    return X, y


def covertype(out):
    path = fetch(COVTYPE_URL, os.path.join(out, "covtype.data.gz"))
    with gzip.open(path, "rt") as f:
        A = np.loadtxt(f, delimiter=",", dtype=np.float64)
    y = A[:, 0].copy()
    X = np.delete(A, [0, 54], axis=1)  # drop elevation (target) and the cover-type label
    y = (y - y.mean()) / y.std()
    return zscore(X), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--datasets", nargs="+", default=["california"], choices=["california", "covertype"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in a.datasets:
        X, y = {"california": california, "covertype": covertype}[name](a.out)
        Xp = np.hstack([X, np.ones((X.shape[0], 1))]).astype(np.float32)
        y32 = y.astype(np.float32)
        alpha = 1.0 / lipschitz(Xp)
        np.savez(os.path.join(a.out, f"{name}.npz"), X=Xp, y=y32, alpha=np.float64(alpha))
        print(f"{name}: n={Xp.shape[0]} d={Xp.shape[1]-1} alpha=1/L={alpha:.5f}  sum(X[:1000])={Xp[:1000].astype(np.float64).sum():.4f}  sum(y[:1000])={y32[:1000].astype(np.float64).sum():.4f}")


if __name__ == "__main__":
    main()

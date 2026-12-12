"""
Deterministic synthetic data generator -- NumPy twin of src/ts/data.ts.

Both implementations build every number from (seed, index) with 32-bit integer hashing and exact
IEEE-754 double operations, so they produce bit-identical float32 matrices.  (Verified by
tests/check_data_identity.mjs, which compares checksums with the JavaScript version.)
"""
import numpy as np

SQRT3 = 1.7320508075688772
SEED_X, SEED_THETA, SEED_NOISE = 1, 2, 3
NOISE_SIGMA = 0.5
TRUE_INTERCEPT = 1.0
_M1 = np.uint32(0x7FEB352D)
_M2 = np.uint32(0x846CA68B)


def lowbias32(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32, copy=True)
    x ^= x >> np.uint32(16)
    x *= _M1
    x ^= x >> np.uint32(15)
    x *= _M2
    x ^= x >> np.uint32(16)
    return x


def uniform(seed: int, counter: np.ndarray) -> np.ndarray:
    k = np.uint32((((seed + 1) * 0x9E3779B1) & 0xFFFFFFFF))
    key = np.uint32(k) ^ counter.astype(np.uint32)
    return lowbias32(key).astype(np.float64) / 4294967296.0


def normal_approx(seed: int, element: np.ndarray) -> np.ndarray:
    c = element.astype(np.uint64) * np.uint64(4)
    s = uniform(seed, c) + uniform(seed, c + np.uint64(1)) + uniform(seed, c + np.uint64(2)) + uniform(seed, c + np.uint64(3))
    return (s - 2.0) * SQRT3


def true_theta(d: int) -> np.ndarray:
    t = np.empty(d + 1, dtype=np.float64)
    t[:d] = uniform(SEED_THETA, np.arange(d, dtype=np.uint64)) * 2.0 - 1.0
    t[d] = TRUE_INTERCEPT
    return t


def generate(n: int, d: int, chunk_rows: int = 100_000):
    """Returns X (n x (d+1), float32, row-major, last column = 1) and y (n, float32)."""
    p = d + 1
    X = np.empty((n, p), dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    th = true_theta(d)
    for s in range(0, n, chunk_rows):
        e = min(n, s + chunk_rows)
        rows = np.arange(s, e, dtype=np.uint64)
        elem = rows[:, None] * np.uint64(d) + np.arange(d, dtype=np.uint64)[None, :]
        xf = normal_approx(SEED_X, elem).astype(np.float32)
        X[s:e, :d] = xf
        X[s:e, d] = 1.0
        acc = np.zeros(e - s, dtype=np.float64)
        x64 = xf.astype(np.float64)
        for j in range(d):          # same accumulation order as the JavaScript implementation
            acc = acc + x64[:, j] * th[j]
        acc = acc + 1.0 * th[d]
        acc = acc + NOISE_SIGMA * normal_approx(SEED_NOISE, rows)
        y[s:e] = acc.astype(np.float32)
    return X, y


def checksum(X: np.ndarray, y: np.ndarray):
    rows = min(X.shape[0], 1000)
    return float(X[:rows].astype(np.float64).sum()), float(y[:rows].astype(np.float64).sum())


if __name__ == "__main__":
    import sys, json
    n, d = int(sys.argv[1]), int(sys.argv[2])
    X, y = generate(n, d)
    sx, sy = checksum(X, y)
    print(json.dumps({"x": sx, "y": sy}))

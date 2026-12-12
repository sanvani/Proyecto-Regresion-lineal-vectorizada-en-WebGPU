/**
 * Deterministic synthetic data generator.
 *
 * Every number is a pure function of (seed, index) built only from 32-bit integer hashing and
 * exact IEEE-754 double operations, so the SAME data set is produced bit-for-bit by this module
 * (JavaScript, any browser) and by bench/python/datagen.py (NumPy).  That lets every platform of
 * the benchmark train on identical float32 matrices without shipping hundreds of MB of files.
 *
 *   x_ij  ~ Irwin-Hall(4) approximation of N(0,1):  (u1+u2+u3+u4 - 2) * sqrt(3)
 *   y_i   = sum_j x_ij * theta*_j + sigma * z_i      (intercept column of ones appended)
 */

export const SQRT3 = 1.7320508075688772;
export const SEED_X = 1;
export const SEED_THETA = 2;
export const SEED_NOISE = 3;
export const NOISE_SIGMA = 0.5;
export const TRUE_INTERCEPT = 1.0;

/** lowbias32 integer hash (Chris Wellons), uint32 -> uint32. */
export function lowbias32(x: number): number {
  x ^= x >>> 16;
  x = Math.imul(x, 0x7feb352d);
  x ^= x >>> 15;
  x = Math.imul(x, 0x846ca68b);
  x ^= x >>> 16;
  return x >>> 0;
}

/** uniform in [0,1), exactly representable (multiple of 2^-32). */
export function uniform(seed: number, counter: number): number {
  const key = (Math.imul(seed + 1, 0x9e3779b1) >>> 0) ^ counter;
  return lowbias32(key >>> 0) / 4294967296;
}

/** approximately N(0,1): Irwin-Hall with 4 uniforms, variance exactly 1. */
export function normalApprox(seed: number, element: number): number {
  const c = element * 4;
  const s = uniform(seed, c) + uniform(seed, c + 1) + uniform(seed, c + 2) + uniform(seed, c + 3);
  return (s - 2) * SQRT3;
}

/** Ground-truth parameters theta* of length p = d + 1 (last entry is the intercept). */
export function trueTheta(d: number): Float64Array {
  const t = new Float64Array(d + 1);
  for (let j = 0; j < d; j++) t[j] = uniform(SEED_THETA, j) * 2 - 1;
  t[d] = TRUE_INTERCEPT;
  return t;
}

export type Layout = 'row' | 'col';

export interface Dataset {
  n: number;
  d: number; // features without intercept
  p: number; // d + 1 (columns of X, last column is all ones)
  layout: Layout;
  /** row layout: n x p row-major.  col layout: p x n (column-major, "Xt"). */
  x: Float32Array;
  y: Float32Array;
}

/** Generates only the feature matrix (with the column of ones) in the requested layout. */
export function generateX(n: number, d: number, layout: Layout): Float32Array {
  const p = d + 1;
  const x = new Float32Array(n * p);
  if (layout === 'row') {
    for (let i = 0; i < n; i++) {
      const row = i * p;
      const e0 = i * d;
      for (let j = 0; j < d; j++) x[row + j] = normalApprox(SEED_X, e0 + j);
      x[row + d] = 1;
    }
  } else {
    for (let j = 0; j < d; j++) {
      const col = j * n;
      for (let i = 0; i < n; i++) x[col + i] = normalApprox(SEED_X, i * d + j);
    }
    x.fill(1, d * n, p * n);
  }
  return x;
}

/** y_i = sum_j x_ij theta*_j + sigma z_i, accumulated in float64 in increasing j (same order as NumPy). */
export function generateY(n: number, d: number): Float32Array {
  const th = trueTheta(d);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const e0 = i * d;
    let acc = 0;
    for (let j = 0; j < d; j++) {
      acc += Math.fround(normalApprox(SEED_X, e0 + j)) * th[j];
    }
    acc += 1 * th[d];
    acc += NOISE_SIGMA * normalApprox(SEED_NOISE, i);
    y[i] = acc;
  }
  return y;
}

export function generateDataset(n: number, d: number, layout: Layout): Dataset {
  return { n, d, p: d + 1, layout, x: generateX(n, d, layout), y: generateY(n, d) };
}

/** Float64 checksum of the first rows (cheap cross-language verification of identical data). */
export function checksum(ds: { n: number; p: number; layout: Layout; x: Float32Array; y: Float32Array }): { x: number; y: number } {
  let sx = 0;
  const rows = Math.min(ds.n, 1000);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < ds.p; j++) {
      sx += ds.layout === 'row' ? ds.x[i * ds.p + j] : ds.x[j * ds.n + i];
    }
  }
  let sy = 0;
  for (let i = 0; i < rows; i++) sy += ds.y[i];
  return { x: sx, y: sy };
}

export function toColumnMajor(xRow: Float32Array, n: number, p: number): Float32Array {
  const xt = new Float32Array(n * p);
  for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) xt[j * n + i] = xRow[i * p + j];
  return xt;
}

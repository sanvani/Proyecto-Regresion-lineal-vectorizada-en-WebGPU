/** Float64 CPU reference implementation of batch gradient descent (used by the tests). */
import type { Layout } from './data';

export interface CpuResult {
  theta: Float64Array;
  mse: number;
  r2: number;
  lossHistory: number[]; // MSE at the start of every epoch
}

export function cpuGradientDescent(
  x: Float32Array, y: Float32Array, n: number, p: number, layout: Layout,
  epochs: number, alpha: number,
): CpuResult {
  const at = (i: number, j: number) => (layout === 'row' ? x[i * p + j] : x[j * n + i]);
  const theta = new Float64Array(p);
  const r = new Float64Array(n);
  const g = new Float64Array(p);
  const lossHistory: number[] = [];
  const residual = () => {
    let sse = 0;
    for (let i = 0; i < n; i++) {
      let acc = 0;
      for (let j = 0; j < p; j++) acc += at(i, j) * theta[j];
      r[i] = acc - y[i];
      sse += r[i] * r[i];
    }
    return sse / n;
  };
  for (let e = 0; e < epochs; e++) {
    lossHistory.push(residual());
    g.fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) g[j] += at(i, j) * r[i];
    for (let j = 0; j < p; j++) theta[j] -= (alpha / n) * g[j];
  }
  const mse = residual();
  let ybar = 0;
  for (let i = 0; i < n; i++) ybar += y[i];
  ybar /= n;
  let sst = 0;
  for (let i = 0; i < n; i++) sst += (y[i] - ybar) ** 2;
  return { theta, mse, r2: 1 - (mse * n) / sst, lossHistory };
}

/** Largest eigenvalue of X^T X / n by power iteration (float64); alpha = 1/L is a safe step size. */
export function lipschitz(x: Float32Array, n: number, p: number, layout: Layout, iters = 60): number {
  const at = (i: number, j: number) => (layout === 'row' ? x[i * p + j] : x[j * n + i]);
  let v = new Float64Array(p).fill(1 / Math.sqrt(p));
  const w = new Float64Array(p);
  let lam = 0;
  for (let it = 0; it < iters; it++) {
    w.fill(0);
    for (let i = 0; i < n; i++) {
      let dot = 0;
      for (let j = 0; j < p; j++) dot += at(i, j) * v[j];
      for (let j = 0; j < p; j++) w[j] += at(i, j) * dot;
    }
    let nrm = 0;
    for (let j = 0; j < p; j++) { w[j] /= n; nrm += w[j] * w[j]; }
    lam = Math.sqrt(nrm);
    v = w.map((t) => t / lam);
  }
  return lam;
}

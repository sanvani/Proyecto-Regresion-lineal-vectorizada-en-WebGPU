/**
 * In-browser benchmark harness.  Exposed as the global `LinRegBench` (see scripts/build.mjs).
 *
 * Platforms:
 *   'webgpu-optimized' : this work (WGSL, column-major, workgroup-memory reductions)
 *   'webgpu-naive'     : this work, un-optimised kernels (ablation)
 *   'tfjs-webgpu'      : TensorFlow.js, WebGPU backend            (needs global `tf` + backend script)
 *   'tfjs-webgl'       : TensorFlow.js, WebGL backend            (needs global `tf`)
 *   'cpu-js'           : plain single-threaded JavaScript on the same machine (Float32Array storage, f64 arithmetic)
 * All platforms run exactly the same algorithm: full-batch gradient descent, theta0 = 0,
 * float32, identical data (see src/ts/data.ts) and identical number of epochs.
 */
import { WebGPULinReg } from '../../src/ts/webgpu_linreg';
import { generateX, generateY, checksum, toColumnMajor } from '../../src/ts/data';
import { cpuGradientDescent, lipschitz } from '../../src/ts/cpu_reference';
import type { Layout } from '../../src/ts/data';

declare const tf: any;

export interface CaseConfig {
  platform: 'webgpu-optimized' | 'webgpu-naive' | 'tfjs-webgpu' | 'tfjs-webgl' | 'cpu-js';
  /** 'synthetic' or the name of a data set registered with registerDataset() */
  dataset?: string;
  n?: number;
  d?: number;
  epochs: number;
  /** step size; for registered data sets default = 1/L (L from power iteration) */
  alpha?: number;
  reps: number;
  /** also record the MSE every k epochs (extra run, not part of the timed repetitions) */
  lossEvery?: number;
}

interface Registered { name: string; n: number; p: number; d: number; xRow: Float32Array; y: Float32Array; alpha: number }
const registry = new Map<string, Registered>();

export function registerDataset(name: string, xRow: Float32Array, y: Float32Array, n: number, p: number, alpha?: number): Registered {
  const a = alpha ?? 1 / lipschitz(xRow, n, p, 'row');
  const r = { name, n, p, d: p - 1, xRow, y, alpha: a };
  registry.set(name, r);
  return r;
}

// one cached copy per (spec, layout); older entries are dropped to bound memory
let cache: { key: string; x: Float32Array; y: Float32Array } | null = null;
function getData(cfg: CaseConfig, layout: Layout): { x: Float32Array; y: Float32Array; n: number; p: number; alpha: number; dsName: string } {
  if (cfg.dataset && cfg.dataset !== 'synthetic') {
    const r = registry.get(cfg.dataset);
    if (!r) throw new Error(`dataset ${cfg.dataset} is not registered`);
    const x = layout === 'row' ? r.xRow : toColumnMajor(r.xRow, r.n, r.p);
    return { x, y: r.y, n: r.n, p: r.p, alpha: cfg.alpha ?? r.alpha, dsName: r.name };
  }
  const n = cfg.n!, d = cfg.d!;
  const key = `synthetic:${n}:${d}:${layout}`;
  if (!cache || cache.key !== key) {
    cache = null; // release the old copy before allocating the new one
    cache = { key, x: generateX(n, d, layout), y: generateY(n, d) };
  }
  return { x: cache.x, y: cache.y, n, p: d + 1, alpha: cfg.alpha ?? 0.1, dsName: 'synthetic' };
}

export function dropCache(): void { cache = null; }

function median(a: number[]): number {
  const s = [...a].sort((u, v) => u - v);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

export interface Rep { transferInMs: number; trainMs: number; msPerEpoch: number; gpuMs: number | null; transferOutMs: number; totalMs: number }
export interface CaseResult {
  platform: string; dataset: string; n: number; d: number; p: number; epochs: number; alpha: number; status: 'ok' | 'error';
  error?: string;
  setup?: { deviceInitMs: number; compileMs: number; warmupMs: number; backendInitMs?: number };
  reps?: Rep[];
  median?: { transferInMs: number; trainMs: number; msPerEpoch: number; gpuMs: number | null; transferOutMs: number; totalMs: number };
  mse?: number; r2?: number; thetaHead?: number[]; thetaNorm?: number;
  lossHistory?: { epoch: number; mse: number }[];
  adapter?: unknown;
  dataChecksum?: { x: number; y: number };
}

async function runWebGPU(cfg: CaseConfig, variant: 'optimized' | 'naive'): Promise<CaseResult> {
  const layout: Layout = variant === 'optimized' ? 'col' : 'row';
  const t0 = performance.now();
  const model = await WebGPULinReg.create({ variant });
  const data = getData(cfg, layout);
  const res: CaseResult = { platform: `webgpu-${variant}`, dataset: data.dsName, n: data.n, d: data.p - 1, p: data.p, epochs: cfg.epochs, alpha: data.alpha, status: 'ok', adapter: { ...model.adapterInfo, limits: model.limits, timestamps: model.hasTimestamps } };
  try {
    res.dataChecksum = checksum({ n: data.n, p: data.p, layout, x: data.x, y: data.y });
    // warm-up: first upload + a short fit (lazy driver compilation, first-use costs)
    const w0 = performance.now();
    await model.setData(data.x, data.y, data.n, data.p);
    await model.fit({ epochs: 2, alpha: data.alpha });
    const warmupMs = performance.now() - w0;
    res.setup = { deviceInitMs: model.timings.deviceInitMs, compileMs: model.timings.compileMs, warmupMs };
    const reps: Rep[] = [];
    let last;
    for (let r = 0; r < cfg.reps; r++) {
      const up = await model.setData(data.x, data.y, data.n, data.p);
      last = await model.fit({ epochs: cfg.epochs, alpha: data.alpha });
      reps.push({ transferInMs: up, trainMs: last.timings.trainMs, msPerEpoch: last.timings.msPerEpoch, gpuMs: last.timings.gpuMs, transferOutMs: last.timings.downloadMs,
        totalMs: up + last.timings.trainMs + last.timings.downloadMs });
    }
    res.reps = reps;
    res.median = summarize(reps);
    res.mse = last!.mse; res.r2 = last!.r2;
    res.thetaHead = Array.from(last!.theta.slice(0, 5)); res.thetaNorm = Math.sqrt(last!.theta.reduce((s, v) => s + v * v, 0));
    if (cfg.lossEvery) {
      const h = await model.fit({ epochs: cfg.epochs, alpha: data.alpha, lossEvery: cfg.lossEvery });
      res.lossHistory = h.lossHistory;
    }
  } catch (e: any) {
    res.status = 'error'; res.error = String(e?.message ?? e);
  } finally {
    model.dispose();
  }
  void t0;
  return res;
}

function summarize(reps: Rep[]) {
  const g = (f: (r: Rep) => number) => median(reps.map(f));
  const gpu = reps.every((r) => r.gpuMs !== null) ? g((r) => r.gpuMs as number) : null;
  return { transferInMs: g((r) => r.transferInMs), trainMs: g((r) => r.trainMs), msPerEpoch: g((r) => r.msPerEpoch), gpuMs: gpu, transferOutMs: g((r) => r.transferOutMs), totalMs: g((r) => r.totalMs) };
}

async function runTfjs(cfg: CaseConfig, backend: 'webgpu' | 'webgl'): Promise<CaseResult> {
  const data = getData(cfg, 'row');
  const res: CaseResult = { platform: `tfjs-${backend}`, dataset: data.dsName, n: data.n, d: data.p - 1, p: data.p, epochs: cfg.epochs, alpha: data.alpha, status: 'ok' };
  try {
    const b0 = performance.now();
    await tf.setBackend(backend);
    await tf.ready();
    if (tf.getBackend() !== backend) throw new Error(`backend ${backend} unavailable (got ${tf.getBackend()})`);
    const backendInitMs = performance.now() - b0;
    const { n, p, alpha } = data;
    let ybar = 0; for (let i = 0; i < n; i++) ybar += data.y[i]; ybar /= n;
    let sst = 0; for (let i = 0; i < n; i++) sst += (data.y[i] - ybar) ** 2;

    const oneRun = async (epochs: number, timed: boolean) => {
      const u0 = performance.now();
      const X = tf.tensor2d(data.x, [n, p]);
      const y = tf.tensor2d(data.y, [n, 1]);
      const theta = tf.variable(tf.zeros([p, 1]));
      await X.slice([0, 0], [1, 1]).data(); // force the host -> device copy
      await y.slice([0, 0], [1, 1]).data();
      const transferInMs = performance.now() - u0;
      const a = alpha / n;
      const t0 = performance.now();
      for (let e = 0; e < epochs; e++) {
        tf.tidy(() => {
          const r = tf.sub(tf.matMul(X, theta), y);                 // n x 1
          const g = tf.matMul(X, r, true, false);                    // p x 1  (X^T r)
          theta.assign(tf.sub(theta, tf.mul(g, a)));
        });
      }
      const thetaHost = await theta.data();                           // synchronises with the device (also reads theta back)
      const wall = performance.now() - t0;                            // includes the final sync; theta readback (p floats) is negligible
      const readMs = 0;
      let mse = NaN;
      if (timed) {
        mse = (await tf.tidy(() => tf.mean(tf.square(tf.sub(tf.matMul(X, theta), y)))).data())[0];
      }
      X.dispose(); y.dispose(); theta.dispose();
      return { transferInMs, wall, readMs, thetaHost, mse };
    };
    const w0 = performance.now();
    await oneRun(2, false);
    const warmupMs = performance.now() - w0;
    res.setup = { deviceInitMs: 0, compileMs: 0, warmupMs, backendInitMs };
    const reps: Rep[] = [];
    let last: any;
    for (let r = 0; r < cfg.reps; r++) {
      last = await oneRun(cfg.epochs, true);
      reps.push({ transferInMs: last.transferInMs, trainMs: last.wall, msPerEpoch: last.wall / cfg.epochs, gpuMs: null, transferOutMs: last.readMs,
        totalMs: last.transferInMs + last.wall });
    }
    res.reps = reps; res.median = summarize(reps);
    res.mse = last.mse; res.r2 = 1 - (last.mse * n) / sst;
    res.thetaHead = Array.from(last.thetaHost.slice(0, 5)) as number[];
    res.thetaNorm = Math.sqrt((Array.from(last.thetaHost) as number[]).reduce((s, v) => s + v * v, 0));
  } catch (e: any) {
    res.status = 'error'; res.error = String(e?.message ?? e);
  }
  return res;
}

/** Same-machine CPU reference: single-threaded JS, row-major Float32Array, f64 accumulation. */
async function runCpuJs(cfg: CaseConfig): Promise<CaseResult> {
  const data = getData(cfg, 'row');
  const res: CaseResult = { platform: 'cpu-js', dataset: data.dsName, n: data.n, d: data.p - 1, p: data.p, epochs: cfg.epochs, alpha: data.alpha, status: 'ok' };
  try {
    const { n, p, alpha, x, y } = data;
    const ybar = y.reduce((s, v) => s + v, 0) / n;
    let sst = 0; for (let i = 0; i < n; i++) sst += (y[i] - ybar) ** 2;
    const run = (epochs: number) => {
      const theta = new Float64Array(p), grad = new Float64Array(p), r = new Float32Array(n);
      const t0 = performance.now();
      for (let e = 0; e < epochs; e++) {
        grad.fill(0);
        for (let i = 0; i < n; i++) {
          const o = i * p; let acc = 0;
          for (let j = 0; j < p; j++) acc += x[o + j] * theta[j];
          const ri = acc - y[i]; r[i] = ri;
          for (let j = 0; j < p; j++) grad[j] += x[o + j] * ri;
        }
        const a = alpha / n;
        for (let j = 0; j < p; j++) theta[j] -= a * grad[j];
      }
      const wall = performance.now() - t0;
      let mse = 0;
      for (let i = 0; i < n; i++) { let acc = 0; const o = i * p; for (let j = 0; j < p; j++) acc += x[o + j] * theta[j]; mse += (acc - y[i]) ** 2; }
      return { wall, theta, mse: mse / n };
    };
    const w0 = performance.now(); run(2); res.setup = { deviceInitMs: 0, compileMs: 0, warmupMs: performance.now() - w0 };
    const reps: Rep[] = []; let last: any;
    for (let k = 0; k < cfg.reps; k++) {
      last = run(cfg.epochs);
      reps.push({ transferInMs: 0, trainMs: last.wall, msPerEpoch: last.wall / cfg.epochs, gpuMs: null, transferOutMs: 0, totalMs: last.wall });
      await new Promise((r) => setTimeout(r, 0));
    }
    res.reps = reps; res.median = summarize(reps);
    res.mse = last.mse; res.r2 = 1 - (last.mse * n) / sst;
    res.thetaHead = Array.from(last.theta.slice(0, 5)) as number[];
    res.thetaNorm = Math.sqrt((Array.from(last.theta) as number[]).reduce((s, v) => s + v * v, 0));
  } catch (e: any) { res.status = 'error'; res.error = String(e?.message ?? e); }
  return res;
}

export async function runCase(cfg: CaseConfig): Promise<CaseResult> {
  switch (cfg.platform) {
    case 'webgpu-optimized': return runWebGPU(cfg, 'optimized');
    case 'webgpu-naive': return runWebGPU(cfg, 'naive');
    case 'tfjs-webgpu': return runTfjs(cfg, 'webgpu');
    case 'tfjs-webgl': return runTfjs(cfg, 'webgl');
    case 'cpu-js': return runCpuJs(cfg);
  }
}

/** Machine / browser description for the paper. */
export async function environmentInfo() {
  const out: any = { userAgent: navigator.userAgent, hardwareConcurrency: navigator.hardwareConcurrency, deviceMemoryGB: (navigator as any).deviceMemory ?? null };
  const a = await navigator.gpu?.requestAdapter();
  if (a) out.adapter = { vendor: a.info.vendor, architecture: a.info.architecture, device: a.info.device, description: a.info.description, subgroupMinSize: (a.info as any).subgroupMinSize, subgroupMaxSize: (a.info as any).subgroupMaxSize, features: [...a.features], limits: { maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize, maxComputeInvocationsPerWorkgroup: a.limits.maxComputeInvocationsPerWorkgroup, maxComputeWorkgroupStorageSize: a.limits.maxComputeWorkgroupStorageSize } };
  if (typeof tf !== 'undefined') out.tfjsVersion = tf.version?.tfjs ?? tf.version;
  return out;
}

/** Correctness check of the WebGPU kernels against a float64 CPU implementation. */
export async function verify(n: number, d: number, epochs: number, alpha: number, variant: 'optimized' | 'naive', maxBindingBytes?: number) {
  const layout: Layout = variant === 'optimized' ? 'col' : 'row';
  const x = generateX(n, d, layout), y = generateY(n, d), p = d + 1;
  const cpu = cpuGradientDescent(x, y, n, p, layout, epochs, alpha);
  const model = await WebGPULinReg.create({ variant, maxBindingBytes });
  try {
    await model.setData(x, y, n, p);
    const g = await model.fit({ epochs, alpha, lossEvery: Math.max(1, Math.floor(epochs / 10)) });
    let maxAbs = 0, maxRel = 0;
    for (let j = 0; j < p; j++) { const e = Math.abs(g.theta[j] - cpu.theta[j]); maxAbs = Math.max(maxAbs, e); maxRel = Math.max(maxRel, e / Math.max(1e-6, Math.abs(cpu.theta[j]))); }
    const mseRel = Math.abs(g.mse - cpu.mse) / cpu.mse;
    let lossRel = 0;
    for (const h of g.lossHistory) lossRel = Math.max(lossRel, Math.abs(h.mse - cpu.lossHistory[h.epoch]) / cpu.lossHistory[h.epoch]);
    return { variant, n, d, epochs, maxBindingBytes: maxBindingBytes ?? null, blocks: maxBindingBytes ? Math.ceil(p / Math.max(1, Math.floor(maxBindingBytes / (4 * n)))) : 1, maxAbsThetaErr: maxAbs, maxRelThetaErr: maxRel, mseGpu: g.mse, mseCpu: cpu.mse, mseRelErr: mseRel, r2Gpu: g.r2, r2Cpu: cpu.r2, maxLossHistRelErr: lossRel };
  } finally { model.dispose(); }
}

export { loadCalifornia, loadCovertype } from './real_data';

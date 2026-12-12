/**
 * WebGPU batch-gradient-descent linear regression.
 *
 *   theta := theta - (alpha / m) * X^T (X theta - y)
 *
 * No machine-learning library is used: the only dependencies are the WebGPU API of the browser
 * and the WGSL compute shaders in src/wgsl.  Two kernel sets are provided:
 *   'optimized' : column-major X, theta staged in workgroup memory, two-stage parallel
 *                 reduction (tree reduction in workgroup memory + chunk partials),
 *   'naive'     : row-major X, one thread per feature, no shared memory (ablation baseline).
 */
import residualWGSL from '../wgsl/residual.wgsl';
import gradientWGSL from '../wgsl/gradient.wgsl';
import updateWGSL from '../wgsl/update.wgsl';
import sumsqWGSL from '../wgsl/sumsq.wgsl';
import residualNaiveWGSL from '../wgsl/residual_naive.wgsl';
import gradientNaiveWGSL from '../wgsl/gradient_naive.wgsl';

export type Variant = 'optimized' | 'naive';

export interface CreateOptions {
  variant?: Variant;
  /** request the timestamp-query feature (GPU-side timing) when the adapter supports it */
  gpuTimestamps?: boolean;
  /** testing aid: pretend that a storage binding can hold at most this many bytes (forces multi-block X) */
  maxBindingBytes?: number;
}

export interface FitOptions {
  epochs: number;
  alpha: number;
  /** record the MSE every `lossEvery` epochs (0 = never; recording adds a small reduction kernel) */
  lossEvery?: number;
  /** epochs recorded in each queue.submit() (default 10) */
  epochsPerSubmit?: number;
}

export interface FitResult {
  theta: Float32Array;
  /** MSE of the FINAL parameters (computed after training, outside the timed region) */
  mse: number;
  r2: number;
  lossHistory: { epoch: number; mse: number }[];
  timings: {
    /** wall-clock of the training loop: first submit -> onSubmittedWorkDone (ms) */
    trainMs: number;
    msPerEpoch: number;
    /** sum of GPU pass durations from timestamp queries (ms), null if unavailable */
    gpuMs: number | null;
    /** reading theta back (device -> host) (ms) */
    downloadMs: number;
  };
}

export interface SetupTimings {
  /** requestAdapter + requestDevice (ms) */
  deviceInitMs: number;
  /** createComputePipelineAsync for all kernels (ms) */
  compileMs: number;
  /** allocation + host -> device copy of X and y until the queue is idle (ms) */
  uploadMs: number;
}

const WG = 256;
const MAX_COLS = 512; // size of the theta cache in residual.wgsl
const MAX_RECORDS = 4096;

function nowMs(): number { return performance.now(); }

export class WebGPULinReg {
  readonly variant: Variant;
  readonly device: GPUDevice;
  readonly adapterInfo: { vendor: string; architecture: string; device: string; description: string; isFallback: boolean };
  readonly limits: { maxStorageBufferBindingSize: number; maxBufferSize: number };  // effective limits used by this library
  readonly timings: SetupTimings = { deviceInitMs: 0, compileMs: 0, uploadMs: 0 };
  readonly hasTimestamps: boolean;

  private pipes: Record<string, GPUComputePipeline> = {};
  // data
  private n = 0;
  private p = 0;
  private blocks: { buf: GPUBuffer; col0: number; ncols: number; uni: GPUBuffer; bgRes: GPUBindGroup; bgGrad?: GPUBindGroup }[] = [];
  private bufY!: GPUBuffer;
  private bufR!: GPUBuffer;
  private bufTheta!: GPUBuffer;
  private bufPartial!: GPUBuffer;
  private bufLoss!: GPUBuffer;
  private uniUpdate!: GPUBuffer;
  private bgUpdate!: GPUBindGroup;
  private bgSumsqFinal!: GPUBindGroup;
  private bgSumsq: GPUBindGroup[] = [];
  private uniSumsq: GPUBuffer[] = [];
  private numChunks = 1;
  private chunkRows = 1;
  private ybar = 0;
  private sst = 0;
  private lastLayout: 'row' | 'col' = 'col';

  private constructor(device: GPUDevice, variant: Variant, info: WebGPULinReg['adapterInfo'], limits: WebGPULinReg['limits'], ts: boolean) {
    this.device = device; this.variant = variant; this.adapterInfo = info; this.limits = limits; this.hasTimestamps = ts;
  }

  static async create(opts: CreateOptions = {}): Promise<WebGPULinReg> {
    const variant = opts.variant ?? 'optimized';
    if (!('gpu' in navigator)) throw new Error('WebGPU is not available in this browser');
    const t0 = nowMs();
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter found');
    const wantTs = (opts.gpuTimestamps ?? true) && adapter.features.has('timestamp-query');
    const device = await adapter.requestDevice({
      requiredFeatures: wantTs ? ['timestamp-query'] : [],
      // ask for the largest buffers the adapter offers (defaults are 128 MiB binding / 256 MiB buffer)
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    const info = adapter.info;
    const self = new WebGPULinReg(device, variant,
      { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description, isFallback: (info as any).isFallbackAdapter ?? false },
      { maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize, maxBufferSize: device.limits.maxBufferSize }, wantTs);
    self.timings.deviceInitMs = nowMs() - t0;
    device.lost.then((l) => { if (l.reason !== 'destroyed') console.error('WebGPU device lost:', l.reason, l.message); });
    if (opts.maxBindingBytes) self.limits.maxStorageBufferBindingSize = Math.min(self.limits.maxStorageBufferBindingSize, opts.maxBindingBytes);
    const t1 = nowMs();
    await self.compile();
    self.timings.compileMs = nowMs() - t1;
    return self;
  }

  private async compile(): Promise<void> {
    const d = this.device;
    const mk = (name: string, code: string) =>
      d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code, label: name }), entryPoint: 'main' } })
        .then((p) => { this.pipes[name] = p; });
    const jobs = [mk('sumsq', sumsqWGSL)];
    if (this.variant === 'optimized') {
      jobs.push(mk('residual', residualWGSL), mk('gradient', gradientWGSL), mk('update', updateWGSL));
    } else {
      jobs.push(mk('residual', residualNaiveWGSL), mk('gradient', gradientNaiveWGSL));
    }
    await Promise.all(jobs);
  }

  /** Number of columns of X per storage buffer so that every binding respects the device limit. */
  private colsPerBlock(n: number): number {
    return Math.max(1, Math.floor(this.limits.maxStorageBufferBindingSize / (4 * n)));
  }

  /**
   * Uploads the data. optimized: x must be column-major (p x n); naive: row-major (n x p).
   * Returns the host -> device time (ms).
   */
  async setData(x: Float32Array, y: Float32Array, n: number, p: number): Promise<number> {
    if (x.length !== n * p || y.length !== n) throw new Error('bad dimensions');
    if (p > MAX_COLS) throw new Error(`p=${p} exceeds MAX_COLS=${MAX_COLS}`);
    if (Math.ceil(n / WG) > 65535) throw new Error('n too large for a 1-D dispatch');
    this.disposeData();
    const d = this.device;
    const t0 = nowMs();
    this.n = n; this.p = p;
    this.numChunks = Math.min(256, Math.max(1, Math.ceil(n / 4096)));
    this.chunkRows = Math.ceil(n / this.numChunks);
    const S = GPUBufferUsage.STORAGE, DST = GPUBufferUsage.COPY_DST, SRC = GPUBufferUsage.COPY_SRC, UNI = GPUBufferUsage.UNIFORM;

    const upload = (data: Float32Array, usage: number, label: string): GPUBuffer => {
      const buf = d.createBuffer({ size: Math.ceil(data.byteLength / 4) * 4, usage, mappedAtCreation: true, label });
      new Float32Array(buf.getMappedRange()).set(data);
      buf.unmap();
      return buf;
    };
    this.bufY = upload(y, S | DST, 'y');
    this.bufR = d.createBuffer({ size: n * 4, usage: S | SRC, label: 'residual' });
    this.bufTheta = d.createBuffer({ size: p * 4, usage: S | DST | SRC, label: 'theta' });
    this.bufPartial = d.createBuffer({ size: p * this.numChunks * 4, usage: S, label: 'partial' });
    this.bufLoss = d.createBuffer({ size: MAX_RECORDS * this.numChunks * 4, usage: S | SRC, label: 'loss partials' });
    this.uniUpdate = d.createBuffer({ size: 48, usage: UNI | DST, label: 'uniform update' });

    const makeUni = (label: string) => d.createBuffer({ size: 48, usage: UNI | DST, label });
    if (this.variant === 'optimized') {
      const per = this.colsPerBlock(n);
      for (let col0 = 0; col0 < p; col0 += per) {
        const ncols = Math.min(per, p - col0);
        const buf = upload(x.subarray(col0 * n, (col0 + ncols) * n), S | DST, `X block ${col0}`);
        const uni = makeUni(`uniform block ${col0}`);
        const bgRes = d.createBindGroup({
          layout: this.pipes.residual.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: uni } }, { binding: 1, resource: { buffer: buf } }, { binding: 2, resource: { buffer: this.bufY } },
            { binding: 3, resource: { buffer: this.bufTheta } }, { binding: 4, resource: { buffer: this.bufR } }],
        });
        const bgGrad = d.createBindGroup({
          layout: this.pipes.gradient.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: uni } }, { binding: 1, resource: { buffer: buf } }, { binding: 2, resource: { buffer: this.bufR } },
            { binding: 3, resource: { buffer: this.bufPartial } }],
        });
        this.blocks.push({ buf, col0, ncols, uni, bgRes, bgGrad });
      }
      this.bgUpdate = d.createBindGroup({
        layout: this.pipes.update.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.uniUpdate } }, { binding: 1, resource: { buffer: this.bufPartial } }, { binding: 2, resource: { buffer: this.bufTheta } }],
      });
    } else {
      if (n * p * 4 > this.limits.maxStorageBufferBindingSize) throw new Error('naive variant needs X in a single storage binding');
      const buf = upload(x, S | DST, 'X (row-major)');
      const uni = makeUni('uniform naive');
      const bgRes = d.createBindGroup({
        layout: this.pipes.residual.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: uni } }, { binding: 1, resource: { buffer: buf } }, { binding: 2, resource: { buffer: this.bufY } },
          { binding: 3, resource: { buffer: this.bufTheta } }, { binding: 4, resource: { buffer: this.bufR } }],
      });
      const bgGrad = d.createBindGroup({
        layout: this.pipes.gradient.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: uni } }, { binding: 1, resource: { buffer: buf } }, { binding: 2, resource: { buffer: this.bufR } },
          { binding: 3, resource: { buffer: this.bufTheta } }],
      });
      this.blocks.push({ buf, col0: 0, ncols: p, uni, bgRes, bgGrad });
    }
    // sum-of-squares bind groups: slot 0..MAX_RECORDS-1 created lazily in fit(); the final-evaluation slot is the last one
    this.bgSumsq = [];
    this.uniSumsq = [];

    // data statistics for R^2 (float64 on the host)
    let s = 0; for (let i = 0; i < n; i++) s += y[i];
    this.ybar = s / n;
    let sst = 0; for (let i = 0; i < n; i++) { const dv = y[i] - this.ybar; sst += dv * dv; }
    this.sst = sst;

    await d.queue.onSubmittedWorkDone();
    this.timings.uploadMs = nowMs() - t0;
    return this.timings.uploadMs;
  }

  private writeUniforms(alpha: number): void {
    const q = this.device.queue;
    const mk = (col0: number, ncols: number, first: number, slotOffset: number) => {
      const b = new ArrayBuffer(48);
      const u = new Uint32Array(b); const f = new Float32Array(b);
      u[0] = this.n; u[1] = this.p; u[2] = col0; u[3] = ncols; u[4] = this.numChunks; u[5] = this.chunkRows; u[6] = first; u[7] = slotOffset;
      f[8] = alpha / this.n; f[9] = 1 / this.n;
      return b;
    };
    this.blocks.forEach((blk, k) => q.writeBuffer(blk.uni, 0, mk(blk.col0, blk.ncols, k === 0 ? 1 : 0, 0)));
    if (this.variant === 'optimized') q.writeBuffer(this.uniUpdate, 0, mk(0, this.p, 1, 0));
  }

  private ensureSumsqSlots(count: number): void {
    const d = this.device;
    while (this.bgSumsq.length < count) {
      const slot = this.bgSumsq.length;
      const uni = d.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: `uniform sumsq ${slot}` });
      const b = new ArrayBuffer(48); const u = new Uint32Array(b);
      u[0] = this.n; u[1] = this.p; u[4] = this.numChunks; u[5] = this.chunkRows; u[7] = slot * this.numChunks;
      d.queue.writeBuffer(uni, 0, b);
      this.uniSumsq.push(uni);
      this.bgSumsq.push(d.createBindGroup({
        layout: this.pipes.sumsq.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: uni } }, { binding: 1, resource: { buffer: this.bufR } }, { binding: 2, resource: { buffer: this.bufLoss } }],
      }));
    }
  }

  private encodeResidual(pass: GPUComputePassEncoder): void {
    pass.setPipeline(this.pipes.residual);
    for (const blk of this.blocks) {
      pass.setBindGroup(0, blk.bgRes);
      pass.dispatchWorkgroups(Math.ceil(this.n / WG));
    }
  }

  private encodeEpoch(pass: GPUComputePassEncoder, recordSlot: number): void {
    this.encodeResidual(pass);
    if (recordSlot >= 0) {
      pass.setPipeline(this.pipes.sumsq);
      pass.setBindGroup(0, this.bgSumsq[recordSlot]);
      pass.dispatchWorkgroups(this.numChunks);
    }
    if (this.variant === 'optimized') {
      pass.setPipeline(this.pipes.gradient);
      for (const blk of this.blocks) {
        pass.setBindGroup(0, blk.bgGrad!);
        pass.dispatchWorkgroups(this.numChunks, blk.ncols);
      }
      pass.setPipeline(this.pipes.update);
      pass.setBindGroup(0, this.bgUpdate);
      pass.dispatchWorkgroups(Math.ceil(this.p / 64));
    } else {
      pass.setPipeline(this.pipes.gradient);
      pass.setBindGroup(0, this.blocks[0].bgGrad!);
      pass.dispatchWorkgroups(Math.ceil(this.p / 64));
    }
  }

  async fit(opts: FitOptions): Promise<FitResult> {
    const d = this.device;
    const { epochs, alpha } = opts;
    const lossEvery = opts.lossEvery ?? 0;
    const perSubmit = Math.max(1, opts.epochsPerSubmit ?? 10);
    this.writeUniforms(alpha);
    d.queue.writeBuffer(this.bufTheta, 0, new Float32Array(this.p)); // theta0 = 0
    const recordEpochs: number[] = [];
    if (lossEvery > 0) for (let e = 0; e < epochs; e += lossEvery) recordEpochs.push(e);
    if (recordEpochs.length + 1 > MAX_RECORDS) throw new Error('too many loss records');
    this.ensureSumsqSlots(recordEpochs.length + 1);
    const recSlot = new Map<number, number>(recordEpochs.map((e, k) => [e, k]));
    await d.queue.onSubmittedWorkDone();

    const nSubmits = Math.ceil(epochs / perSubmit);
    const useTs = this.hasTimestamps;
    const qs = useTs ? d.createQuerySet({ type: 'timestamp', count: nSubmits * 2 }) : null;
    const tsBuf = useTs ? d.createBuffer({ size: nSubmits * 2 * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;

    // Pre-encode all command buffers so that JS encoding cost is not measured as GPU time.
    const cmds: GPUCommandBuffer[] = [];
    for (let s = 0; s < nSubmits; s++) {
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass(useTs ? { timestampWrites: { querySet: qs!, beginningOfPassWriteIndex: 2 * s, endOfPassWriteIndex: 2 * s + 1 } } : undefined);
      for (let e = s * perSubmit; e < Math.min(epochs, (s + 1) * perSubmit); e++) this.encodeEpoch(pass, recSlot.get(e) ?? -1);
      pass.end();
      cmds.push(enc.finish());
    }
    const t0 = nowMs();
    for (const c of cmds) d.queue.submit([c]);
    await d.queue.onSubmittedWorkDone();
    const trainMs = nowMs() - t0;

    let gpuMs: number | null = null;
    if (useTs) {
      const enc = d.createCommandEncoder();
      enc.resolveQuerySet(qs!, 0, nSubmits * 2, tsBuf!, 0);
      const rb = d.createBuffer({ size: nSubmits * 2 * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyBufferToBuffer(tsBuf!, 0, rb, 0, nSubmits * 2 * 8);
      d.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const ts = new BigInt64Array(rb.getMappedRange().slice(0));
      rb.unmap(); rb.destroy();
      let tot = 0n;
      for (let s = 0; s < nSubmits; s++) tot += ts[2 * s + 1] - ts[2 * s];
      gpuMs = Number(tot) / 1e6;
      qs!.destroy(); tsBuf!.destroy();
    }

    // Final evaluation (outside the timed region): residual of the FINAL theta + sum of squares.
    const finalSlot = recordEpochs.length;
    {
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      this.encodeResidual(pass);
      pass.setPipeline(this.pipes.sumsq);
      pass.setBindGroup(0, this.bgSumsq[finalSlot]);
      pass.dispatchWorkgroups(this.numChunks);
      pass.end();
      d.queue.submit([enc.finish()]);
    }
    const totalSlots = recordEpochs.length + 1;
    const t1 = nowMs();
    const enc = d.createCommandEncoder();
    const rbTheta = d.createBuffer({ size: this.p * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const rbLoss = d.createBuffer({ size: totalSlots * this.numChunks * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    enc.copyBufferToBuffer(this.bufTheta, 0, rbTheta, 0, this.p * 4);
    enc.copyBufferToBuffer(this.bufLoss, 0, rbLoss, 0, totalSlots * this.numChunks * 4);
    d.queue.submit([enc.finish()]);
    await rbTheta.mapAsync(GPUMapMode.READ);
    const theta = new Float32Array(rbTheta.getMappedRange().slice(0));
    rbTheta.unmap();
    const downloadMs = nowMs() - t1;
    await rbLoss.mapAsync(GPUMapMode.READ);
    const lossPartials = new Float32Array(rbLoss.getMappedRange().slice(0));
    rbLoss.unmap();
    rbTheta.destroy(); rbLoss.destroy();

    const slotMse = (slot: number) => {
      let s = 0; // float64 accumulation of the chunk partials
      for (let c = 0; c < this.numChunks; c++) s += lossPartials[slot * this.numChunks + c];
      return s / this.n;
    };
    const mse = slotMse(finalSlot);
    return {
      theta, mse, r2: 1 - (mse * this.n) / this.sst,
      lossHistory: recordEpochs.map((e, k) => ({ epoch: e, mse: slotMse(k) })),
      timings: { trainMs, msPerEpoch: trainMs / epochs, gpuMs, downloadMs },
    };
  }

  private disposeData(): void {
    for (const b of this.blocks) { b.buf.destroy(); b.uni.destroy(); }
    this.blocks = [];
    for (const b of [this.bufY, this.bufR, this.bufTheta, this.bufPartial, this.bufLoss, this.uniUpdate]) b?.destroy();
    for (const u of this.uniSumsq) u.destroy();
    this.bgSumsq = []; this.uniSumsq = [];
  }

  dispose(): void { this.disposeData(); this.device.destroy(); }
}

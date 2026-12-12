"use strict";
var LinRegBench = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // bench/browser/bench.ts
  var bench_exports = {};
  __export(bench_exports, {
    dropCache: () => dropCache,
    environmentInfo: () => environmentInfo,
    loadCalifornia: () => loadCalifornia,
    loadCovertype: () => loadCovertype,
    registerDataset: () => registerDataset,
    runCase: () => runCase,
    verify: () => verify
  });

  // src/wgsl/residual.wgsl
  var residual_default = '// residual.wgsl  --  r[i] (+)= sum_{j in block} Xt[j*n + i] * theta[col0 + j]   (first block: r[i] = ... - y[i])\n//\n// Optimised variant. X is stored COLUMN-major (p x n, "Xt"), so for a fixed feature j the\n// 256 threads of a workgroup read 256 consecutive floats (coalesced global loads).\n// theta is staged once per workgroup in workgroup (shared) memory.\n\nstruct Params {\n  n: u32,           // number of rows (instances)\n  p: u32,           // total number of model parameters (features + intercept)\n  col0: u32,        // first global column held by the bound X buffer\n  ncols: u32,       // number of columns held by the bound X buffer\n  num_chunks: u32,  // row-chunks used by the gradient reduction\n  chunk_rows: u32,  // rows per chunk\n  first_block: u32, // 1 -> initialise r with -y, 0 -> accumulate\n  _pad: u32,\n  alpha_over_m: f32,\n  inv_m: f32,\n  _pad2: f32,\n  _pad3: f32,\n}\n\n@group(0) @binding(0) var<uniform> prm: Params;\n@group(0) @binding(1) var<storage, read> xt: array<f32>;\n@group(0) @binding(2) var<storage, read> y: array<f32>;\n@group(0) @binding(3) var<storage, read> theta: array<f32>;\n@group(0) @binding(4) var<storage, read_write> r: array<f32>;\n\nconst WG: u32 = 256u;\nconst MAX_COLS: u32 = 512u;\nvar<workgroup> th: array<f32, MAX_COLS>;\n\n@compute @workgroup_size(256)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>,\n        @builtin(local_invocation_index) li: u32) {\n  // cooperative load of the parameters of this block into shared memory\n  for (var j = li; j < prm.ncols; j += WG) {\n    th[j] = theta[prm.col0 + j];\n  }\n  workgroupBarrier();\n\n  let i = gid.x;\n  if (i < prm.n) {\n    var acc: f32 = 0.0;\n    if (prm.first_block == 0u) {\n      acc = r[i];\n    } else {\n      acc = -y[i];\n    }\n    for (var j = 0u; j < prm.ncols; j++) {\n      acc += xt[j * prm.n + i] * th[j];\n    }\n    r[i] = acc;\n  }\n}\n';

  // src/wgsl/gradient.wgsl
  var gradient_default = "// gradient.wgsl  --  partial gradient  partial[(col0+jl)*num_chunks + c] = sum_{i in chunk c} Xt[jl*n+i] * r[i]\n//\n// Dispatch: (num_chunks, ncols) workgroups of 256 threads.\n//   workgroup (c, jl) reduces the rows of chunk c for feature jl:\n//     1) each thread accumulates a strided slice (coalesced reads of the column),\n//     2) tree reduction in workgroup memory (log2(256) = 8 barrier steps),\n//     3) thread 0 writes one partial sum.  A second kernel (update.wgsl) adds the chunk partials.\n\nstruct Params {\n  n: u32, p: u32, col0: u32, ncols: u32,\n  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,\n  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,\n}\n\n@group(0) @binding(0) var<uniform> prm: Params;\n@group(0) @binding(1) var<storage, read> xt: array<f32>;\n@group(0) @binding(2) var<storage, read> r: array<f32>;\n@group(0) @binding(3) var<storage, read_write> partial: array<f32>;\n\nconst WG: u32 = 256u;\nvar<workgroup> sh: array<f32, 256>;\n\n@compute @workgroup_size(256)\nfn main(@builtin(workgroup_id) wid: vec3<u32>,\n        @builtin(local_invocation_index) li: u32) {\n  let c = wid.x;\n  let jl = wid.y;\n  let start = c * prm.chunk_rows;\n  let end = min(start + prm.chunk_rows, prm.n);\n  let base = jl * prm.n;\n\n  var acc: f32 = 0.0;\n  for (var i = start + li; i < end; i += WG) {\n    acc += xt[base + i] * r[i];\n  }\n  sh[li] = acc;\n  workgroupBarrier();\n\n  for (var s = WG / 2u; s > 0u; s = s >> 1u) {\n    if (li < s) {\n      sh[li] += sh[li + s];\n    }\n    workgroupBarrier();\n  }\n  if (li == 0u) {\n    partial[(prm.col0 + jl) * prm.num_chunks + c] = sh[0];\n  }\n}\n";

  // src/wgsl/update.wgsl
  var update_default = "// update.wgsl  --  theta[j] := theta[j] - (alpha/m) * sum_c partial[j*num_chunks + c]\n// One thread per parameter (p is small, num_chunks <= 256).\n\nstruct Params {\n  n: u32, p: u32, col0: u32, ncols: u32,\n  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,\n  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,\n}\n\n@group(0) @binding(0) var<uniform> prm: Params;\n@group(0) @binding(1) var<storage, read> partial: array<f32>;\n@group(0) @binding(2) var<storage, read_write> theta: array<f32>;\n\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n  let j = gid.x;\n  if (j < prm.p) {\n    var g: f32 = 0.0;\n    for (var c = 0u; c < prm.num_chunks; c++) {\n      g += partial[j * prm.num_chunks + c];\n    }\n    theta[j] = theta[j] - prm.alpha_over_m * g;\n  }\n}\n";

  // src/wgsl/sumsq.wgsl
  var sumsq_default = "// sumsq.wgsl  --  partial sums of r[i]^2 (used for the MSE).  One workgroup per row chunk,\n// tree reduction in workgroup memory, one partial per chunk written at slot_offset + chunk.\n\nstruct Params {\n  n: u32, p: u32, col0: u32, ncols: u32,\n  num_chunks: u32, chunk_rows: u32, first_block: u32, slot_offset: u32,\n  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,\n}\n\n@group(0) @binding(0) var<uniform> prm: Params;\n@group(0) @binding(1) var<storage, read> r: array<f32>;\n@group(0) @binding(2) var<storage, read_write> out: array<f32>;\n\nconst WG: u32 = 256u;\nvar<workgroup> sh: array<f32, 256>;\n\n@compute @workgroup_size(256)\nfn main(@builtin(workgroup_id) wid: vec3<u32>,\n        @builtin(local_invocation_index) li: u32) {\n  let c = wid.x;\n  let start = c * prm.chunk_rows;\n  let end = min(start + prm.chunk_rows, prm.n);\n  var acc: f32 = 0.0;\n  for (var i = start + li; i < end; i += WG) {\n    let v = r[i];\n    acc += v * v;\n  }\n  sh[li] = acc;\n  workgroupBarrier();\n  for (var s = WG / 2u; s > 0u; s = s >> 1u) {\n    if (li < s) { sh[li] += sh[li + s]; }\n    workgroupBarrier();\n  }\n  if (li == 0u) { out[prm.slot_offset + c] = sh[0]; }\n}\n";

  // src/wgsl/residual_naive.wgsl
  var residual_naive_default = "// residual_naive.wgsl -- baseline GPU kernel for the ablation study.\n// X is ROW-major (n x p): thread i reads X[i*p + j]; consecutive threads are p floats apart\n// (uncoalesced) and theta is read from global memory (no workgroup memory).\nstruct Params {\n  n: u32, p: u32, col0: u32, ncols: u32,\n  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,\n  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,\n}\n@group(0) @binding(0) var<uniform> prm: Params;\n@group(0) @binding(1) var<storage, read> x: array<f32>;\n@group(0) @binding(2) var<storage, read> y: array<f32>;\n@group(0) @binding(3) var<storage, read> theta: array<f32>;\n@group(0) @binding(4) var<storage, read_write> r: array<f32>;\n\n@compute @workgroup_size(256)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n  let i = gid.x;\n  if (i < prm.n) {\n    var acc: f32 = 0.0;\n    for (var j = 0u; j < prm.p; j++) {\n      acc += x[i * prm.p + j] * theta[j];\n    }\n    r[i] = acc - y[i];\n  }\n}\n";

  // src/wgsl/gradient_naive.wgsl
  var gradient_naive_default = "// gradient_naive.wgsl -- baseline GPU kernel for the ablation study.\n// One THREAD per feature loops over ALL rows (only p threads are active, no reduction tree),\n// and also applies the update directly: theta[j] -= (alpha/m) * sum_i X[i*p+j] * r[i].\nstruct Params {\n  n: u32, p: u32, col0: u32, ncols: u32,\n  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,\n  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,\n}\n@group(0) @binding(0) var<uniform> prm: Params;\n@group(0) @binding(1) var<storage, read> x: array<f32>;\n@group(0) @binding(2) var<storage, read> r: array<f32>;\n@group(0) @binding(3) var<storage, read_write> theta: array<f32>;\n\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n  let j = gid.x;\n  if (j < prm.p) {\n    var g: f32 = 0.0;\n    for (var i = 0u; i < prm.n; i++) {\n      g += x[i * prm.p + j] * r[i];\n    }\n    theta[j] = theta[j] - prm.alpha_over_m * g;\n  }\n}\n";

  // src/ts/webgpu_linreg.ts
  var WG = 256;
  var MAX_COLS = 512;
  var MAX_RECORDS = 4096;
  function nowMs() {
    return performance.now();
  }
  var WebGPULinReg = class _WebGPULinReg {
    variant;
    device;
    adapterInfo;
    limits;
    // effective limits used by this library
    timings = { deviceInitMs: 0, compileMs: 0, uploadMs: 0 };
    hasTimestamps;
    pipes = {};
    // data
    n = 0;
    p = 0;
    blocks = [];
    bufY;
    bufR;
    bufTheta;
    bufPartial;
    bufLoss;
    uniUpdate;
    bgUpdate;
    bgSumsqFinal;
    bgSumsq = [];
    uniSumsq = [];
    numChunks = 1;
    chunkRows = 1;
    ybar = 0;
    sst = 0;
    lastLayout = "col";
    constructor(device, variant, info, limits, ts) {
      this.device = device;
      this.variant = variant;
      this.adapterInfo = info;
      this.limits = limits;
      this.hasTimestamps = ts;
    }
    static async create(opts = {}) {
      const variant = opts.variant ?? "optimized";
      if (!("gpu" in navigator)) throw new Error("WebGPU is not available in this browser");
      const t0 = nowMs();
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) throw new Error("No WebGPU adapter found");
      const wantTs = (opts.gpuTimestamps ?? true) && adapter.features.has("timestamp-query");
      const device = await adapter.requestDevice({
        requiredFeatures: wantTs ? ["timestamp-query"] : [],
        // ask for the largest buffers the adapter offers (defaults are 128 MiB binding / 256 MiB buffer)
        requiredLimits: {
          maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
          maxBufferSize: adapter.limits.maxBufferSize
        }
      });
      const info = adapter.info;
      const self = new _WebGPULinReg(
        device,
        variant,
        { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description, isFallback: info.isFallbackAdapter ?? false },
        { maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize, maxBufferSize: device.limits.maxBufferSize },
        wantTs
      );
      self.timings.deviceInitMs = nowMs() - t0;
      device.lost.then((l) => {
        if (l.reason !== "destroyed") console.error("WebGPU device lost:", l.reason, l.message);
      });
      if (opts.maxBindingBytes) self.limits.maxStorageBufferBindingSize = Math.min(self.limits.maxStorageBufferBindingSize, opts.maxBindingBytes);
      const t1 = nowMs();
      await self.compile();
      self.timings.compileMs = nowMs() - t1;
      return self;
    }
    async compile() {
      const d = this.device;
      const mk = (name, code) => d.createComputePipelineAsync({ layout: "auto", compute: { module: d.createShaderModule({ code, label: name }), entryPoint: "main" } }).then((p) => {
        this.pipes[name] = p;
      });
      const jobs = [mk("sumsq", sumsq_default)];
      if (this.variant === "optimized") {
        jobs.push(mk("residual", residual_default), mk("gradient", gradient_default), mk("update", update_default));
      } else {
        jobs.push(mk("residual", residual_naive_default), mk("gradient", gradient_naive_default));
      }
      await Promise.all(jobs);
    }
    /** Number of columns of X per storage buffer so that every binding respects the device limit. */
    colsPerBlock(n) {
      return Math.max(1, Math.floor(this.limits.maxStorageBufferBindingSize / (4 * n)));
    }
    /**
     * Uploads the data. optimized: x must be column-major (p x n); naive: row-major (n x p).
     * Returns the host -> device time (ms).
     */
    async setData(x, y, n, p) {
      if (x.length !== n * p || y.length !== n) throw new Error("bad dimensions");
      if (p > MAX_COLS) throw new Error(`p=${p} exceeds MAX_COLS=${MAX_COLS}`);
      if (Math.ceil(n / WG) > 65535) throw new Error("n too large for a 1-D dispatch");
      this.disposeData();
      const d = this.device;
      const t0 = nowMs();
      this.n = n;
      this.p = p;
      this.numChunks = Math.min(256, Math.max(1, Math.ceil(n / 4096)));
      this.chunkRows = Math.ceil(n / this.numChunks);
      const S = GPUBufferUsage.STORAGE, DST = GPUBufferUsage.COPY_DST, SRC = GPUBufferUsage.COPY_SRC, UNI = GPUBufferUsage.UNIFORM;
      const upload = (data, usage, label) => {
        const buf = d.createBuffer({ size: Math.ceil(data.byteLength / 4) * 4, usage, mappedAtCreation: true, label });
        new Float32Array(buf.getMappedRange()).set(data);
        buf.unmap();
        return buf;
      };
      this.bufY = upload(y, S | DST, "y");
      this.bufR = d.createBuffer({ size: n * 4, usage: S | SRC, label: "residual" });
      this.bufTheta = d.createBuffer({ size: p * 4, usage: S | DST | SRC, label: "theta" });
      this.bufPartial = d.createBuffer({ size: p * this.numChunks * 4, usage: S, label: "partial" });
      this.bufLoss = d.createBuffer({ size: MAX_RECORDS * this.numChunks * 4, usage: S | SRC, label: "loss partials" });
      this.uniUpdate = d.createBuffer({ size: 48, usage: UNI | DST, label: "uniform update" });
      const makeUni = (label) => d.createBuffer({ size: 48, usage: UNI | DST, label });
      if (this.variant === "optimized") {
        const per = this.colsPerBlock(n);
        for (let col0 = 0; col0 < p; col0 += per) {
          const ncols = Math.min(per, p - col0);
          const buf = upload(x.subarray(col0 * n, (col0 + ncols) * n), S | DST, `X block ${col0}`);
          const uni = makeUni(`uniform block ${col0}`);
          const bgRes = d.createBindGroup({
            layout: this.pipes.residual.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uni } },
              { binding: 1, resource: { buffer: buf } },
              { binding: 2, resource: { buffer: this.bufY } },
              { binding: 3, resource: { buffer: this.bufTheta } },
              { binding: 4, resource: { buffer: this.bufR } }
            ]
          });
          const bgGrad = d.createBindGroup({
            layout: this.pipes.gradient.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uni } },
              { binding: 1, resource: { buffer: buf } },
              { binding: 2, resource: { buffer: this.bufR } },
              { binding: 3, resource: { buffer: this.bufPartial } }
            ]
          });
          this.blocks.push({ buf, col0, ncols, uni, bgRes, bgGrad });
        }
        this.bgUpdate = d.createBindGroup({
          layout: this.pipes.update.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: this.uniUpdate } }, { binding: 1, resource: { buffer: this.bufPartial } }, { binding: 2, resource: { buffer: this.bufTheta } }]
        });
      } else {
        if (n * p * 4 > this.limits.maxStorageBufferBindingSize) throw new Error("naive variant needs X in a single storage binding");
        const buf = upload(x, S | DST, "X (row-major)");
        const uni = makeUni("uniform naive");
        const bgRes = d.createBindGroup({
          layout: this.pipes.residual.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uni } },
            { binding: 1, resource: { buffer: buf } },
            { binding: 2, resource: { buffer: this.bufY } },
            { binding: 3, resource: { buffer: this.bufTheta } },
            { binding: 4, resource: { buffer: this.bufR } }
          ]
        });
        const bgGrad = d.createBindGroup({
          layout: this.pipes.gradient.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uni } },
            { binding: 1, resource: { buffer: buf } },
            { binding: 2, resource: { buffer: this.bufR } },
            { binding: 3, resource: { buffer: this.bufTheta } }
          ]
        });
        this.blocks.push({ buf, col0: 0, ncols: p, uni, bgRes, bgGrad });
      }
      this.bgSumsq = [];
      this.uniSumsq = [];
      let s = 0;
      for (let i = 0; i < n; i++) s += y[i];
      this.ybar = s / n;
      let sst = 0;
      for (let i = 0; i < n; i++) {
        const dv = y[i] - this.ybar;
        sst += dv * dv;
      }
      this.sst = sst;
      await d.queue.onSubmittedWorkDone();
      this.timings.uploadMs = nowMs() - t0;
      return this.timings.uploadMs;
    }
    writeUniforms(alpha) {
      const q = this.device.queue;
      const mk = (col0, ncols, first, slotOffset) => {
        const b = new ArrayBuffer(48);
        const u = new Uint32Array(b);
        const f = new Float32Array(b);
        u[0] = this.n;
        u[1] = this.p;
        u[2] = col0;
        u[3] = ncols;
        u[4] = this.numChunks;
        u[5] = this.chunkRows;
        u[6] = first;
        u[7] = slotOffset;
        f[8] = alpha / this.n;
        f[9] = 1 / this.n;
        return b;
      };
      this.blocks.forEach((blk, k) => q.writeBuffer(blk.uni, 0, mk(blk.col0, blk.ncols, k === 0 ? 1 : 0, 0)));
      if (this.variant === "optimized") q.writeBuffer(this.uniUpdate, 0, mk(0, this.p, 1, 0));
    }
    ensureSumsqSlots(count) {
      const d = this.device;
      while (this.bgSumsq.length < count) {
        const slot = this.bgSumsq.length;
        const uni = d.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: `uniform sumsq ${slot}` });
        const b = new ArrayBuffer(48);
        const u = new Uint32Array(b);
        u[0] = this.n;
        u[1] = this.p;
        u[4] = this.numChunks;
        u[5] = this.chunkRows;
        u[7] = slot * this.numChunks;
        d.queue.writeBuffer(uni, 0, b);
        this.uniSumsq.push(uni);
        this.bgSumsq.push(d.createBindGroup({
          layout: this.pipes.sumsq.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: uni } }, { binding: 1, resource: { buffer: this.bufR } }, { binding: 2, resource: { buffer: this.bufLoss } }]
        }));
      }
    }
    encodeResidual(pass) {
      pass.setPipeline(this.pipes.residual);
      for (const blk of this.blocks) {
        pass.setBindGroup(0, blk.bgRes);
        pass.dispatchWorkgroups(Math.ceil(this.n / WG));
      }
    }
    encodeEpoch(pass, recordSlot) {
      this.encodeResidual(pass);
      if (recordSlot >= 0) {
        pass.setPipeline(this.pipes.sumsq);
        pass.setBindGroup(0, this.bgSumsq[recordSlot]);
        pass.dispatchWorkgroups(this.numChunks);
      }
      if (this.variant === "optimized") {
        pass.setPipeline(this.pipes.gradient);
        for (const blk of this.blocks) {
          pass.setBindGroup(0, blk.bgGrad);
          pass.dispatchWorkgroups(this.numChunks, blk.ncols);
        }
        pass.setPipeline(this.pipes.update);
        pass.setBindGroup(0, this.bgUpdate);
        pass.dispatchWorkgroups(Math.ceil(this.p / 64));
      } else {
        pass.setPipeline(this.pipes.gradient);
        pass.setBindGroup(0, this.blocks[0].bgGrad);
        pass.dispatchWorkgroups(Math.ceil(this.p / 64));
      }
    }
    async fit(opts) {
      const d = this.device;
      const { epochs, alpha } = opts;
      const lossEvery = opts.lossEvery ?? 0;
      const perSubmit = Math.max(1, opts.epochsPerSubmit ?? 10);
      this.writeUniforms(alpha);
      d.queue.writeBuffer(this.bufTheta, 0, new Float32Array(this.p));
      const recordEpochs = [];
      if (lossEvery > 0) for (let e = 0; e < epochs; e += lossEvery) recordEpochs.push(e);
      if (recordEpochs.length + 1 > MAX_RECORDS) throw new Error("too many loss records");
      this.ensureSumsqSlots(recordEpochs.length + 1);
      const recSlot = new Map(recordEpochs.map((e, k) => [e, k]));
      await d.queue.onSubmittedWorkDone();
      const nSubmits = Math.ceil(epochs / perSubmit);
      const useTs = this.hasTimestamps;
      const qs = useTs ? d.createQuerySet({ type: "timestamp", count: nSubmits * 2 }) : null;
      const tsBuf = useTs ? d.createBuffer({ size: nSubmits * 2 * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
      const cmds = [];
      for (let s = 0; s < nSubmits; s++) {
        const enc2 = d.createCommandEncoder();
        const pass = enc2.beginComputePass(useTs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * s, endOfPassWriteIndex: 2 * s + 1 } } : void 0);
        for (let e = s * perSubmit; e < Math.min(epochs, (s + 1) * perSubmit); e++) this.encodeEpoch(pass, recSlot.get(e) ?? -1);
        pass.end();
        cmds.push(enc2.finish());
      }
      const t0 = nowMs();
      for (const c of cmds) d.queue.submit([c]);
      await d.queue.onSubmittedWorkDone();
      const trainMs = nowMs() - t0;
      let gpuMs = null;
      if (useTs) {
        const enc2 = d.createCommandEncoder();
        enc2.resolveQuerySet(qs, 0, nSubmits * 2, tsBuf, 0);
        const rb = d.createBuffer({ size: nSubmits * 2 * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        enc2.copyBufferToBuffer(tsBuf, 0, rb, 0, nSubmits * 2 * 8);
        d.queue.submit([enc2.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        const ts = new BigInt64Array(rb.getMappedRange().slice(0));
        rb.unmap();
        rb.destroy();
        let tot = 0n;
        for (let s = 0; s < nSubmits; s++) tot += ts[2 * s + 1] - ts[2 * s];
        gpuMs = Number(tot) / 1e6;
        qs.destroy();
        tsBuf.destroy();
      }
      const finalSlot = recordEpochs.length;
      {
        const enc2 = d.createCommandEncoder();
        const pass = enc2.beginComputePass();
        this.encodeResidual(pass);
        pass.setPipeline(this.pipes.sumsq);
        pass.setBindGroup(0, this.bgSumsq[finalSlot]);
        pass.dispatchWorkgroups(this.numChunks);
        pass.end();
        d.queue.submit([enc2.finish()]);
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
      rbTheta.destroy();
      rbLoss.destroy();
      const slotMse = (slot) => {
        let s = 0;
        for (let c = 0; c < this.numChunks; c++) s += lossPartials[slot * this.numChunks + c];
        return s / this.n;
      };
      const mse = slotMse(finalSlot);
      return {
        theta,
        mse,
        r2: 1 - mse * this.n / this.sst,
        lossHistory: recordEpochs.map((e, k) => ({ epoch: e, mse: slotMse(k) })),
        timings: { trainMs, msPerEpoch: trainMs / epochs, gpuMs, downloadMs }
      };
    }
    disposeData() {
      for (const b of this.blocks) {
        b.buf.destroy();
        b.uni.destroy();
      }
      this.blocks = [];
      for (const b of [this.bufY, this.bufR, this.bufTheta, this.bufPartial, this.bufLoss, this.uniUpdate]) b?.destroy();
      for (const u of this.uniSumsq) u.destroy();
      this.bgSumsq = [];
      this.uniSumsq = [];
    }
    dispose() {
      this.disposeData();
      this.device.destroy();
    }
  };

  // src/ts/data.ts
  var SQRT3 = 1.7320508075688772;
  var SEED_X = 1;
  var SEED_THETA = 2;
  var SEED_NOISE = 3;
  var NOISE_SIGMA = 0.5;
  var TRUE_INTERCEPT = 1;
  function lowbias32(x) {
    x ^= x >>> 16;
    x = Math.imul(x, 2146121005);
    x ^= x >>> 15;
    x = Math.imul(x, 2221713035);
    x ^= x >>> 16;
    return x >>> 0;
  }
  function uniform(seed, counter) {
    const key = Math.imul(seed + 1, 2654435761) >>> 0 ^ counter;
    return lowbias32(key >>> 0) / 4294967296;
  }
  function normalApprox(seed, element) {
    const c = element * 4;
    const s = uniform(seed, c) + uniform(seed, c + 1) + uniform(seed, c + 2) + uniform(seed, c + 3);
    return (s - 2) * SQRT3;
  }
  function trueTheta(d) {
    const t = new Float64Array(d + 1);
    for (let j = 0; j < d; j++) t[j] = uniform(SEED_THETA, j) * 2 - 1;
    t[d] = TRUE_INTERCEPT;
    return t;
  }
  function generateX(n, d, layout) {
    const p = d + 1;
    const x = new Float32Array(n * p);
    if (layout === "row") {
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
  function generateY(n, d) {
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
  function checksum(ds) {
    let sx = 0;
    const rows = Math.min(ds.n, 1e3);
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < ds.p; j++) {
        sx += ds.layout === "row" ? ds.x[i * ds.p + j] : ds.x[j * ds.n + i];
      }
    }
    let sy = 0;
    for (let i = 0; i < rows; i++) sy += ds.y[i];
    return { x: sx, y: sy };
  }
  function toColumnMajor(xRow, n, p) {
    const xt = new Float32Array(n * p);
    for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) xt[j * n + i] = xRow[i * p + j];
    return xt;
  }

  // src/ts/cpu_reference.ts
  function cpuGradientDescent(x, y, n, p, layout, epochs, alpha) {
    const at = (i, j) => layout === "row" ? x[i * p + j] : x[j * n + i];
    const theta = new Float64Array(p);
    const r = new Float64Array(n);
    const g = new Float64Array(p);
    const lossHistory = [];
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
      for (let j = 0; j < p; j++) theta[j] -= alpha / n * g[j];
    }
    const mse = residual();
    let ybar = 0;
    for (let i = 0; i < n; i++) ybar += y[i];
    ybar /= n;
    let sst = 0;
    for (let i = 0; i < n; i++) sst += (y[i] - ybar) ** 2;
    return { theta, mse, r2: 1 - mse * n / sst, lossHistory };
  }
  function lipschitz(x, n, p, layout, iters = 60) {
    const at = (i, j) => layout === "row" ? x[i * p + j] : x[j * n + i];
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
      for (let j = 0; j < p; j++) {
        w[j] /= n;
        nrm += w[j] * w[j];
      }
      lam = Math.sqrt(nrm);
      v = w.map((t) => t / lam);
    }
    return lam;
  }

  // bench/browser/real_data.ts
  function zscoreColumns(a, n, d) {
    for (let j = 0; j < d; j++) {
      let mu = 0;
      for (let i = 0; i < n; i++) mu += a[i * d + j];
      mu /= n;
      let v = 0;
      for (let i = 0; i < n; i++) {
        const t = a[i * d + j] - mu;
        v += t * t;
      }
      let sd = Math.sqrt(v / n);
      if (sd === 0) sd = 1;
      for (let i = 0; i < n; i++) a[i * d + j] = (a[i * d + j] - mu) / sd;
    }
  }
  function withIntercept(a, n, d) {
    const p = d + 1, x = new Float32Array(n * p);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) x[i * p + j] = a[i * d + j];
      x[i * p + d] = 1;
    }
    return x;
  }
  async function loadCalifornia(url) {
    const text = await (await fetch(url)).text();
    const lines = text.trim().split("\n");
    const header = lines[0].split(",");
    const cols = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms", "population", "households", "median_income"];
    const idx = cols.map((c) => header.indexOf(c));
    const iy = header.indexOf("median_house_value");
    const n = lines.length - 1, d = cols.length;
    const X = new Float64Array(n * d), y = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const f = lines[i + 1].split(",");
      for (let j = 0; j < d; j++) X[i * d + j] = f[idx[j]] === "" ? NaN : parseFloat(f[idx[j]]);
      y[i] = Math.fround(parseFloat(f[iy]) / 1e5);
    }
    const jb = cols.indexOf("total_bedrooms");
    const vals = [];
    for (let i = 0; i < n; i++) if (!Number.isNaN(X[i * d + jb])) vals.push(X[i * d + jb]);
    vals.sort((a, b) => a - b);
    const med = vals.length % 2 ? vals[vals.length >> 1] : (vals[vals.length / 2 - 1] + vals[vals.length / 2]) / 2;
    for (let i = 0; i < n; i++) if (Number.isNaN(X[i * d + jb])) X[i * d + jb] = med;
    zscoreColumns(X, n, d);
    return registerDataset("california", withIntercept(X, n, d), y, n, d + 1);
  }
  async function loadCovertype(url) {
    const resp = await fetch(url);
    const stream = resp.body.pipeThrough(new DecompressionStream("gzip")).pipeThrough(new TextDecoderStream());
    const reader = stream.getReader();
    let buf = "", rows = 0;
    const chunks = [];
    let cur = new Float64Array(55 * 65536), curRows = 0;
    const flushRow = (line) => {
      if (!line) return;
      const f = line.split(",");
      for (let j = 0; j < 55; j++) cur[curRows * 55 + j] = +f[j];
      curRows++;
      rows++;
      if (curRows === 65536) {
        chunks.push(cur);
        cur = new Float64Array(55 * 65536);
        curRows = 0;
      }
    };
    for (; ; ) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += value;
      let k;
      while ((k = buf.indexOf("\n")) >= 0) {
        flushRow(buf.slice(0, k));
        buf = buf.slice(k + 1);
      }
    }
    flushRow(buf.trim());
    chunks.push(cur.slice(0, curRows * 55));
    const n = rows, d = 53;
    const X = new Float64Array(n * d), yv = new Float64Array(n);
    let r = 0;
    for (const c of chunks) {
      const m = c.length / 55;
      for (let i = 0; i < m; i++, r++) {
        yv[r] = c[i * 55];
        let o = 0;
        for (let j = 1; j < 55; j++) {
          if (j === 54) continue;
          X[r * d + o++] = c[i * 55 + j];
        }
      }
    }
    let mu = 0;
    for (let i = 0; i < n; i++) mu += yv[i];
    mu /= n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (yv[i] - mu) ** 2;
    const sd = Math.sqrt(v / n);
    const y = new Float32Array(n);
    for (let i = 0; i < n; i++) y[i] = Math.fround((yv[i] - mu) / sd);
    zscoreColumns(X, n, d);
    return registerDataset("covertype", withIntercept(X, n, d), y, n, d + 1);
  }

  // bench/browser/bench.ts
  var registry = /* @__PURE__ */ new Map();
  function registerDataset(name, xRow, y, n, p, alpha) {
    const a = alpha ?? 1 / lipschitz(xRow, n, p, "row");
    const r = { name, n, p, d: p - 1, xRow, y, alpha: a };
    registry.set(name, r);
    return r;
  }
  var cache = null;
  function getData(cfg, layout) {
    if (cfg.dataset && cfg.dataset !== "synthetic") {
      const r = registry.get(cfg.dataset);
      if (!r) throw new Error(`dataset ${cfg.dataset} is not registered`);
      const x = layout === "row" ? r.xRow : toColumnMajor(r.xRow, r.n, r.p);
      return { x, y: r.y, n: r.n, p: r.p, alpha: cfg.alpha ?? r.alpha, dsName: r.name };
    }
    const n = cfg.n, d = cfg.d;
    const key = `synthetic:${n}:${d}:${layout}`;
    if (!cache || cache.key !== key) {
      cache = null;
      cache = { key, x: generateX(n, d, layout), y: generateY(n, d) };
    }
    return { x: cache.x, y: cache.y, n, p: d + 1, alpha: cfg.alpha ?? 0.1, dsName: "synthetic" };
  }
  function dropCache() {
    cache = null;
  }
  function median(a) {
    const s = [...a].sort((u, v) => u - v);
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }
  async function runWebGPU(cfg, variant) {
    const layout = variant === "optimized" ? "col" : "row";
    const t0 = performance.now();
    const model = await WebGPULinReg.create({ variant });
    const data = getData(cfg, layout);
    const res = { platform: `webgpu-${variant}`, dataset: data.dsName, n: data.n, d: data.p - 1, p: data.p, epochs: cfg.epochs, alpha: data.alpha, status: "ok", adapter: { ...model.adapterInfo, limits: model.limits, timestamps: model.hasTimestamps } };
    try {
      res.dataChecksum = checksum({ n: data.n, p: data.p, layout, x: data.x, y: data.y });
      const w0 = performance.now();
      await model.setData(data.x, data.y, data.n, data.p);
      await model.fit({ epochs: 2, alpha: data.alpha });
      const warmupMs = performance.now() - w0;
      res.setup = { deviceInitMs: model.timings.deviceInitMs, compileMs: model.timings.compileMs, warmupMs };
      const reps = [];
      let last;
      for (let r = 0; r < cfg.reps; r++) {
        const up = await model.setData(data.x, data.y, data.n, data.p);
        last = await model.fit({ epochs: cfg.epochs, alpha: data.alpha });
        reps.push({
          transferInMs: up,
          trainMs: last.timings.trainMs,
          msPerEpoch: last.timings.msPerEpoch,
          gpuMs: last.timings.gpuMs,
          transferOutMs: last.timings.downloadMs,
          totalMs: up + last.timings.trainMs + last.timings.downloadMs
        });
      }
      res.reps = reps;
      res.median = summarize(reps);
      res.mse = last.mse;
      res.r2 = last.r2;
      res.thetaHead = Array.from(last.theta.slice(0, 5));
      res.thetaNorm = Math.sqrt(last.theta.reduce((s, v) => s + v * v, 0));
      if (cfg.lossEvery) {
        const h = await model.fit({ epochs: cfg.epochs, alpha: data.alpha, lossEvery: cfg.lossEvery });
        res.lossHistory = h.lossHistory;
      }
    } catch (e) {
      res.status = "error";
      res.error = String(e?.message ?? e);
    } finally {
      model.dispose();
    }
    void t0;
    return res;
  }
  function summarize(reps) {
    const g = (f) => median(reps.map(f));
    const gpu = reps.every((r) => r.gpuMs !== null) ? g((r) => r.gpuMs) : null;
    return { transferInMs: g((r) => r.transferInMs), trainMs: g((r) => r.trainMs), msPerEpoch: g((r) => r.msPerEpoch), gpuMs: gpu, transferOutMs: g((r) => r.transferOutMs), totalMs: g((r) => r.totalMs) };
  }
  async function runTfjs(cfg, backend) {
    const data = getData(cfg, "row");
    const res = { platform: `tfjs-${backend}`, dataset: data.dsName, n: data.n, d: data.p - 1, p: data.p, epochs: cfg.epochs, alpha: data.alpha, status: "ok" };
    try {
      const b0 = performance.now();
      await tf.setBackend(backend);
      await tf.ready();
      if (tf.getBackend() !== backend) throw new Error(`backend ${backend} unavailable (got ${tf.getBackend()})`);
      const backendInitMs = performance.now() - b0;
      const { n, p, alpha } = data;
      let ybar = 0;
      for (let i = 0; i < n; i++) ybar += data.y[i];
      ybar /= n;
      let sst = 0;
      for (let i = 0; i < n; i++) sst += (data.y[i] - ybar) ** 2;
      const oneRun = async (epochs, timed) => {
        const u0 = performance.now();
        const X = tf.tensor2d(data.x, [n, p]);
        const y = tf.tensor2d(data.y, [n, 1]);
        const theta = tf.variable(tf.zeros([p, 1]));
        await X.slice([0, 0], [1, 1]).data();
        await y.slice([0, 0], [1, 1]).data();
        const transferInMs = performance.now() - u0;
        const a = alpha / n;
        const t0 = performance.now();
        for (let e = 0; e < epochs; e++) {
          tf.tidy(() => {
            const r = tf.sub(tf.matMul(X, theta), y);
            const g = tf.matMul(X, r, true, false);
            theta.assign(tf.sub(theta, tf.mul(g, a)));
          });
        }
        const thetaHost = await theta.data();
        const wall = performance.now() - t0;
        const readMs = 0;
        let mse = NaN;
        if (timed) {
          mse = (await tf.tidy(() => tf.mean(tf.square(tf.sub(tf.matMul(X, theta), y)))).data())[0];
        }
        X.dispose();
        y.dispose();
        theta.dispose();
        return { transferInMs, wall, readMs, thetaHost, mse };
      };
      const w0 = performance.now();
      await oneRun(2, false);
      const warmupMs = performance.now() - w0;
      res.setup = { deviceInitMs: 0, compileMs: 0, warmupMs, backendInitMs };
      const reps = [];
      let last;
      for (let r = 0; r < cfg.reps; r++) {
        last = await oneRun(cfg.epochs, true);
        reps.push({
          transferInMs: last.transferInMs,
          trainMs: last.wall,
          msPerEpoch: last.wall / cfg.epochs,
          gpuMs: null,
          transferOutMs: last.readMs,
          totalMs: last.transferInMs + last.wall
        });
      }
      res.reps = reps;
      res.median = summarize(reps);
      res.mse = last.mse;
      res.r2 = 1 - last.mse * n / sst;
      res.thetaHead = Array.from(last.thetaHost.slice(0, 5));
      res.thetaNorm = Math.sqrt(Array.from(last.thetaHost).reduce((s, v) => s + v * v, 0));
    } catch (e) {
      res.status = "error";
      res.error = String(e?.message ?? e);
    }
    return res;
  }
  async function runCpuJs(cfg) {
    const data = getData(cfg, "row");
    const res = { platform: "cpu-js", dataset: data.dsName, n: data.n, d: data.p - 1, p: data.p, epochs: cfg.epochs, alpha: data.alpha, status: "ok" };
    try {
      const { n, p, alpha, x, y } = data;
      const ybar = y.reduce((s, v) => s + v, 0) / n;
      let sst = 0;
      for (let i = 0; i < n; i++) sst += (y[i] - ybar) ** 2;
      const run = (epochs) => {
        const theta = new Float64Array(p), grad = new Float64Array(p), r = new Float32Array(n);
        const t0 = performance.now();
        for (let e = 0; e < epochs; e++) {
          grad.fill(0);
          for (let i = 0; i < n; i++) {
            const o = i * p;
            let acc = 0;
            for (let j = 0; j < p; j++) acc += x[o + j] * theta[j];
            const ri = acc - y[i];
            r[i] = ri;
            for (let j = 0; j < p; j++) grad[j] += x[o + j] * ri;
          }
          const a = alpha / n;
          for (let j = 0; j < p; j++) theta[j] -= a * grad[j];
        }
        const wall = performance.now() - t0;
        let mse = 0;
        for (let i = 0; i < n; i++) {
          let acc = 0;
          const o = i * p;
          for (let j = 0; j < p; j++) acc += x[o + j] * theta[j];
          mse += (acc - y[i]) ** 2;
        }
        return { wall, theta, mse: mse / n };
      };
      const w0 = performance.now();
      run(2);
      res.setup = { deviceInitMs: 0, compileMs: 0, warmupMs: performance.now() - w0 };
      const reps = [];
      let last;
      for (let k = 0; k < cfg.reps; k++) {
        last = run(cfg.epochs);
        reps.push({ transferInMs: 0, trainMs: last.wall, msPerEpoch: last.wall / cfg.epochs, gpuMs: null, transferOutMs: 0, totalMs: last.wall });
        await new Promise((r) => setTimeout(r, 0));
      }
      res.reps = reps;
      res.median = summarize(reps);
      res.mse = last.mse;
      res.r2 = 1 - last.mse * n / sst;
      res.thetaHead = Array.from(last.theta.slice(0, 5));
      res.thetaNorm = Math.sqrt(Array.from(last.theta).reduce((s, v) => s + v * v, 0));
    } catch (e) {
      res.status = "error";
      res.error = String(e?.message ?? e);
    }
    return res;
  }
  async function runCase(cfg) {
    switch (cfg.platform) {
      case "webgpu-optimized":
        return runWebGPU(cfg, "optimized");
      case "webgpu-naive":
        return runWebGPU(cfg, "naive");
      case "tfjs-webgpu":
        return runTfjs(cfg, "webgpu");
      case "tfjs-webgl":
        return runTfjs(cfg, "webgl");
      case "cpu-js":
        return runCpuJs(cfg);
    }
  }
  async function environmentInfo() {
    const out = { userAgent: navigator.userAgent, hardwareConcurrency: navigator.hardwareConcurrency, deviceMemoryGB: navigator.deviceMemory ?? null };
    const a = await navigator.gpu?.requestAdapter();
    if (a) out.adapter = { vendor: a.info.vendor, architecture: a.info.architecture, device: a.info.device, description: a.info.description, subgroupMinSize: a.info.subgroupMinSize, subgroupMaxSize: a.info.subgroupMaxSize, features: [...a.features], limits: { maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize, maxComputeInvocationsPerWorkgroup: a.limits.maxComputeInvocationsPerWorkgroup, maxComputeWorkgroupStorageSize: a.limits.maxComputeWorkgroupStorageSize } };
    if (typeof tf !== "undefined") out.tfjsVersion = tf.version?.tfjs ?? tf.version;
    return out;
  }
  async function verify(n, d, epochs, alpha, variant, maxBindingBytes) {
    const layout = variant === "optimized" ? "col" : "row";
    const x = generateX(n, d, layout), y = generateY(n, d), p = d + 1;
    const cpu = cpuGradientDescent(x, y, n, p, layout, epochs, alpha);
    const model = await WebGPULinReg.create({ variant, maxBindingBytes });
    try {
      await model.setData(x, y, n, p);
      const g = await model.fit({ epochs, alpha, lossEvery: Math.max(1, Math.floor(epochs / 10)) });
      let maxAbs = 0, maxRel = 0;
      for (let j = 0; j < p; j++) {
        const e = Math.abs(g.theta[j] - cpu.theta[j]);
        maxAbs = Math.max(maxAbs, e);
        maxRel = Math.max(maxRel, e / Math.max(1e-6, Math.abs(cpu.theta[j])));
      }
      const mseRel = Math.abs(g.mse - cpu.mse) / cpu.mse;
      let lossRel = 0;
      for (const h of g.lossHistory) lossRel = Math.max(lossRel, Math.abs(h.mse - cpu.lossHistory[h.epoch]) / cpu.lossHistory[h.epoch]);
      return { variant, n, d, epochs, maxBindingBytes: maxBindingBytes ?? null, blocks: maxBindingBytes ? Math.ceil(p / Math.max(1, Math.floor(maxBindingBytes / (4 * n)))) : 1, maxAbsThetaErr: maxAbs, maxRelThetaErr: maxRel, mseGpu: g.mse, mseCpu: cpu.mse, mseRelErr: mseRel, r2Gpu: g.r2, r2Cpu: cpu.r2, maxLossHistRelErr: lossRel };
    } finally {
      model.dispose();
    }
  }
  return __toCommonJS(bench_exports);
})();

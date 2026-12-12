// STREAM-like read-bandwidth ceiling for the WebGPU device (used in the paper, section 5.7).
// Paste into the console of a page with WebGPU (or load as a module). Result: window.__bw
// (median ms per pass and GB/s for 16, 64, 128 and 256 MiB buffers; 7 repetitions each).
(async () => {
  const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const dev = await a.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize } });
  const code = `@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read_write> o: array<f32>;
struct P{n:u32,stride:u32}
@group(0) @binding(2) var<uniform> p:P;
var<workgroup> sh: array<f32,256>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) li:u32){
  let base = w.x*256u*p.stride; var acc=0.0;
  for (var k=0u;k<p.stride;k++){ acc += x[base + k*256u + li]; }
  sh[li]=acc; workgroupBarrier();
  for (var s=128u;s>0u;s=s>>1u){ if(li<s){sh[li]+=sh[li+s];} workgroupBarrier(); }
  if(li==0u){o[w.x]=sh[0];}
}`;
  const pipe = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
  const out = [];
  for (const mib of [16, 64, 128, 256]) {
    const bytes = mib * 1024 * 1024, nf = bytes / 4, stride = 16, wgs = nf / (256 * stride);
    const buf = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(buf, 0, new Float32Array(1 << 20).fill(1), 0, 1 << 20);
    const ob = dev.createBuffer({ size: wgs * 4, usage: GPUBufferUsage.STORAGE });
    const ub = dev.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(ub, 0, new Uint32Array([nf, stride]));
    const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }, { binding: 1, resource: { buffer: ob } }, { binding: 2, resource: { buffer: ub } }] });
    const pass = async (iters) => {
      const s = performance.now(); const e = dev.createCommandEncoder(); const ps = e.beginComputePass();
      ps.setPipeline(pipe); ps.setBindGroup(0, bg); for (let i = 0; i < iters; i++) ps.dispatchWorkgroups(wgs); ps.end();
      dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); return (performance.now() - s) / iters;
    };
    await pass(1); // warm-up
    const iters = Math.max(4, Math.round(2048 / mib)), reps = [];
    for (let r = 0; r < 7; r++) reps.push(await pass(iters));
    reps.sort((x, y) => x - y);
    out.push({ mib, iters, msPerPass: +reps[3].toFixed(3), GBps: +(bytes / 1e9 / (reps[3] / 1000)).toFixed(1), minMs: +reps[0].toFixed(3), maxMs: +reps[6].toFixed(3) });
    buf.destroy(); ob.destroy(); ub.destroy();
  }
  window.__bw = out; dev.destroy();
})().catch((e) => { window.__bw = 'ERR ' + e; });

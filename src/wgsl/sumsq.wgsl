// sumsq.wgsl  --  partial sums of r[i]^2 (used for the MSE).  One workgroup per row chunk,
// tree reduction in workgroup memory, one partial per chunk written at slot_offset + chunk.

struct Params {
  n: u32, p: u32, col0: u32, ncols: u32,
  num_chunks: u32, chunk_rows: u32, first_block: u32, slot_offset: u32,
  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,
}

@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> r: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

const WG: u32 = 256u;
var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
  let c = wid.x;
  let start = c * prm.chunk_rows;
  let end = min(start + prm.chunk_rows, prm.n);
  var acc: f32 = 0.0;
  for (var i = start + li; i < end; i += WG) {
    let v = r[i];
    acc += v * v;
  }
  sh[li] = acc;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (li < s) { sh[li] += sh[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) { out[prm.slot_offset + c] = sh[0]; }
}

// gradient.wgsl  --  partial gradient  partial[(col0+jl)*num_chunks + c] = sum_{i in chunk c} Xt[jl*n+i] * r[i]
//
// Dispatch: (num_chunks, ncols) workgroups of 256 threads.
//   workgroup (c, jl) reduces the rows of chunk c for feature jl:
//     1) each thread accumulates a strided slice (coalesced reads of the column),
//     2) tree reduction in workgroup memory (log2(256) = 8 barrier steps),
//     3) thread 0 writes one partial sum.  A second kernel (update.wgsl) adds the chunk partials.

struct Params {
  n: u32, p: u32, col0: u32, ncols: u32,
  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,
  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,
}

@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> xt: array<f32>;
@group(0) @binding(2) var<storage, read> r: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial: array<f32>;

const WG: u32 = 256u;
var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
  let c = wid.x;
  let jl = wid.y;
  let start = c * prm.chunk_rows;
  let end = min(start + prm.chunk_rows, prm.n);
  let base = jl * prm.n;

  var acc: f32 = 0.0;
  for (var i = start + li; i < end; i += WG) {
    acc += xt[base + i] * r[i];
  }
  sh[li] = acc;
  workgroupBarrier();

  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (li < s) {
      sh[li] += sh[li + s];
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    partial[(prm.col0 + jl) * prm.num_chunks + c] = sh[0];
  }
}

// residual_naive.wgsl -- baseline GPU kernel for the ablation study.
// X is ROW-major (n x p): thread i reads X[i*p + j]; consecutive threads are p floats apart
// (uncoalesced) and theta is read from global memory (no workgroup memory).
struct Params {
  n: u32, p: u32, col0: u32, ncols: u32,
  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,
  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,
}
@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> y: array<f32>;
@group(0) @binding(3) var<storage, read> theta: array<f32>;
@group(0) @binding(4) var<storage, read_write> r: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < prm.n) {
    var acc: f32 = 0.0;
    for (var j = 0u; j < prm.p; j++) {
      acc += x[i * prm.p + j] * theta[j];
    }
    r[i] = acc - y[i];
  }
}

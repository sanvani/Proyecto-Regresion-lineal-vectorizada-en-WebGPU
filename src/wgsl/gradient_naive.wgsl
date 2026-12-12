// gradient_naive.wgsl -- baseline GPU kernel for the ablation study.
// One THREAD per feature loops over ALL rows (only p threads are active, no reduction tree),
// and also applies the update directly: theta[j] -= (alpha/m) * sum_i X[i*p+j] * r[i].
struct Params {
  n: u32, p: u32, col0: u32, ncols: u32,
  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,
  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,
}
@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> r: array<f32>;
@group(0) @binding(3) var<storage, read_write> theta: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j < prm.p) {
    var g: f32 = 0.0;
    for (var i = 0u; i < prm.n; i++) {
      g += x[i * prm.p + j] * r[i];
    }
    theta[j] = theta[j] - prm.alpha_over_m * g;
  }
}

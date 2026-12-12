// update.wgsl  --  theta[j] := theta[j] - (alpha/m) * sum_c partial[j*num_chunks + c]
// One thread per parameter (p is small, num_chunks <= 256).

struct Params {
  n: u32, p: u32, col0: u32, ncols: u32,
  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,
  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,
}

@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> partial: array<f32>;
@group(0) @binding(2) var<storage, read_write> theta: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j < prm.p) {
    var g: f32 = 0.0;
    for (var c = 0u; c < prm.num_chunks; c++) {
      g += partial[j * prm.num_chunks + c];
    }
    theta[j] = theta[j] - prm.alpha_over_m * g;
  }
}

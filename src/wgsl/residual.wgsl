// residual.wgsl  --  r[i] (+)= sum_{j in block} Xt[j*n + i] * theta[col0 + j]   (first block: r[i] = ... - y[i])
//
// Optimised variant. X is stored COLUMN-major (p x n, "Xt"), so for a fixed feature j the
// 256 threads of a workgroup read 256 consecutive floats (coalesced global loads).
// theta is staged once per workgroup in workgroup (shared) memory.

struct Params {
  n: u32,           // number of rows (instances)
  p: u32,           // total number of model parameters (features + intercept)
  col0: u32,        // first global column held by the bound X buffer
  ncols: u32,       // number of columns held by the bound X buffer
  num_chunks: u32,  // row-chunks used by the gradient reduction
  chunk_rows: u32,  // rows per chunk
  first_block: u32, // 1 -> initialise r with -y, 0 -> accumulate
  _pad: u32,
  alpha_over_m: f32,
  inv_m: f32,
  _pad2: f32,
  _pad3: f32,
}

@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> xt: array<f32>;
@group(0) @binding(2) var<storage, read> y: array<f32>;
@group(0) @binding(3) var<storage, read> theta: array<f32>;
@group(0) @binding(4) var<storage, read_write> r: array<f32>;

const WG: u32 = 256u;
const MAX_COLS: u32 = 512u;
var<workgroup> th: array<f32, MAX_COLS>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
  // cooperative load of the parameters of this block into shared memory
  for (var j = li; j < prm.ncols; j += WG) {
    th[j] = theta[prm.col0 + j];
  }
  workgroupBarrier();

  let i = gid.x;
  if (i < prm.n) {
    var acc: f32 = 0.0;
    if (prm.first_block == 0u) {
      acc = r[i];
    } else {
      acc = -y[i];
    }
    for (var j = 0u; j < prm.ncols; j++) {
      acc += xt[j * prm.n + i] * th[j];
    }
    r[i] = acc;
  }
}

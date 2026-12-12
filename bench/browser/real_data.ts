/**
 * Real data sets for the in-browser harness. The preprocessing mirrors bench/python/prepare_real.py
 * exactly (float64 z-scores, median imputation, trailing intercept column, float32 storage).
 */
import { registerDataset } from './bench';

function zscoreColumns(a: Float64Array, n: number, d: number): void {
  for (let j = 0; j < d; j++) {
    let mu = 0; for (let i = 0; i < n; i++) mu += a[i * d + j]; mu /= n;
    let v = 0; for (let i = 0; i < n; i++) { const t = a[i * d + j] - mu; v += t * t; }
    let sd = Math.sqrt(v / n); if (sd === 0) sd = 1;
    for (let i = 0; i < n; i++) a[i * d + j] = (a[i * d + j] - mu) / sd;
  }
}

function withIntercept(a: Float64Array, n: number, d: number): Float32Array {
  const p = d + 1, x = new Float32Array(n * p);
  for (let i = 0; i < n; i++) { for (let j = 0; j < d; j++) x[i * p + j] = a[i * d + j]; x[i * p + d] = 1; }
  return x;
}

export async function loadCalifornia(url: string) {
  const text = await (await fetch(url)).text();
  const lines = text.trim().split('\n');
  const header = lines[0].split(',');
  const cols = ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 'population', 'households', 'median_income'];
  const idx = cols.map((c) => header.indexOf(c));
  const iy = header.indexOf('median_house_value');
  const n = lines.length - 1, d = cols.length;
  const X = new Float64Array(n * d), y = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const f = lines[i + 1].split(',');
    for (let j = 0; j < d; j++) X[i * d + j] = f[idx[j]] === '' ? NaN : parseFloat(f[idx[j]]);
    y[i] = Math.fround(parseFloat(f[iy]) / 1e5);
  }
  const jb = cols.indexOf('total_bedrooms');
  const vals: number[] = []; for (let i = 0; i < n; i++) if (!Number.isNaN(X[i * d + jb])) vals.push(X[i * d + jb]);
  vals.sort((a, b) => a - b);
  const med = vals.length % 2 ? vals[vals.length >> 1] : (vals[vals.length / 2 - 1] + vals[vals.length / 2]) / 2;
  for (let i = 0; i < n; i++) if (Number.isNaN(X[i * d + jb])) X[i * d + jb] = med;
  zscoreColumns(X, n, d);
  return registerDataset('california', withIntercept(X, n, d), y, n, d + 1);
}

export async function loadCovertype(url: string) {
  const resp = await fetch(url);
  const stream = resp.body!.pipeThrough(new DecompressionStream('gzip')).pipeThrough(new TextDecoderStream());
  const reader = stream.getReader();
  let buf = '', rows = 0;
  const chunks: Float64Array[] = []; // 55 values / row
  let cur = new Float64Array(55 * 65536), curRows = 0;
  const flushRow = (line: string) => {
    if (!line) return;
    const f = line.split(',');
    for (let j = 0; j < 55; j++) cur[curRows * 55 + j] = +f[j];
    curRows++; rows++;
    if (curRows === 65536) { chunks.push(cur); cur = new Float64Array(55 * 65536); curRows = 0; }
  };
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let k: number;
    while ((k = buf.indexOf('\n')) >= 0) { flushRow(buf.slice(0, k)); buf = buf.slice(k + 1); }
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
      for (let j = 1; j < 55; j++) { if (j === 54) continue; X[r * d + o++] = c[i * 55 + j]; }
    }
  }
  let mu = 0; for (let i = 0; i < n; i++) mu += yv[i]; mu /= n;
  let v = 0; for (let i = 0; i < n; i++) v += (yv[i] - mu) ** 2;
  const sd = Math.sqrt(v / n);
  const y = new Float32Array(n); for (let i = 0; i < n; i++) y[i] = Math.fround((yv[i] - mu) / sd);
  zscoreColumns(X, n, d);
  return registerDataset('covertype', withIntercept(X, n, d), y, n, d + 1);
}

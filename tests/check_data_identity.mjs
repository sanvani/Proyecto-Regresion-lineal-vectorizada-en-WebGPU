// Verifies that the JavaScript and NumPy data generators produce bit-identical float32 data.
// Usage: node tests/check_data_identity.mjs   (needs python3 + numpy; reads dist/webgpu-linreg.mjs -> run `npm run build` first)
import { execFileSync } from 'node:child_process';
import { generateX, generateY, checksum } from '../dist/webgpu-linreg.mjs';
import crypto from 'node:crypto';

let bad = 0;
for (const [n, d] of [[1000, 2], [5000, 10], [20000, 100], [3000, 51]]) {
  const x = generateX(n, d, 'row'), y = generateY(n, d);
  const js = { x: crypto.createHash('sha256').update(Buffer.from(x.buffer)).digest('hex'), y: crypto.createHash('sha256').update(Buffer.from(y.buffer)).digest('hex') };
  const py = JSON.parse(execFileSync('python3', ['-c', `
import sys, json, hashlib
sys.path.insert(0, 'bench/python')
import datagen
X, y = datagen.generate(${n}, ${d}, chunk_rows=777)
print(json.dumps({'x': hashlib.sha256(X.tobytes()).hexdigest(), 'y': hashlib.sha256(y.tobytes()).hexdigest()}))
`]).toString());
  const ok = js.x === py.x && js.y === py.y;
  if (!ok) bad++;
  console.log(`${ok ? 'IDENTICAL' : 'DIFFERENT'} n=${n} d=${d} (sha256 of X and y float32 bytes)`);
}
process.exit(bad ? 1 : 0);

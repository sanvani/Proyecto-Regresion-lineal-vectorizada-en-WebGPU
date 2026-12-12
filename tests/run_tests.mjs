// Correctness tests: WebGPU kernels vs. a float64 CPU implementation of the same gradient descent.
// Usage: npm test   (needs Chrome/Chromium with WebGPU; set CHROME=/path/to/chrome and SOFTWARE_WEBGPU=1 to use SwiftShader)
import { chromium } from 'playwright';
import { serve } from '../scripts/serve.mjs';

const server = await serve(8099);
const args = ['--no-sandbox', '--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU'];
if (process.env.SOFTWARE_WEBGPU) args.push('--use-angle=swiftshader', '--use-webgpu-adapter=swiftshader', '--disable-vulkan-surface');
const browser = await chromium.launch({ executablePath: process.env.CHROME || undefined, channel: process.env.CHROME ? undefined : 'chrome', headless: true, args });
const page = await browser.newPage();
page.on('console', (m) => { if (m.type() === 'error') console.log('[browser]', m.text()); });
await page.goto('http://localhost:8099/bench/browser/index.html');

const cases = [];
for (const variant of ['optimized', 'naive']) {
  for (const [n, d, epochs] of [[1000, 2, 50], [1000, 10, 50], [5000, 50, 30], [20000, 100, 20], [4096 * 3 + 17, 7, 25]]) cases.push({ variant, n, d, epochs });
}
// multi-block path: X split over several storage buffers (binding limit forced to 3 columns per buffer)
cases.push({ variant: 'optimized', n: 6000, d: 10, epochs: 30, maxBindingBytes: 6000 * 4 * 3 });
cases.push({ variant: 'optimized', n: 20000, d: 100, epochs: 20, maxBindingBytes: 20000 * 4 * 17 });
let failed = 0;
for (const c of cases) {
  const r = await page.evaluate(({ n, d, epochs, variant, maxBindingBytes }) => LinRegBench.verify(n, d, epochs, 0.1, variant, maxBindingBytes), c);
  // float32 GPU vs float64 CPU: after a few dozen epochs the relative error should stay ~1e-5 or better
  const ok = r.mseRelErr < 1e-4 && r.maxAbsThetaErr < 1e-3 && r.maxLossHistRelErr < 1e-3;
  if (!ok) failed++;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${c.variant.padEnd(9)} n=${String(c.n).padStart(6)} d=${String(c.d).padStart(3)} E=${c.epochs} blocks=${r.blocks}  maxAbsThetaErr=${r.maxAbsThetaErr.toExponential(2)}  mseRelErr=${r.mseRelErr.toExponential(2)}  lossHistRelErr=${r.maxLossHistRelErr.toExponential(2)}  R2=${r.r2Gpu.toFixed(6)} (cpu ${r.r2Cpu.toFixed(6)})`);
}
await browser.close(); server.close();
console.log(failed ? `${failed} test(s) FAILED` : 'all tests passed');
process.exit(failed ? 1 : 0);

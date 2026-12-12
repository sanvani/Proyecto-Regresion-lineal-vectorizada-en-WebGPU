// Bundles the library and the in-browser benchmark harness with esbuild (WGSL files are inlined as text).
import { build } from 'esbuild';
const common = { bundle: true, loader: { '.wgsl': 'text' }, target: 'es2022', sourcemap: false, logLevel: 'info' };
await build({ ...common, entryPoints: ['src/ts/index.ts'], outfile: 'dist/webgpu-linreg.mjs', format: 'esm' });
await build({ ...common, entryPoints: ['bench/browser/bench.ts'], outfile: 'dist/bench.iife.js', format: 'iife', globalName: 'LinRegBench' });

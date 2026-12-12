// Builds a minified single-file bundle (dist/bench.inject.js, ~26 KB) that can be pasted/injected into any page
// (e.g. the console of a browser pane) to expose window.LinRegBench without a dev server. See bench/browser/export.md.
import { build } from 'esbuild';
import fs from 'node:fs';
const strip = { name: 'strip', setup(b) { b.onLoad({ filter: /\.wgsl$/ }, (a) => ({ contents: fs.readFileSync(a.path, 'utf8').split('\n').map(l => l.replace(/\/\/.*$/, '').trimEnd()).filter(l => l.trim()).join('\n'), loader: 'text' })); } };
await build({ entryPoints: ['bench/browser/bench.ts'], bundle: true, minify: true, format: 'iife', globalName: 'LinRegBench', target: 'es2022', outfile: 'dist/bench.inject.js', plugins: [strip], logLevel: 'error' });

# Cómo se obtuvieron y exportaron las mediciones del navegador

Las mediciones del navegador se hicieron **dentro de una página con WebGPU** (el panel de navegador de la aplicación de escritorio de Claude, Chromium 156, GPU integrada Qualcomm Adreno) llamando a `LinRegBench` desde JavaScript. Puedes repetirlas con cualquier Chrome/Edge reciente.

## 1. Preparar la página

Opción A (servidor local):

```bash
npm install && npm run build
npm run serve            # http://localhost:8080/bench/browser/index.html  (expone window.LinRegBench)
```

Opción B (inyectar en una página existente, p. ej. la consola de un panel de navegador):

```bash
node scripts/build_inject.mjs      # genera dist/bench.inject.js (~26 KB, IIFE, global LinRegBench)
```

Pega o inyecta el contenido de `dist/bench.inject.js` en la consola. Para las plataformas de TensorFlow.js carga antes (versión usada: 4.22.0):

```
https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js
https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-webgpu@4.22.0/dist/tf-backend-webgpu.min.js
```

## 2. Ejecutar casos

```js
const r = await LinRegBench.runCase({ platform: 'webgpu-optimized', n: 1e6, d: 100, epochs: 100, alpha: 0.1, reps: 5 });
// plataformas: webgpu-optimized | webgpu-naive | tfjs-webgpu | tfjs-webgl | cpu-js
// datos reales:  await LinRegBench.loadCalifornia();  await LinRegBench.runCase({ platform: ..., dataset: 'california', epochs: 100, reps: 10 })
console.log(await LinRegBench.environmentInfo());
```

La rejilla completa del artículo es `n ∈ {1e3,1e4,1e5,1e6}` × `d ∈ {2,5,10,20,50,100}`, `reps = 10` (n ≤ 1e5) o 3–5 (n = 1e6). Cada resultado es un objeto con las columnas del CSV (`platform,dataset,n,d,epochs,alpha,status,transferInMs,trainMs,msPerEpoch,gpuMs,transferOutMs,totalMs,msMin,msMax,nReps,deviceInitMs,compileMs,warmupMs,backendInitMs,mse,r2,thetaNorm,error`); guárdalos en `results/browser/<plataforma>_synthetic.csv`. `analysis/analyze.py` los lee de ahí.

## 3. Advertencias prácticas (aprendidas durante las corridas)

* **Pérdida de dispositivo.** La variante `webgpu-naive` con N = 1e6 puede disparar el *watchdog* del controlador (`mapAsync` falla y el dispositivo queda inutilizable). Recarga la página y vuelve a inyectar el bundle y TF.js; no ejecutes el resto de la rejilla ingenua con N = 1e6 en la misma sesión.
* **Hilo principal bloqueado.** `cpu-js` ocupa el hilo principal; en un panel oculto las llamadas desde la herramienta pueden expirar. Lanza el caso, y consulta el resultado con llamadas cortas.
* **Resultados grandes.** No devuelvas las matrices registradas al exterior de la página; devuelve solo escalares o el CSV.
* **Covertype sin acceso directo.** `archive.ics.uci.edu` no permite CORS. Se descargó la copia en Hugging Face desde la propia página, se descartó la primera línea (encabezado) y se pasó a `LinRegBench.registerDataset(...)`. Si descargas `covtype.data.gz` por tu cuenta, `bench/python/prepare_real.py` y `bench/browser/real_data.ts` aplican el mismo preprocesamiento.
* **Ventana oculta.** Los temporizadores de JavaScript se limitan en pestañas ocultas; las mediciones sincronizan con `onSubmittedWorkDone`, pero conviene mantener la ventana visible.

## 4. Techo de ancho de banda

`bench/browser/stream_bandwidth.js` mide un kernel de lectura continua con reducción (16–256 MiB) y deja el resultado en `window.__bw`; el de la corrida del artículo está en `results/browser/stream_bandwidth.json`.

## 5. Línea base de Python para Covertype (pendiente en el artículo)

```bash
python bench/python/prepare_real.py --out data/real --datasets covertype   # requiere acceso a archive.ics.uci.edu
python bench/python/run_baselines.py --frameworks tensorflow torch numpy --ns --ds --real data/real/covertype.npz --out results/python_covertype.json
```

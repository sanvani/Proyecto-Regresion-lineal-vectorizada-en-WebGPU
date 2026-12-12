= Montaje experimental y evaluación

== Plataformas comparadas

Todas las plataformas ejecutan el mismo algoritmo (descenso de gradiente por lotes de la @eq:gd, $theta_0 = 0$, aritmética `f32`, 100 épocas) sobre los mismos datos. La @tab:platforms resume las ocho plataformas. La referencia de exactitud es NumPy @numpy.

#figure(
  table(columns: 4, align: (left, left, left, left), stroke: none, inset: (x: 3pt, y: 2.2pt),
    table.hline(stroke: 0.7pt),
    [*Plataforma*], [*Entorno*], [*Dispositivo*], [*Descripción*],
    table.hline(stroke: 0.4pt),
    [WebGPU], [navegador], [GPU], [biblioteca propia, kernels de la sección 3],
    [ingenuo], [navegador], [GPU], [variante de ablación (fila-mayor, un hilo por parámetro)],
    [TF.js-WG], [navegador], [GPU], [TensorFlow.js 4.22.0, backend WebGPU @tfjs],
    [TF.js-GL], [navegador], [GPU], [TensorFlow.js 4.22.0, backend WebGL],
    [CPU-JS], [navegador], [CPU], [bucles sobre `Float32Array` en el hilo principal],
    [NumPy], [Python 3.13], [CPU], [NumPy 2.5.3 @numpy, `f32`],
    [PyTorch], [Python 3.13], [CPU], [PyTorch 2.15.0 @pytorch, sin CUDA],
    [TF-Py], [Python 3.13], [CPU], [TensorFlow 2.22.0 @tensorflow, sin GPU],
    table.hline(stroke: 0.7pt),
  ),
  caption: [Plataformas evaluadas.],
) <tab:platforms>

== Hardware y software

*Navegador.* Un equipo Windows con GPU integrada Qualcomm (el navegador la reporta con arquitectura `adreno-7xx`), 10 núcleos lógicos y 16 GB de memoria. El navegador es Chromium 156 incrustado en una aplicación de escritorio. El adaptador anuncia `timestamp-query`, `shader-f16` y subgrupos de 64 a 128 hilos (no usamos `f16` ni subgrupos, por portabilidad); `maxStorageBufferBindingSize` es de 256 MiB. No hay GPU discreta ni CUDA.

*Python.* El equipo anterior no cuenta con un entorno utilizable de TensorFlow para Python. Por ello las plataformas de Python (NumPy, PyTorch y TF-Py) se ejecutaron en una máquina distinta: una CPU x86-64 de nube con 2 vCPU. *Las razones de tiempo entre las plataformas del navegador y las de Python son, por tanto, comparaciones entre máquinas distintas*, no entre dispositivos controlados; no aíslan el efecto de la GPU. Las comparaciones dentro del navegador (WebGPU, TF.js y CPU-JS) sí comparten hardware.

== Datos

*Sintéticos.* Para $N in {10^3, 10^4, 10^5, 10^6}$ y $D in {2, 5, 10, 20, 50, 100}$, las características son aproximadamente normales (suma de cuatro uniformes, centrada y escalada), $theta^*_j tilde U(-1, 1)$, el término independiente es 1 y el ruido es aditivo de desviación 0.5. Cada número se construye a partir de (semilla, índice) con una función de dispersión de 32 bits @hashprospector y operaciones exactas en doble precisión, de modo que las matrices `f32` de JavaScript y de NumPy son idénticas bit a bit (se verifica con sumas de comprobación en `tests/check_data_identity.mjs`). El paso es $alpha = 0.1$.

*Reales.* California Housing @pace ($N = 20640$, $D = 8$; se imputa la mediana de `total_bedrooms`, se estandarizan las características y el objetivo es el valor medio de la vivienda en unidades de 100 000) y Covertype @blackard ($N = 581012$, $D = 53$; el objetivo es la elevación estandarizada y las demás columnas numéricas, estandarizadas, son las características). Con datos reales el paso es $alpha = 1 / L$, donde $L$ es el mayor valor propio de $X^top X / m$, estimado por iteración de potencias con la misma receta en JavaScript y Python.

== Protocolo de medición

Cada caso se ejecuta una vez como calentamiento (primera llamada: compilación y arranque) y después $R$ repeticiones cronometradas, con $R = 10$ para $N lt.eq 10^5$ y $R = 3$ a 5 para $N = 10^6$. Se informa la mediana del tiempo por época, con mínimo y máximo. En el navegador se mide con `performance.now()` y se espera la finalización real de la GPU (`onSubmittedWorkDone`) o del backend de TF.js (lectura de un escalar). Las métricas son:

- *Tiempo por época* (ms/época) y su cociente respecto de la biblioteca, la *aceleración* $S = T_"ref" / T_"WebGPU"$ (por época, y sobre 100 épocas incluyendo la transferencia).
- *Costo de arranque*: inicialización del dispositivo, compilación de las tuberías y tiempo de la primera ejecución (calentamiento).
- *Transferencia* CPU→GPU de $X$ y $y$, y GPU→CPU de $theta$.
- *Exactitud*: MSE y $R^2$ al final, comparados con NumPy.
- *Punto de equilibrio extremo a extremo* $E^*$: número de épocas a partir del cual la ruta WebGPU, con sus costos fijos, supera a la referencia (modelo en la sección 5.3).
- *Ancho de banda efectivo*, $B = 8 m p / t_"época"$, comparado con un kernel de lectura continua de referencia medido en el mismo dispositivo.

*Compuerta de validez.* Una ejecución se marca _inválida_, y se excluye de las razones de tiempo, si su MSE final difiere en más de $10^(-3)$ (relativo) de la referencia de NumPy; así un resultado rápido pero incorrecto no puede inflar una aceleración.

== Amenazas a la validez

Además de la diferencia de máquinas: (i) se evaluó un solo navegador y una sola GPU integrada, sin extrapolar a GPU discretas; (ii) el navegador estaba incrustado en una aplicación de escritorio y su ventana podía quedar oculta, lo que limita los temporizadores de JavaScript (las mediciones sincronizan explícitamente con la GPU, pero no aislamos el efecto residual); (iii) con $N lt.eq 10^4$ cada época dura decenas de microsegundos, comparable con la latencia de envío, y la variación entre sesiones es mayor (sección 5.7); (iv) con $N = 10^6$ se usaron 3 a 5 repeticiones; (v) Covertype carece de línea base de Python y la rejilla ingenua con $N = 10^6$ quedó incompleta (sección 5.5); (vi) no se midió el consumo de energía.

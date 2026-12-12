= Resultados

Todas las cifras de esta sección provienen de los archivos `results/*.csv` del repositorio y las tablas se generan con `analysis/make_tables.py`.

== Tiempo por época y escalamiento

La @tab:ms muestra la mediana del tiempo por época para tres valores de $D$ y las ocho plataformas; la @fig:scaling traza la rejilla completa con barras de mínimo y máximo. Con $N = 10^6$ la biblioteca tarda 0.69 ms por época con $D = 2$ y 17.1 ms con $D = 100$: el costo crece 25 veces cuando el número de parámetros $p$ crece 34 veces, es decir, casi linealmente en $N p$, como corresponde a un kernel limitado por memoria. Con $N = 10^3$ el tiempo por época se mantiene entre 0.058 y 0.13 ms sin importar $D$; en ese régimen la GPU ejecuta únicamente entre el 34 y el 83 % de ese tiempo (según las consultas de marca de tiempo) y el resto es latencia de envío y sincronización. La fracción sube a 74–97 % con $N = 10^5$ y a al menos 96 % con $N = 10^6$.

#figure(include "../gen/t_ms.typ", caption: [Mediana del tiempo por época (ms) para $D in {2, 10, 100}$. «inv.»: resultado numéricamente inválido; «err.»: pérdida de dispositivo (sección 5.5). En negritas, la biblioteca propia.]) <tab:ms>

#figure(image("../fig/scaling.pdf", width: 100%), caption: [Tiempo por época frente a $N$ para $D in {2, 10, 100}$ (escala log-log). Las barras indican mínimo y máximo de las repeticiones; las líneas discontinuas son las plataformas de Python, ejecutadas en otra máquina.]) <fig:scaling>

== Aceleración

La @fig:heat muestra la aceleración por época $S = T_"ref" / T_"WebGPU"$ para la rejilla completa; un valor mayor que 1 indica que la biblioteca es más rápida. Con $N = 10^6$, la biblioteca es 43 a 49 veces más rápida que CPU-JS, 10 a 44 veces que TF.js-WebGL, 2.6 a 7.4 veces que TF.js-WebGPU (con $D lt.eq 50$), 2.5 a 5.0 veces que TensorFlow en CPU, 2.5 a 14.2 veces que PyTorch y 3.5 a 6.1 veces que NumPy. La ventaja decrece al disminuir $N$. Con $N = 10^3$, NumPy ($S$ de 0.05 a 0.15) y PyTorch (0.23 a 0.41) son entre 2 y 20 veces más rápidos por época que la biblioteca, y CPU-JS la supera en 3 de las 6 configuraciones. Con $N = 10^4$, NumPy sigue siendo más rápido en 5 de 6 configuraciones y PyTorch en 2 de 6. La biblioteca supera siempre a TensorFlow en CPU (1.95 a 10.1 veces), a TF.js-WebGPU (al menos 2.2) y a TF.js-WebGL (al menos 4.1). Los cocientes con Python mezclan GPU y máquinas distintas (sección 4.2).

#figure(image("../fig/speedup_heatmap.pdf", width: 82%), caption: [Aceleración $S$ por época para la rejilla completa $N times D$, frente a cada plataforma. En rojo, la biblioteca es más rápida ($S > 1$); en azul, más lenta; «inv.» marca un resultado inválido.]) <fig:heat>

== Costo de arranque y punto de equilibrio

La biblioteca paga costos fijos que una plataforma de CPU no tiene: la solicitud del dispositivo y la compilación de las tuberías (mediana de 9.6 ms; en la primera ejecución de la sesión, 435 ms de dispositivo y 48 ms de compilación), la subida de $X$ y $y$ y la lectura final de $theta$. La subida es el costo dominante con $N$ grande: 192 ms con $N = 10^6$ y $D = 100$, y entre el 7 y el 34 % del tiempo total de una corrida de 100 épocas (@fig:breakdown). La @tab:cold añade el calentamiento de la primera llamada (subida más una corrida corta), que con $N = 10^6$ va de decenas a cientos de milisegundos y es notoriamente peor en TF.js-WebGL (4.3 s con $D = 50$).

#figure(include "../gen/t_cold.typ", caption: [Costos de arranque (ms). «Arranque único» es dispositivo más compilación. El calentamiento (columnas $N times D$) es la primera subida más una corrida corta, con compilación diferida del controlador. El backend de TF.js se inicializó una sola vez, fuera de la medición por caso.]) <tab:cold>

#figure(image("../fig/breakdown.pdf", width: 92%), caption: [Desglose del tiempo total de la ruta WebGPU: transferencia de entrada, entrenamiento (100 épocas) y transferencia de salida.]) <fig:breakdown>

Para decidir cuándo conviene la GPU modelamos el tiempo de una corrida de $E$ épocas como $T(E) = t_"fijo" + E tau$, donde $tau$ es el tiempo por época y $t_"fijo"$ agrupa los costos únicos. Para la biblioteca, $t_"fijo"$ es la suma de la inicialización del dispositivo, la compilación y las transferencias de entrada y salida; para TF.js, la inicialización de su backend y la subida de datos; para las plataformas de CPU, solo la conversión de datos a su formato. El punto de equilibrio es

$ E^* = max(0, (t_"fijo"^"WebGPU" - t_"fijo"^"ref") / (tau_"ref" - tau_"WebGPU")), $ <eq:be>

y vale $infinity$ si $tau_"ref" lt.eq tau_"WebGPU"$. El modelo no incluye el calentamiento de la primera llamada (la @tab:cold), de modo que $E^*$ es una cota inferior para una página recién cargada.

La @tab:be resume el resultado. Frente a TensorFlow en CPU, la biblioteca compensa sus costos fijos tras 49 a 93 épocas con $N = 10^3$ y $D gt.eq 5$, 32 a 100 con $N = 10^4$, 10 a 21 con $N = 10^5$ y a lo sumo unas 10 con $N = 10^6$. Frente a NumPy el equilibrio no existe con $N lt.eq 10^4$ (salvo $D = 100$, 140 épocas) y se alcanza a las 14 a 233 épocas con $N = 10^5$ y las 1.8 a 19.5 con $N = 10^6$. Con pocas muestras, un entrenamiento corto gana en la CPU.

#figure(include "../gen/t_breakeven.typ", caption: [Punto de equilibrio $E^*$ (épocas) de la @eq:be frente a TF.js-WebGPU, TensorFlow en CPU y NumPy. «—» indica que no hay referencia válida.]) <tab:be>

== Exactitud y convergencia

Todas las plataformas válidas coinciden con NumPy en el MSE final con una diferencia relativa máxima de $1.9 times 10^(-6)$ (WebGPU, TF.js y CPU-JS) y de $5.5 times 10^(-8)$ (TensorFlow y PyTorch), y en $R^2$ con una diferencia absoluta máxima de $4.8 times 10^(-7)$ (@tab:prec). La diferencia de la biblioteca respecto de las plataformas de CPU proviene del orden de las sumas en `f32` (reducción en árbol y en bloques frente a BLAS) y es varios órdenes de magnitud inferior a la compuerta de validez ($10^(-3)$). La @fig:conv muestra la curva de convergencia del MSE de entrenamiento en California Housing con $alpha = 1 / L$.

#figure(include "../gen/t_precision.typ", caption: [Acuerdo con NumPy. «Casos válidos» son los casos (sintéticos y California) con referencia; «Inválidos» cuenta los resultados descartados por la compuerta.]) <tab:prec>

#figure(image("../fig/convergence.pdf", width: 48%), caption: [Convergencia del MSE de entrenamiento en California Housing (biblioteca WebGPU, $alpha = 1 / L$).]) <fig:conv>

== Ablación y modos de fallo

*Efecto del diseño.* Frente a la variante ingenua, la biblioteca optimizada es entre 1.6 y 259 veces más rápida por época (mediana de 19.3). La ventaja crece con $N$ porque el gradiente ingenuo recorre las $m$ muestras en serie dentro de un solo hilo por parámetro: va de 1.6 a 4.6 veces con $N = 10^3$, de 17 a 24 con $N = 10^4$, de 35 a 171 con $N = 10^5$ y es de 259 con $N = 10^6$ y $D = 2$. Con $D = 100$ la ventaja se reduce (34.5 veces con $N = 10^5$), pues con muchos parámetros la variante ingenua tiene más hilos independientes; no aislamos esta explicación con un experimento adicional.

*Resultado inválido de TF.js-WebGPU.* Con $N = 10^6$ y $D = 100$, TF.js-WebGPU terminó sin errores en 0.74 ms por época, con un MSE de 3.51 (la solución correcta ronda 0.25), es decir, un resultado rápido y erróneo. La compuerta de validez lo descartó; sin ella, TF.js-WebGPU habría figurado en ese punto como 23 veces más rápido que la biblioteca (0.74 frente a 17.1 ms), una conclusión silenciosamente falsa. No investigamos la causa; es plausible que tenga relación con límites de tamaño de buffer o de rejilla de despacho, pero no lo verificamos.

*Pérdida de dispositivo.* La variante ingenua con $N = 10^6$ y $D = 10$ provocó la pérdida del dispositivo WebGPU (`mapAsync` fallido), probablemente por el _watchdog_ del controlador, ya que cada época ocupa a la GPU durante cientos de milisegundos en un solo hilo por parámetro. El dispositivo quedó inutilizable hasta recargar la página, por lo que las demás configuraciones ingenuas con $N = 10^6$ no se ejecutaron.

*TF.js-WebGL.* Con $N = 10^6$ salta de 67 ms ($D = 20$) a 387 ms ($D = 50$), un crecimiento mucho mayor que el de $D$ que no analizamos.

== Conjuntos de datos reales

La @tab:real reúne los resultados con datos reales. En California Housing ($N = 20640$, $D = 8$) la biblioteca emplea 0.085 ms por época, 4.5 veces menos que TensorFlow en CPU, 1.6 veces menos que PyTorch, y 3.2, 8.9 y 12.5 veces menos que TF.js-WebGPU, TF.js-WebGL y CPU-JS; NumPy, con 0.067 ms, es 1.26 veces más rápido. En Covertype ($N = 581012$, $D = 53$) la biblioteca emplea 4.77 ms por época frente a 31.6 (TF.js-WebGPU, 6.6 veces), 118 (CPU-JS, 24.8 veces) y 135 ms (TF.js-WebGL, 28.4 veces). Todas las plataformas reproducen el MSE (0.48820 y 0.21758) y, en California, el $R^2$ (0.63336). Para Covertype no hay línea base de Python; el repositorio incluye el procedimiento para obtenerla en la máquina del lector.

#figure(include "../gen/t_real.typ", caption: [Resultados con datos reales: tiempo por época, tiempo de la primera corrida, MSE y $R^2$. Las plataformas de Python no registran el calentamiento.]) <tab:real>

== Ancho de banda y estabilidad

El ancho de banda efectivo de la biblioteca crece con $N$ y $D$ desde 0.41 GB/s ($N = 10^3$, $D = 2$) hasta 65.7 GB/s ($N = 10^5$, $D = 100$) y 47.3 GB/s ($N = 10^6$, $D = 100$) (@fig:bw). Para ubicarlo medimos un kernel de referencia de lectura continua con reducción, en el mismo dispositivo y navegador, sobre buffers de 16 a 256 MiB: obtiene 46 GB/s con 16 MiB y entre 65 y 70 GB/s con 64 a 256 MiB (mediana de 7 repeticiones, 69.7 GB/s con 128 MiB). La biblioteca alcanza por tanto el 68 % de este techo con $N = 10^6$ y $D = 100$ y el 94 % con $N = 10^5$; el valor más alto con $N = 10^5$ puede incluir efectos de caché del dispositivo, pues la matriz ocupa 40 MB. Este techo es una medición propia, no la capacidad nominal de la memoria, de la cual no disponemos.

#figure(image("../fig/bandwidth.pdf", width: 52%), caption: [Ancho de banda efectivo $B = 8 m p / t_"época"$ de la biblioteca frente a $N$ para distintos $D$.]) <fig:bw>

Para estimar la reproducibilidad, repetimos la rejilla de la biblioteca en una segunda sesión de GPU independiente. Sobre las 24 celdas, la razón de tiempos por época entre la segunda y la primera sesión es: con $N lt.eq 10^4$ la mediana va de 1.15 a 1.24 y el máximo es 1.41 (es decir, hasta 41 % de variación entre sesiones), mientras que con $N gt.eq 10^5$ las razones están entre 0.83 y 1.05. Concluimos que las cifras con $N gt.eq 10^5$ son reproducibles dentro de unos pocos por ciento y que las de $N lt.eq 10^4$ deben leerse con una incertidumbre de decenas de por ciento.

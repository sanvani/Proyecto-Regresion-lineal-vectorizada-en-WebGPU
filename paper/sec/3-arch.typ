= Arquitectura de regresión lineal vectorizada en WebGPU

== Formulación

Sea $X in RR^(m times p)$ la matriz de diseño con $p = D + 1$ columnas (la última es el término independiente, fijo en 1), $y in RR^m$ el vector objetivo y $theta in RR^p$ los parámetros. Usamos $m$ para el número de muestras ($N$ en las tablas). Cada época del descenso de gradiente por lotes calcula

$ r = X theta - y, quad nabla J(theta) = 1/m X^top r, quad theta arrow.l theta - alpha nabla J(theta), $ <eq:gd>

donde $J(theta) = 1/(2m) norm(r)_2^2$. El error cuadrático medio que reportamos es $"MSE" = 1/m norm(r)_2^2$ y el coeficiente de determinación es $R^2 = 1 - norm(r)_2^2 / "SST"$. Cada época lee $X$ dos veces (una para $r$, otra para $nabla J$) y realiza $4 m p$ operaciones de punto flotante, por lo que su intensidad aritmética es de 0.5 FLOP por byte en `f32`: el cálculo está limitado por el ancho de banda de memoria, no por el cómputo @roofline. La métrica relevante para juzgar la implementación es, por tanto, el ancho de banda efectivo $B = 8 m p / t_"época"$.

== Disposición de los datos y bloques

La matriz se almacena por columnas ($X^top$, de $p times m$): para una característica $j$ fija, los 256 hilos de un grupo de trabajo leen 256 elementos consecutivos, de modo que las lecturas globales son coalescidas. WebGPU limita el tamaño de un enlace de buffer de almacenamiento (`maxStorageBufferBindingSize`, 256 MiB en nuestro dispositivo), y $X$ con $m = 10^6$ y $p = 101$ ocupa 404 MB. La biblioteca parte entonces $X^top$ en bloques de columnas contiguas, cada uno en su propio buffer y con su propio grupo de enlaces; el kernel de residuo se despacha una vez por bloque y acumula sobre $r$. Esta partición es transparente para el usuario y no cambia el resultado numérico, salvo por el orden de las sumas.

#figure(
  kind: image,
  {
    let box(t, w: auto, fill: luma(245)) = rect(width: w, inset: 5pt, radius: 2pt, stroke: 0.5pt + luma(90), fill: fill)[#set par(first-line-indent: 0pt, justify: false); #align(center, text(size: 7.5pt, t))]
    let arr = align(horizon + center, text(size: 10pt)[$arrow.r$])
    grid(columns: (1fr, auto, 1.15fr, auto, 1.25fr, auto, 1.25fr, auto, 1fr), column-gutter: 2pt, row-gutter: 7pt, align: horizon,
      box[*Anfitrión (JS)* \ `setData`: sube $X^top$ por bloques, $y$; $theta_0 = 0$],
      arr,
      box[*K1 residuo* \ $r_i = sum_j X^top_(j i) theta_j - y_i$ \ $theta$ en memoria compartida \ un hilo por muestra],
      arr,
      box[*K2 gradiente* \ grupo $(c, j)$: suma de $X^top_(j,dot) r$ en el fragmento $c$ \ reducción en árbol (8 pasos)],
      arr,
      box[*K3 actualización* \ $theta_j arrow.l theta_j - alpha/m sum_c g_(j c)$ \ un hilo por parámetro],
      arr,
      box[*Lectura* \ $theta$, MSE, $R^2$ al final de la corrida],
    )
    v(4pt)
    align(center, text(size: 8pt)[Un buffer de comandos agrupa 10 épocas (K1 → K2 → K3); se repite hasta completar las épocas solicitadas y se espera con `onSubmittedWorkDone`.])
  },
  caption: [Arquitectura de ejecución. Los tres kernels de una época se encadenan dentro de un mismo _compute pass_ sin regresar al anfitrión.],
) <fig:arch>

== Kernels

*Residuo (K1).* Cada hilo calcula un elemento de $r$. El vector $theta$ del bloque se copia una vez por grupo a memoria compartida, con lo que el bucle interno solo lee $X^top$ de memoria global. En el primer bloque $r$ se inicializa con $-y_i$; en los siguientes se acumula.

*Gradiente (K2).* El conjunto de muestras se divide en $C = min(256, ceil(m / 4096))$ fragmentos. Se despacha una rejilla de $C times p$ grupos de 256 hilos; el grupo $(c, j)$ suma $X^top_(j i) r_i$ sobre el fragmento $c$ con un recorrido de paso 256 (lecturas coalescidas), y luego reduce los 256 acumuladores con un árbol en memoria compartida de $log_2 256 = 8$ pasos con barreras, la técnica canónica @harrisred. El resultado es una suma parcial por par $(c, j)$.

#figure(
  ```wgsl
  var<workgroup> sh: array<f32, 256>;
  @compute @workgroup_size(256)
  fn main(@builtin(workgroup_id) wid: vec3<u32>,
          @builtin(local_invocation_index) li: u32) {
    let c = wid.x;  let jl = wid.y;
    let start = c * prm.chunk_rows;
    let end = min(start + prm.chunk_rows, prm.n);
    var acc: f32 = 0.0;
    for (var i = start + li; i < end; i += 256u) {
      acc += xt[jl * prm.n + i] * r[i];
    }
    sh[li] = acc;  workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
      if (li < s) { sh[li] += sh[li + s]; }
      workgroupBarrier();
    }
    if (li == 0u) { partial[(prm.col0 + jl) * prm.num_chunks + c] = sh[0]; }
  }
  ```,
  kind: raw,
  caption: [Núcleo del kernel de gradiente (K2), simplificado.],
) <lst:grad>

*Actualización (K3).* Un hilo por parámetro suma sus $C$ parciales (como máximo 256) y aplica el paso. La suma en dos etapas (parciales por fragmento y luego una suma corta) evita átomos de punto flotante, que WGSL no ofrece para `f32`, y hace el resultado determinista en una misma configuración.

== Orquestación, compilación y medición

Las tuberías se crean con `createComputePipelineAsync` para no bloquear el hilo principal; ese tiempo, junto con la solicitud del dispositivo, se informa como costo de arranque. Para amortizar la latencia de envío, cada _command buffer_ agrupa 10 épocas y todas se encadenan en un solo _compute pass_. La corrida termina con `onSubmittedWorkDone`, y no con `requestAnimationFrame`, para que la medición no dependa de si la ventana está visible. El tiempo de GPU se obtiene con consultas de marca de tiempo cuando el adaptador las ofrece. La pérdida (MSE) se registra opcionalmente con un cuarto kernel de suma de cuadrados cada cierto número de épocas, fuera de las mediciones de tiempo.

== Variante ingenua para la ablación

Para cuantificar el efecto del diseño se implementó una variante _ingenua_ que usa $X$ por filas (una sola matriz, un solo enlace) y un hilo por parámetro para el gradiente, que recorre las $m$ muestras en serie. Es la traducción directa de la fórmula @eq:gd; carece de coalescencia en el gradiente y de paralelismo sobre las muestras. Su uso es solo comparativo.

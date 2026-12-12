#import "lncs.typ": lncs

#show: lncs.with(
  title: "Regresión lineal vectorizada en WebGPU: arquitectura, implementación y evaluación comparativa frente a TensorFlow.js y TensorFlow",
  authors: ((name: "Vanessa Valeria Bocanegra Sánchez", short: "V. V. Bocanegra Sánchez"),),
  institute: [ITGAM, Maestría en Inteligencia Artificial],
  abstract: [
    La regresión lineal entrenada con descenso de gradiente por lotes es un problema idóneo para estudiar cuándo conviene el cómputo en GPU dentro del navegador. Presentamos una biblioteca de regresión lineal vectorizada escrita en TypeScript y WGSL, sin dependencias de aprendizaje automático, que ejecuta sobre WebGPU los tres pasos de cada época (residuo, gradiente por reducción en árbol y actualización). Almacena la matriz de diseño por columnas para obtener lecturas coalescidas y la divide en bloques para respetar el límite de enlace de buffers de almacenamiento. La comparamos con TensorFlow.js (WebGPU y WebGL), una implementación en JavaScript sobre CPU, NumPy, TensorFlow y PyTorch, con datos sintéticos ($N$ de $10^3$ a $10^6$, $D$ de 2 a 100) y dos conjuntos reales (California Housing y Covertype), bajo un protocolo común con una compuerta de validez numérica. En una GPU integrada Qualcomm Adreno y con $N = 10^6$, la biblioteca es entre 2.5 y 14.2 veces más rápida por época que TensorFlow y PyTorch en una CPU de nube, y entre 2.6 y 7.4 veces más rápida que TensorFlow.js-WebGPU; alcanza 47 GB/s, el 68 % del ancho de banda de lectura medido con un kernel de referencia. Con $N lt.eq 10^4$, NumPy y PyTorch son más rápidos y el punto de equilibrio extremo a extremo, cuando existe, exige decenas de épocas o más. Documentamos además un resultado silenciosamente incorrecto de TensorFlow.js-WebGPU con $N = 10^6$ y $D = 100$.
  ],
  keywords: ("WebGPU", "WGSL", "regresión lineal", "descenso de gradiente", "evaluación comparativa"),
)

#include "sec/1-intro.typ"
#include "sec/2-related.typ"
#include "sec/3-arch.typ"
#include "sec/4-setup.typ"
#include "sec/5-results.typ"
#include "sec/6-discussion.typ"
#include "sec/7-conclusions.typ"

#{
  show bibliography: set heading(numbering: none)
  set text(size: 8pt)
  set par(spacing: 0.45em, leading: 0.5em)
  heading(numbering: none)[Referencias]
  bibliography("refs.yml", style: "springer-lecture-notes-in-computer-science", title: none)
}

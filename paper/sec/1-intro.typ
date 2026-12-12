= Introducción

El navegador se ha convertido en una plataforma de despliegue para el aprendizaje automático: bibliotecas como TensorFlow.js permiten entrenar e inferir sin instalar nada @tfjs, y motores como WebLLM ejecutan modelos de lenguaje completos del lado del cliente @webllm. Hasta hace poco, la aceleración por GPU en la web dependía de WebGL, una API de gráficos que obliga a disfrazar el cómputo como renderizado. WebGPU, ahora en fase de Candidate Recommendation del W3C @webgpu, expone _compute shaders_ de primera clase, memoria compartida de grupo de trabajo y barreras, escritos en el lenguaje WGSL @wgsl. Con ello es posible programar en el navegador los mismos patrones de reducción y de acceso coalescido que se usan en CUDA @nickolls.

Este trabajo estudia la pregunta práctica de _cuándo vale la pena_ ese cómputo. Elegimos la regresión lineal con descenso de gradiente por lotes porque es el caso más simple que aún contiene los ingredientes de cualquier entrenamiento por gradiente: un producto matriz-vector para la predicción, un producto matriz transpuesta-vector para el gradiente, una reducción sobre las muestras y una actualización de parámetros. Su costo por época es lineal en $N D$ y está dominado por el tráfico de memoria, de modo que los resultados dependen de la calidad de la implementación y no de la complejidad del modelo.

Las contribuciones son las siguientes.

- Una biblioteca de regresión lineal vectorizada sobre WebGPU (TypeScript y WGSL, sin bibliotecas de aprendizaje automático para el cómputo en GPU), con un diseño de datos por columnas, reducción en árbol en dos etapas y particionado de $X$ en bloques que respeta `maxStorageBufferBindingSize`.
- Un protocolo de evaluación en el que todas las plataformas ejecutan el mismo algoritmo sobre los mismos datos, generados de forma determinista y con identidad bit a bit entre JavaScript y NumPy, con una compuerta de validez que descarta tiempos de ejecuciones numéricamente incorrectas.
- Una evaluación con $N in {10^3, 10^4, 10^5, 10^6}$ y $D in {2, 5, 10, 20, 50, 100}$, dos conjuntos reales, ocho plataformas, un análisis de punto de equilibrio extremo a extremo, un estudio de ablación (variante ingenua frente a optimizada) y una medición del ancho de banda efectivo frente a un kernel de lectura de referencia.
- Dos hallazgos negativos que suelen omitirse: el resultado silenciosamente incorrecto de TensorFlow.js-WebGPU con $N = 10^6$ y $D = 100$, y la pérdida de dispositivo que provoca la variante ingenua con $N = 10^6$.

La sección 2 revisa el trabajo relacionado; la 3 describe la arquitectura; la 4, el montaje experimental; la 5, los resultados; la 6 los discute y la 7 concluye.

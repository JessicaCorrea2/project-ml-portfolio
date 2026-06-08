# Proyecto Final - Portafolio de Deep Learning

**Autora:** Jessica Correa
**Curso:** Deep Learning 

## Descripción general

Este repositorio contiene un portafolio práctico de modelos de Deep Learning aplicados a tareas representativas de visión por computadora, generación de imágenes, recuperación aumentada por generación, modelado secuencial y procesamiento de lenguaje natural.

El proyecto implementa cinco módulos principales:

1. CNN para clasificación de imágenes.
2. DCGAN para generación de imágenes.
3. RAG para preguntas y respuestas sobre documentos.
4. LSTM para clasificación de sentimiento.
5. Transformer para clasificación de texto.

Cada módulo incluye preparación de datos, entrenamiento, evaluación, visualización de resultados y registro de métricas.

## Estructura del repositorio

```text
project-ml-portfolio/
├── notebooks/
│   ├── 0_overview.ipynb
│   ├── 1_cnn_classification.ipynb
│   ├── 2_dcgan_generation.ipynb
│   ├── 3_rag_qa.ipynb
│   ├── 4_lstm_time_series.ipynb
│   └── 5_transformer_finetune.ipynb
│
├── src/
│   └── utils.py
│
├── results/
│   ├── summary.csv
│   ├── rag_examples.csv
│   ├── lstm_good_bad_examples.csv
│   ├── transformer_good_bad_examples.csv
│   └── figures/
│
├── docs/
│   └── report.md
│
├── assets/
│   └── rag_docs/
│
├── requirements.txt
└── README.md
```

## Modelos desarrollados

El proyecto está compuesto por cinco notebooks principales:

1. `1_cnn_classification.ipynb`
   Modelo CNN aplicado a la clasificación de imágenes del dataset Fashion-MNIST.

2. `2_dcgan_generation.ipynb`
   Modelo DCGAN aplicado a la generación de imágenes sintéticas usando Fashion-MNIST.

3. `3_rag_qa.ipynb`
   Sistema RAG para preguntas y respuestas sobre documentos PDF del curso.

4. `4_lstm_time_series.ipynb`
   Modelo LSTM bidireccional aplicado a clasificación de sentimiento usando IMDB.

5. `5_transformer_finetune.ipynb`
   Modelo Transformer DistilBERT aplicado a clasificación de sentimiento usando una muestra reducida de IMDB.

## Resultados principales

Las métricas generales de los modelos se almacenan en:

```text
results/summary.csv
```

Resumen de resultados obtenidos:

1. `CNN_Fashion_MNIST`

   * Tarea: clasificación de imágenes.
   * Dataset: Fashion-MNIST.
   * Accuracy: 0.8949.
   * F1-score: 0.8954.
   * Loss final: 0.2895.

2. `DCGAN_Fashion_MNIST`

   * Tarea: generación de imágenes.
   * Dataset: Fashion-MNIST.
   * Loss final del generador: 0.9978.
   * Evaluación: cualitativa mediante imágenes generadas.

3. `RAG_FAISS_QA`

   * Tarea: preguntas y respuestas sobre documentos.
   * Fuente: PDFs del curso.
   * Evaluación: ejemplos de preguntas, respuestas, fuentes recuperadas y verificación cualitativa.

4. `LSTM_IMDB`

   * Tarea: clasificación binaria de sentimiento.
   * Dataset: IMDB.
   * Accuracy: 0.8245.
   * F1-score: 0.8242.
   * Loss final: 0.5632.

5. `Transformer_DistilBERT_IMDB`

   * Tarea: clasificación binaria de sentimiento.
   * Dataset: IMDB reducido.
   * Accuracy: 0.8300.
   * F1-score: 0.8290.
   * Loss final: 0.4041.

## Visualizaciones

Las figuras generadas se encuentran en:

```text
results/figures/
```

Esta carpeta incluye:

* curvas de pérdida y accuracy;
* matrices de confusión;
* ejemplos de imágenes reales y generadas;
* ejemplos de predicciones correctas e incorrectas.

## Archivos de resultados

Los archivos principales de resultados son:

```text
results/summary.csv
results/rag_examples.csv
results/lstm_good_bad_examples.csv
results/transformer_good_bad_examples.csv
```

Estos archivos permiten revisar métricas generales, ejemplos del sistema RAG y ejemplos de predicciones de los modelos de texto.

## Ejecución del proyecto

Se recomienda ejecutar los notebooks en Google Colab con Python 3.10 o superior.

Para instalar dependencias generales:

```bash
pip install -r requirements.txt
```

Algunos notebooks instalan dependencias específicas dentro del propio entorno de ejecución, especialmente los módulos de RAG y Transformer.

Orden sugerido de ejecución:

1. `0_overview.ipynb`
2. `1_cnn_classification.ipynb`
3. `2_dcgan_generation.ipynb`
4. `3_rag_qa.ipynb`
5. `4_lstm_time_series.ipynb`
6. `5_transformer_finetune.ipynb`

Para los modelos DCGAN, LSTM y Transformer se recomienda utilizar GPU en Google Colab.

## Reporte técnico

El informe completo del proyecto se encuentra en:

```text
docs/report.md
```

Este reporte incluye:

* resumen ejecutivo;
* problema y datasets;
* metodología por módulo;
* resultados;
* discusión;
* lecciones aprendidas;
* trabajo futuro.

## Reproducibilidad

Los notebooks incluyen configuración de rutas, semillas aleatorias, almacenamiento de figuras y registro de métricas. Los resultados se centralizan en la carpeta `results/`.

El archivo `src/utils.py` contiene funciones auxiliares para guardar métricas, generar curvas de aprendizaje y construir matrices de confusión.

## Conclusión general

El proyecto cumple con la implementación de cinco familias representativas de modelos de Deep Learning: CNN, GAN, RAG, LSTM y Transformer. Los resultados muestran el uso de modelos supervisados, generativos, secuenciales y basados en atención, integrados dentro de un repositorio organizado y documentado para fines académicos y de portafolio.

# Proyecto Final: Portafolio de Modelos de Deep Learning

**Autora:** Jessica Correa
**Curso:** Deep Learning 
**Fecha:** 2026

## 1. Resumen ejecutivo

Este proyecto presenta un portafolio práctico de modelos de Deep Learning aplicados a tareas representativas de visión por computadora, generación de imágenes, recuperación aumentada por generación, modelado secuencial y procesamiento de lenguaje natural. Se implementaron cinco módulos principales: una CNN para clasificación de imágenes, una DCGAN para generación de imágenes, un sistema RAG para preguntas y respuestas sobre documentos, una LSTM para clasificación de sentimiento y un modelo Transformer basado en DistilBERT. Cada módulo fue entrenado, evaluado y documentado mediante métricas, visualizaciones, ejemplos cualitativos y registro de resultados en archivos reproducibles.

## 2. Problema y datasets

El proyecto busca comparar distintas familias de modelos de aprendizaje profundo en tareas concretas y representativas.

| Modelo      | Tarea                                   | Dataset / Fuente |
| ----------- | --------------------------------------- | ---------------- |
| CNN         | Clasificación de imágenes               | Fashion-MNIST    |
| DCGAN       | Generación de imágenes                  | Fashion-MNIST    |
| RAG         | Preguntas y respuestas sobre documentos | PDFs del curso   |
| LSTM        | Clasificación de sentimiento            | IMDB             |
| Transformer | Clasificación de sentimiento            | IMDB reducido    |

Para la CNN y la DCGAN se utilizó Fashion-MNIST, un conjunto de imágenes de prendas de vestir en escala de grises. Para los modelos secuenciales y de lenguaje se utilizó IMDB, orientado a clasificación binaria de reseñas positivas y negativas. Para el módulo RAG se usaron documentos PDF del curso como base de conocimiento.

## 3. Metodología

### 3.1 CNN para clasificación de imágenes

Se implementó una red neuronal convolucional sobre Fashion-MNIST. La arquitectura incluyó dos bloques convolucionales con MaxPooling, seguidos de una capa densa, Dropout y una capa de salida Softmax para clasificación multiclase. Las imágenes fueron normalizadas al intervalo [0, 1] y adaptadas al formato requerido por las capas convolucionales.

### 3.2 DCGAN para generación de imágenes

Se implementó una Deep Convolutional Generative Adversarial Network. El generador recibió vectores de ruido aleatorio y produjo imágenes sintéticas de 28x28 píxeles. El discriminador fue entrenado para distinguir imágenes reales de Fashion-MNIST e imágenes generadas. El entrenamiento se realizó durante 5 épocas para mantener un tiempo razonable de ejecución.

### 3.3 RAG para preguntas y respuestas

El sistema RAG se construyó a partir de documentos PDF del curso. Primero se extrajo el texto de los documentos, luego se dividió en fragmentos y se generaron embeddings con un modelo MiniLM. Posteriormente se construyó una base vectorial FAISS para recuperación semántica. Finalmente, se generaron respuestas a partir del contexto recuperado utilizando un modelo generativo liviano.

### 3.4 LSTM para texto secuencial

Se implementó una LSTM bidireccional para clasificación binaria de sentimiento sobre IMDB. Las reseñas fueron convertidas a secuencias numéricas, luego se aplicó padding a longitud fija. El modelo incluyó una capa de embeddings, una capa LSTM bidireccional, Dropout y capas densas. Tras detectar señales de sobreajuste con 3 épocas, se ajustó el entrenamiento a 2 épocas.

### 3.5 Transformer para clasificación de texto

Se utilizó DistilBERT, un modelo Transformer preentrenado, para clasificación binaria de sentimiento. Se trabajó con una muestra reducida de IMDB, compuesta por 1000 reseñas de entrenamiento y 500 de prueba, con el fin de mantener un tiempo de ejecución razonable en Google Colab. El modelo fue ajustado durante 2 épocas.

## 4. Resultados

Los resultados principales se resumen en la siguiente tabla:

| Modelo                      | Accuracy | F1-score | Loss final | Épocas | Parámetros |
| --------------------------- | -------: | -------: | ---------: | -----: | ---------: |
| CNN_Fashion_MNIST           |   0.8949 |   0.8954 |     0.2895 |      5 |     225034 |
| DCGAN_Fashion_MNIST         |      N/A |      N/A |     0.9978 |      5 |    2543809 |
| RAG_FAISS_QA                |      N/A |      N/A |        N/A |      0 |        N/A |
| LSTM_IMDB                   |   0.8245 |   0.8242 |     0.5632 |      2 |     714369 |
| Transformer_DistilBERT_IMDB |   0.8300 |   0.8290 |     0.4041 |      2 |   66955010 |

### 4.1 Resultados CNN

La CNN alcanzó una accuracy de 0.8949 y un F1-score ponderado de 0.8954. Las curvas de aprendizaje muestran una disminución progresiva de la pérdida y un aumento de la accuracy, sin evidencias fuertes de sobreajuste. La matriz de confusión indicó que las clases más difíciles fueron aquellas visualmente similares, como Shirt, T-shirt/top, Pullover y Coat.

### 4.2 Resultados DCGAN

La DCGAN generó imágenes sintéticas a partir de ruido aleatorio. Con 5 épocas, las muestras generadas presentaron formas parcialmente similares a prendas o calzado, aunque todavía con borrosidad y baja definición. Las pérdidas del generador y discriminador mostraron la dinámica competitiva propia de las GANs. No se calculó FID oficial, priorizando una evaluación cualitativa visual.

### 4.3 Resultados RAG

El sistema RAG recuperó fragmentos relevantes desde los documentos PDF y generó respuestas basadas en el contexto recuperado. Se guardaron ejemplos de preguntas, respuestas, fuentes y verificación cualitativa en `rag_examples.csv`. El módulo cumplió el objetivo de integrar recuperación semántica y generación de respuestas basada en documentos.

### 4.4 Resultados LSTM

La LSTM alcanzó una accuracy de 0.8245 y un F1-score ponderado de 0.8242. Inicialmente se observó sobreajuste al entrenar durante más épocas, por lo que se redujo el entrenamiento a 2 épocas. La matriz de confusión mostró un desempeño razonablemente equilibrado entre reseñas positivas y negativas.

### 4.5 Resultados Transformer

DistilBERT alcanzó una accuracy de 0.83 y un F1-score ponderado de 0.829. La matriz de confusión mostró 190 reseñas negativas correctamente clasificadas y 225 positivas correctamente clasificadas. El modelo mostró mejor recall para la clase positiva que para la negativa. Considerando el tamaño reducido del dataset utilizado, el desempeño fue adecuado.

## 5. Discusión

Los modelos supervisados obtuvieron resultados sólidos en sus respectivas tareas. La CNN presentó el mejor desempeño general en clasificación, con una accuracy cercana al 90%. En texto, tanto la LSTM como el Transformer lograron resultados adecuados, aunque DistilBERT obtuvo una ligera ventaja en accuracy y F1-score, aun utilizando una muestra reducida.

La DCGAN cumplió el objetivo de demostrar generación de imágenes, aunque la calidad visual de las muestras fue limitada debido al bajo número de épocas. Esto es esperable en modelos generativos adversariales, ya que suelen requerir más entrenamiento y ajustes finos.

El sistema RAG demostró correctamente el flujo de recuperación aumentada por generación, utilizando documentos del curso como base de conocimiento. La posibilidad de conservar fuentes recuperadas permite mayor trazabilidad de las respuestas.

## 6. Lecciones aprendidas

Durante el desarrollo del proyecto se reforzaron varias ideas importantes:

* Las CNN son muy efectivas para extraer patrones espaciales en imágenes.
* Las GANs requieren mayor sensibilidad en el entrenamiento y no se evalúan igual que los modelos supervisados.
* Los sistemas RAG dependen mucho de la calidad de los documentos, los fragmentos y la recuperación semántica.
* Las LSTM permiten modelar texto secuencial, pero pueden sobreajustarse si el entrenamiento no se controla.
* Los Transformers preentrenados ofrecen buen rendimiento incluso con fine-tuning breve, aunque requieren más recursos computacionales.

## 7. Trabajo futuro

Como trabajo futuro se propone:

* Entrenar la DCGAN durante más épocas y calcular FID.
* Usar datasets más grandes para el Transformer.
* Incorporar validación explícita durante el fine-tuning de DistilBERT.
* Comparar LSTM con GRU y otros modelos secuenciales.
* Mejorar el sistema RAG con reranking, modelos generativos más robustos y más documentos.
* Integrar seguimiento de experimentos con MLflow o Weights & Biases.

## 8. Archivos generados

Los resultados principales se almacenaron en:

* `results/summary.csv`
* `results/rag_examples.csv`
* `results/lstm_good_bad_examples.csv`
* `results/transformer_good_bad_examples.csv`

Las figuras se almacenaron en:

* `results/figures/`

Los notebooks principales del proyecto son:

* `0_overview.ipynb`
* `1_cnn_classification.ipynb`
* `2_dcgan_generation.ipynb`
* `3_rag_qa.ipynb`
* `4_lstm_time_series.ipynb`
* `5_transformer_finetune.ipynb`

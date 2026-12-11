# Clasificación de spam con NLP y Transformers

[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-green)](LICENSE)
[![Kaggle](https://img.shields.io/badge/Kaggle-notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/chiissuu/nlp-jesus-leon-romero-atienza)

Clasificación de mensajes en spam y legítimos mediante procesamiento del lenguaje natural (NLP). Es la segunda práctica de la asignatura de Inteligencia Artificial (curso 2026-2027), presentada a la competición de Kaggle [`u-tad-26-ai-spam-not-spam`](https://www.kaggle.com/competitions/u-tad-26-ai-spam-not-spam).

Comparo seis experimentos, desde una bolsa de palabras con regresión logística hasta el ajuste fino de DistilBERT y RoBERTa. El modelo elegido, **DistilBERT**, obtiene un **MCC de 0,90995 en el Public Score** y de **0,90028 en el Private Score** de Kaggle.

La competición utiliza el **MCC** (coeficiente de correlación de Matthews), que va de −1 a 1 y tiene en cuenta los aciertos y errores de las dos clases. Es más útil que la accuracy, ya que solo un 25 % de los mensajes son spam.

## Contenido

| Archivo | Qué hay |
| --- | --- |
| [`NLP_Jesus_Leon_Romero_Atienza.ipynb`](NLP_Jesus_Leon_Romero_Atienza.ipynb) | Notebook ejecutado con el código, las gráficas y la explicación de cada paso |

El notebook sigue este orden:
1. **Introducción y metodología:** métrica, etiquetas y pasos comunes a todos los experimentos.
2. **Configuración:** scikit-learn, TensorFlow y Keras, PyTorch y Hugging Face, con dos GPU Tesla T4.
3. **Datos:** 7.097 mensajes etiquetados (5.322 legítimos y 1.775 de spam), con un reparto 80/20 entre entrenamiento y validación y semilla 42.
4. **Experimentos E0–E5:** preparación del texto, arquitectura, entrenamiento, curvas, matriz de confusión y conclusiones de cada uno.
5. **Comparación y elección** del modelo final.
6. **Predicciones** para la competición (`submission.csv`).
7. **Conclusiones y referencias.**

## Experimentos

| Experimento | Modelo | MCC validación | Accuracy validación | MCC público | MCC privado |
| --- | --- | ---: | ---: | ---: | ---: |
| E0 | Bolsa de palabras (`CountVectorizer`) y regresión logística | 0,83450 | 93,80 % | 0,84717 | 0,85668 |
| E1 | Embeddings aprendidos y promedio (`GlobalAveragePooling1D`) | 0,81418 | 92,75 % | 0,83121 | 0,81682 |
| E2 | Embeddings y dos capas BiLSTM | 0,89948 | 96,20 % | 0,82276 | 0,81621 |
| E3 | Dos capas BiLSTM con atención | 0,83840 | 93,87 % | 0,86427 | 0,86719 |
| **E4** | **DistilBERT con ajuste fino** | **0,89714** | **96,06 %** | **0,90995** | **0,90028** |
| E5 | RoBERTa con ajuste fino | 0,90905 | 96,55 % | 0,91897\* | 0,89556\* |

\* E5 se envió fuera de plazo y su CSV procede de una ejecución anterior, que obtuvo un MCC de validación de 0,91640.

Elegí **E4**, ya que fue el mejor envío dentro de plazo. El MCC privado se conoció después del cierre y confirma la elección: es el mayor de los seis experimentos.

Las conclusiones principales son cuatro:
- La **bolsa de palabras** (E0) es una referencia rápida y competitiva, que supera a E1 y E2 en Kaggle.
- Las BiLSTM (E2) mejoran la validación, pero esa mejora **no se mantiene en Kaggle**.
- Los **Transformers preentrenados** (E4 y E5) son el salto más grande: E4 mejora el MCC público de E3 en 0,04568.
- Más complejidad no garantiza mejores resultados en todos los conjuntos: RoBERTa supera a DistilBERT en el público, pero no en el privado.

## Ejecutar

Puedes ver el notebook ejecutado o copiarlo y ejecutarlo directamente en [Kaggle](https://www.kaggle.com/code/chiissuu/nlp-jesus-leon-romero-atienza), con **Copy & Edit**.

El notebook está pensado para Kaggle: lee los datos de `/kaggle/input/competitions/...`. Para ejecutarlo hace falta unirse a la competición, añadir sus datos al notebook y activar **GPU e Internet**, que se utiliza para instalar Transformers y descargar los modelos preentrenados. Los datos **no se incluyen** en el repositorio.

E4 y E5 se ejecutan en un proceso de Python aparte (`transformer_spam.py`, que crea el propio notebook), ya que TensorFlow y PyTorch daban problemas al compartir la GPU en el mismo proceso.

En local:

```bash
pip install tensorflow torch "transformers==4.57.3" datasets accelerate scikit-learn pandas matplotlib joblib jupyter
jupyter notebook NLP_Jesus_Leon_Romero_Atienza.ipynb
```

Antes, cambia las rutas de `/kaggle/input/...` por la carpeta donde tengas los datos. Para entrenar las BiLSTM y los Transformers en un tiempo razonable hace falta una GPU.

## Tecnologías

Python · scikit-learn · TensorFlow · Keras · PyTorch · Hugging Face Transformers · DistilBERT · RoBERTa · pandas · Matplotlib · Kaggle

## Licencia

Distribuido bajo la licencia MIT. Consulta el archivo [LICENSE](LICENSE).

## Autor

**Jesús León Romero Atienza**: [github.com/chiissuu](https://github.com/chiissuu)

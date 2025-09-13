 **Grupo:** 28 


**Integrantes:** 

---

## I. Descripción General
 

---



## II. Notebook del Proyecto

---

## III. Etapa 1 – Construcción de Modelos de Analítica de Textos
- ## Documentación del proceso de aprendizaje automático  
### Modelo Canvas 

| **Sección** | **Descripción** |
|-------------|-----------------|
| **Tarea de Aprendizaje** | Es un aprendizaje supervisado en el que se asigna a cada opinión ciudadana una etiqueta correspondiente a un ODS (1, 3 o 4). Los resultados posibles son: clasificación en ODS 1 (Fin de la pobreza), ODS 3 (Salud y bienestar) u ODS 4 (Educación de calidad) y estos se obtienen en el instante de recibir un nuevo texto (tiempo cercano al real). |
| **Decisiones** | Los resultados del modelo permiten identificar de manera automática las problemáticas expresadas por los ciudadanos y asociarlas con los Objetivos de Desarrollo Sostenible. De esta manera las organizaciones pueden orientar de forma más precisa las políticas públicas, y en las áreas de los objetivos clave de este proyecto se puede priorizar los recursos en pobreza, salud y educación.|
| **Propuesta de Valor** | El proyecto está dirigido para el Fondo de Población de las Naciones Unidas (UNFPA), junto con las entidades gubernamentales que trabajan en torno a los ODS. El problema que buscamos resolver surge de la dificultad que representa analizar de manera manual grandes volúmenes de opiniones ciudadanas, algo que puede resultar bastante costoso y poco eficiente. Además, existe el riesgo de que sesgos en los datos o errores en la clasificación conduzcan a conclusiones equivocadas. |
| **Recolección de Datos ** | N/A |
| **Fuentes de Datos** | ¿Qué fuentes de datos se utilizan (archivos, APIs, bases de datos internas/externas)? ¿Son adecuadas para el objetivo del análisis? |
| **Simulación de Impacto** | ¿Cuáles son los valores de costo/beneficio de las decisiones (in)correctas? ¿Cuáles son los criterios de éxito del modelo? ¿Existen restricciones de equidad? |
| **Aprendizaje (Uso del Modelo)** | ¿El modelo se usa por lotes o en tiempo real? ¿Con qué frecuencia se usa? |
| **Construcción de Modelos** | En este proyecto se implementarán al menos tres algoritmos supervisados, con el fin de comparar su desempeño y seleccionar el más adecuado. El modelo deberá actualizarse cuando se disponga de nuevos datos que esten mas actualizados o en el momento en que su rendimiento caiga por debajo del umbral esperado. Se cuenta con aproximadamente dos semanas para la construcción inicial de los modelos, y para realizar los ajustes y la evaluación correspondiente. |
| **Ingeniería de Características** | ¿Qué variables/características se utilizan? ¿Qué transformaciones se aplican a los datos originales (limpieza, normalización, agregaciones)? |
| **Monitoreo** | N/A |


- ## Entendimiento y preparación de los datos 
En esta etapa realizamos un análisis exploratorio de los datos con el fin de comprender mejor tanto la variable objetivo como las variables explicativas.

Primero, analizamos la distribución de la variable objetivo (ODS 1, 3 y 4). Los resultados mostraron un desbalance en las clases: la mayoría de las opiniones corresponden al ODS 4 (42%), seguido del ODS 3 (37%) y finalmente el ODS 1 (21%). Esto puede llegar a afectar el desempeño de los modelos de clasificación, especialmente en la clase con menos datos, y sugiere la necesidad de hacer un balanceo en los datos mas adelante.

Luego, exploramos las características de los textos, particularmente su longitud en palabras y caracteres. Identificamos que los textos tienen en promedio alrededor de 108 palabras y 683 caracteres, con una dispersión moderada. La mayoría de los textos se encuentran entre 80 y 130 palabras, aunque existen algunos más extensos que superan las 250 palabras. Este análisis nos permitió entender que los datos son lo suficientemente descriptivos para ser procesados por técnicas de representación como TF-IDF o embeddings. 

_Para ver de manera más específica los datos, dirigirse al [Notebook](https://github.com/BI-202502-LosPowerBI/Proyecto1-Grupo28/wiki/Proyecto-1-%E2%80%93-Anal%C3%ADtica-de-Textos-(Grupo-28)#ii-notebook-del-proyecto) en la sección 2._

- Modelado y evaluación  
- Resultados  
- Trabajo en equipo  




---



## IV. Video



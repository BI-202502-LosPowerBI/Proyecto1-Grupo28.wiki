###  **Grupo:** 28 


### **Integrantes:** 

* Juan Diego Rodriguez Barragan - 202221822
* Juan Pablo Reyes Romero - 202310852
* Santiago Pineda Quintero - 202023262


## I. Descripción General

Este proyecto tiene como propósito aplicar técnicas de analítica de textos y aprendizaje automático para clasificar opiniones ciudadanas en relación con los Objetivos de Desarrollo Sostenible (ODS) priorizados: ODS 1 (Fin de la pobreza), ODS 3 (Salud y bienestar) y ODS 4 (Educación de calidad).

**Objetivos del proyecto:**

* Desarrollar modelos de clasificación supervisada capaces de asociar automáticamente opiniones ciudadanas a los ODS seleccionados.

* Evaluar diferentes algoritmos de aprendizaje automático y comparar su desempeño en términos de precisión, recall y F1-score.

* Seleccionar los modelos con mejor desempeño y analizar su capacidad de generalización en un conjunto de validación independiente.

* Proponer un enfoque de analítica de textos que pueda ser utilizado por entidades como el Fondo de Población de las Naciones Unidas (UNFPA).
 


## II. Notebook del Proyecto

[Notebook](https://github.com/BI-202502-LosPowerBI/Proyecto1-Grupo28/blob/main/Proyecto_1_Entrega_1.ipynb)

## III. Etapa 1 – Construcción de Modelos de Analítica de Textos
- ### Documentación del proceso de aprendizaje automático  

**Modelo Canvas**

[Canvas](https://github.com/BI-202502-LosPowerBI/Proyecto1-Grupo28/blob/main/Canvas.pdf)

Se vuelve a agregar el canvas en a wiki para que se facilite la legibilidad de este.

| **Sección** | **Descripción** |
|-------------|-----------------|
| **Tarea de Aprendizaje** | Es un aprendizaje supervisado en el que se asigna a cada opinión ciudadana una etiqueta correspondiente a un ODS (1, 3 o 4). Los resultados posibles son: clasificación en ODS 1 (Fin de la pobreza), ODS 3 (Salud y bienestar) u ODS 4 (Educación de calidad) y estos se obtienen en el instante de recibir un nuevo texto (tiempo cercano al real). |
| **Decisiones** | Los resultados del modelo permiten identificar de manera automática las problemáticas expresadas por los ciudadanos y asociarlas con los Objetivos de Desarrollo Sostenible. De esta manera las organizaciones pueden orientar de forma más precisa las políticas públicas, y en las áreas de los objetivos clave de este proyecto se puede priorizar los recursos en pobreza, salud y educación.|
| **Propuesta de Valor** | El proyecto está dirigido para el Fondo de Población de las Naciones Unidas (UNFPA), junto con las entidades gubernamentales que trabajan en torno a los ODS. El problema que buscamos resolver surge de la dificultad que representa analizar de manera manual grandes volúmenes de opiniones ciudadanas, algo que puede resultar bastante costoso y poco eficiente. Además, existe el riesgo de que sesgos en los datos o errores en la clasificación conduzcan a conclusiones equivocadas. |
| **Recolección de Datos** | N/A |
| **Fuentes de Datos** | En este caso, el conjunto de datos forma parte del proyecto OSDG Community Dataset. Este mismo contiene diferentes documentos, que son tenidos en consideración como muestra para el presente análisis. Cabe decir que esta fuente de información empleada, ha sido validad por expertos en la temática, así como por voluntarios. Ahora bien, cabe destacar que estos datos funcionan claramente para el análisis de relación de los textos con los ODSs respectivos. Esto se da gracias a que siempre se encuentran implicadas con el área de investigación, que son los ODS solicitados, que permiten tener patrones para poder llevar a cabo el entrenamiento óptimo del modelo.  |
| **Simulación de Impacto** | Primeramente, los valores de costo/beneficio de las decisiones (in)correctas parten de los Falsos Negativos, ya que pueden implicar la oportunidad de identificar o dar más relevancia a un problema urgente. Paralelamente, existe el caso contrario, que es el hacer más énfasis en aquellas problemáticas que quizás no lo requieren, malgastando tiempo y recursos significativos. Por otro lado, sobre las métricas, las más determinantes es el F1-Score, ya que colabora en la revisión de la precisión del modelo en el conjunto de datos, y su relación de equilibrio con el Recall. Adicionalmente, requerimos bastante del segundo en caso de haber empate empleando el F1-Score, ello considerando que indaga en que tan bien el modelo encuentra todos los datos reales o positivos del grupo de instancias. Finalmente, sobre las restricciones de equidad, se puede decir que es incierta. Esto se justifica desde la fuente de los datos, que no exploran intensamente la procedencia de cada texto particular. Al todo hallarse en un mismo idioma, la posibilidad de que sectores sociales o áreas políticas puedan referirse más a una temática que otros, e igualmente ser analizados igualitariamente, indica que es probable que el modelo pueda inclinarse más hacia un grupo de instancias que a otra. |
| **Aprendizaje (Uso del Modelo)** | Tomando el caso en el que el modelo ya se encuentre totalmente entrenado, se puede afirmar que se emplearía netamente por lotes. Esto teniendo en cuenta su funcionalidad base, que es la abstracción y análisis de características, a partir de un segmento de datos. |
| **Construcción de Modelos** | En este proyecto se implementarán al menos tres algoritmos supervisados, con el fin de comparar su desempeño y seleccionar el más adecuado. El modelo deberá actualizarse cuando se disponga de nuevos datos que esten mas actualizados o en el momento en que su rendimiento caiga por debajo del umbral esperado. Se cuenta con aproximadamente dos semanas para la construcción inicial de los modelos, y para realizar los ajustes y la evaluación correspondiente. |
| **Ingeniería de Características** | La característica esencial que se uso para este caso es el TF-IDF, que mide la importancia de una palabra en un segmento o en un grupo de textos. En este caso, a los datos originales se les llevo a cabo una limpieza general, relacionados con la unicidad, completitud, consistencia y validez. Adicionalmente, se desarrolló una vectorización a través de tf-idf; precisamente empleando uniéramos y bigramas, descartando términos en menos del 1% y en más del 80% de las filas, y normalizando acentos. |
| **Monitoreo** | N/A |


- ### Entendimiento y preparación de los datos 
En esta etapa realizamos un análisis exploratorio de los datos con el fin de comprender mejor tanto la variable objetivo como las variables explicativas.

Primero, analizamos la distribución de la variable objetivo (ODS 1, 3 y 4). Los resultados mostraron un desbalance en las clases: la mayoría de las opiniones corresponden al ODS 4 (42%), seguido del ODS 3 (37%) y finalmente el ODS 1 (21%). Esto puede llegar a afectar el desempeño de los modelos de clasificación, especialmente en la clase con menos datos, y sugiere la necesidad de hacer un balanceo en los datos mas adelante.

Luego, exploramos las características de los textos, particularmente su longitud en palabras y caracteres. Identificamos que los textos tienen en promedio alrededor de 108 palabras y 683 caracteres, con una dispersión moderada. La mayoría de los textos se encuentran entre 80 y 130 palabras, aunque existen algunos más extensos que superan las 250 palabras. Este análisis nos permitió entender que los datos son lo suficientemente descriptivos para ser procesados. 

_Para ver de manera más específica los datos, dirigirse a la sección 2 dentro del [Notebook](https://github.com/BI-202502-LosPowerBI/Proyecto1-Grupo28/wiki/Proyecto-1-%E2%80%93-Anal%C3%ADtica-de-Textos-(Grupo-28)#ii-notebook-del-proyecto)._ https://github.com/BI-202502-LosPowerBI/Proyecto1-Grupo28/blob/main/Proyecto_1_Entrega_1.ipynb

Siguiendo con la preparación de los datos: 

Primero, revisamos la unicidad de las filas para asegurarnos de que no hubiera duplicados en el set de los datos. Confirmamos que todas las observaciones eran únicas, por lo que no fue necesario eliminar registros en este paso.

Después verificamos la completitud de la información, comprobando que no existieran valores nulos en las columnas de textos ni en las etiquetas. Los resultados mostraron que no había valores faltantes, lo que permitió continuar sin necesidad de imputación ni eliminación de filas.

En cuanto a la validez y consistencia, confirmamos que no hubiera textos vacíos o repetidos. Esto era importante para evitar sesgos y redundancias en el entrenamiento del modelo. Tras las pruebas, se verifico que todos los registros eran válidos y no se encontraron problemas en este aspecto.

Posteriormente, realizamos la división de los datos en conjuntos de entrenamiento, prueba y validación. El set de datos se dividió de la siguiente manera, quedando aproximadamente un 70% para entrenamiento, un 20% para prueba y un 10% para validación. Así buscamos realizar las pruebas y entrenamientos de los modelos pensados. Luego para que no quede ningún sesgo sobre los datos de prueba se usan al final los datos de validación para elegir los mejores 3 modelos. 

Finalmente, procedimos con la vectorización de los textos utilizando TF-IDF. Este proceso permitió transformar los textos en representaciones numéricas considerando unigramas y bigramas, descartando términos muy raros o demasiado frecuentes y normalizando los acentos. El resultado fue un vocabulario de más de dos mil términos, que sirvió como base para entrenar y evaluar los diferentes algoritmos.

_Para ver los detalles numericos y el código de este proceso, dirigirse a la sección 3 del [Notebook](https://github.com/BI-202502-LosPowerBI/Proyecto1-Grupo28/wiki/Proyecto-1-%E2%80%93-Anal%C3%ADtica-de-Textos-(Grupo-28)#ii-notebook-del-proyecto)._


- ### Modelado y evaluación  

Antes de pasar con los 3 modelos principales, cada integrante del grupo implementó dos modelos de clasificación distintos. De esta manera, se buscó explorar varios enfoques de aprendizaje supervisado y contar con diferentes alternativas. Esto nos permite identificar cuáles eran los más funcionales y apropiados para la clasificación y el problema del negocio. Las métricas que seran usadas sirven para medir la calidad de los modelos. Precisión indica qué tan correcto es el modelo al clasificar las opiniones, recall muestra qué tanto logra identificar de cada tema sin dejar casos por fuera, y el F1-score combina ambas medidas para dar una visión equilibrada del desempeño.

_Los modelos y las metricas obtenidas para cada uno se pueden encontrar en la sección 4 del [Notebook](https://github.com/BI-202502-LosPowerBI/Proyecto1-Grupo28/wiki/Proyecto-1-%E2%80%93-Anal%C3%ADtica-de-Textos-(Grupo-28)#ii-notebook-del-proyecto)._

**Regresión Logística** 

Hicimos un modelo de Regresión Logística configurado con class_weight="balanced" para compensar el desbalance entre las clases y un máximo de 2000 iteraciones para asegurar la estabilidad en el entrenamiento.

La matriz de confusión evidenció que la mayoría de los casos fueron clasificados correctamente, con pocos errores repartidos entre las clases. En particular, la clase ODS 1 (Fin de la pobreza) presentó algunos falsos negativos, mientras que ODS 3 (Salud y bienestar) y ODS 4 (Educación de calidad) mostraron un desempeño más alto.

En la evaluación sobre el conjunto de prueba, los resultados fueron:

* Precisión general del modelo: 96.3%

* F1-score promedio ponderado: 0.9627

* La clase ODS 4 alcanzó el mejor desempeño con un F1-score de 0.976, seguida de ODS 3 con 0.963, mientras que la clase ODS 1 obtuvo un F1-score de 0.934.

**SVC Lineal**

Entrenamos un modelo de Support Vector Classifier (SVC) lineal, configurado con class_weight="balanced" para compensar el desbalance de clases y un parámetro de regularización C=1.0. Este hiperparámetro C controla el equilibrio entre lograr un margen amplio y minimizar los errores de clasificación:

* Valores pequeños de C generan un margen más amplio pero permiten más errores, lo que favorece la generalización.
* Valores grandes de C fuerzan al modelo a clasificar correctamente todos los puntos de entrenamiento, a costa de un margen más pequeño y mayor riesgo de sobreajuste.

La matriz de confusión evidenció que la gran mayoría de predicciones fueron correctas, con pocos errores dispersos entre las clases. Aunque se utilizó class_weight="balanced" para compensar el desbalance, la clase ODS 1 continúa siendo la más difícil de clasificar. 

En la evaluación sobre el conjunto de prueba, los resultados fueron los siguientes:

* Precisión general del modelo: 96.5%
* F1-score promedio ponderado: 0.9648
* La clase ODS 4 (Educación de calidad) alcanzó el mejor desempeño con un F1-score de 0.978, seguida de ODS 3 (Salud y bienestar) con 0.963. La clase ODS 1 (Fin de la pobreza) obtuvo un F1-score de 0.939, ligeramente menor debido a la menor representación de esta categoría en los datos.

En comparación con la regresión logística, el SVC lineal obtuvo métricas muy cercanas, lo que muestra que este modelo también puede ser una opción viable para ser considerado.



**SGD Classifier**

Entrenamos un modelo de Stochastic Gradient Descent Classifier configurado con loss="log_loss" para optimizar la función logística y con class_weight="balanced" para compensar el desbalance entre las clases. Se estableció un valor de regularización alpha=1e-4 y se permitió un máximo de 2000 iteraciones para darle al modelo suficientes pasos de aprendizaje y asegurar que lograra un ajuste estable.

El hiperparámetro alpha controla la regularización:

* Valores pequeños de alpha reducen la penalización, lo que permite que el modelo se ajuste más estrechamente a los datos de entrenamiento, con riesgo de sobreajuste.

* Valores grandes de alpha aplican una regularización más fuerte, lo que hace que el modelo sea más simple y generalice mejor, aunque puede dejar de capturar diferencias finas entre las clases.

La matriz de confusión mostró un comportamiento muy similar a los modelos anteriores, con la mayoría de predicciones correctas y errores dispersos en bajas proporciones. Los principales errores se observaron en la clase ODS 1 (Fin de la pobreza), donde hubo algunos falsos negativos.

En la evaluación sobre el conjunto de prueba, los resultados fueron:

* Precisión general del modelo: 96.3%

* F1-score promedio ponderado: 0.9627

* La clase ODS 3  alcanzó un F1-score de 0.966, la clase ODS 4  obtuvo 0.973, mientras que la clase ODS 1  presentó un valor más bajo de 0.933, repitiendo el patrón observado en los modelos anteriores debido a su menor representación en los datos.

En comparación con la regresión logística y el SVC lineal, este modelo obtuvo métricas muy cercanas, aunque con un ligero descenso en el F1-score de la clase minoritaria. 

**Ridge Classifier**

Entrenamos un modelo de Ridge Classifier configurado con class_weight="balanced" para compensar el desbalance entre clases. Este algoritmo aplica una regresión lineal con regularización L2 para problemas de clasificación, lo que ayuda con el sobreajuste:

* Con una regularización más débil, el modelo puede ajustarse demasiado a los datos de entrenamiento, aumentando el riesgo de sobreajuste.

* Con una regularización más fuerte, los coeficientes se reducen, lo que hace que el modelo sea más estable y generalice mejor, aunque puede afectar la precisión si se pierde demasiada flexibilidad.

La matriz de confusión mostró un buen desempeño general, con la mayoría de las predicciones correctas y un bajo número de errores. La clase ODS 1 (Fin de la pobreza) tuvo algunos falsos negativos, pero en menor cantidad que en otros modelos, lo que refleja una ligera mejora en su clasificación.

En la evaluación sobre el conjunto de prueba, los resultados fueron:

* Precisión general del modelo: 96.7%

* F1-score promedio ponderado: 0.9669

* La clase ODS 4 (Educación de calidad) alcanzó el mejor desempeño con un F1-score de 0.981, seguida de ODS 3 (Salud y bienestar) con 0.966. La clase ODS 1 (Fin de la pobreza) obtuvo un F1-score de 0.940, lo que representa una mejora frente al desempeño de este mismo grupo en modelos anteriores.

**Linear SVC Calibrado**

Este modelo de Linear Support Vector Classifier colo configuramos con class_weight="balanced" para compensar el desbalance entre clases y con un parámetro de regularización C=1.0. A este modelo se le aplicó un proceso de calibración con el método isotonic para que, además de predecir la clase, pudiera entregar probabilidades más confiables asociadas a cada predicción.

La matriz de confusión mostró un desempeño correcto, aunque con un número de errores ligeramente mayor que el observado en el SVC lineal sin calibrar. En particular, se evidenciaron errores adicionales en las clases ODS 1 (Fin de la pobreza) y ODS 4 (Educación de calidad).

En la evaluación sobre el conjunto de prueba, los resultados fueron:

* Precisión general del modelo: 95.7%

* F1-score promedio ponderado: 0.9567

* La clase ODS 4 alcanzó un F1-score de 0.969, seguida de ODS 3  con 0.958. La clase ODS 1 obtuvo un valor más bajo de 0.930, manteniéndose como la más difícil de clasificar.

**Complement Naive Bayes**

Por ultimo, utilizamos el modelo Complement Naive Bayes configurado con un parámetro alpha=1.0. Decidimos incluir el algoritmo Complement Naive Bayes porque, al ser una variante de Naive Bayes, ofrece un mejor manejo de escenarios con desbalance de clases y puede ser más adecuado para tareas de clasificación de texto

En este caso el Alpha: 

* Con valores bajos, el modelo confía más en los datos observados, lo que puede llevar a problemas cuando hay términos muy poco frecuentes.

* Con valores altos, se ajustan más las probabilidades, asi no se asignan probabilidades nulas a palabras poco comunes. Debido a esto, si el valor es demasiado alto, puede perder precisión al no diferenciar bien las clases.

La matriz de confusión mostró un rendimiento adecuado, con la mayoría de las predicciones correctas. Los errores se concentraron principalmente en la clase ODS 3 (Salud y bienestar), que presentó algunos falsos negativos.

En la evaluación sobre el conjunto de prueba, los resultados fueron:

* Precisión general del modelo: 95.7%

* F1-score promedio ponderado: 0.9568

* La clase ODS 3  alcanzó un F1-score de 0.963, la clase ODS 4 obtuvo 0.964, mientras que la clase ODS 1 presentó un valor más bajo de 0.931.

- ### Resultados  

A continuación, comparamos las metricas de los seis modelos, para elegir los mejores 3 y ya con estos modelos podemos verificar su capacidad de generalización y comparar su rendimiento en datos no utilizados durante el entrenamiento (Usando los datos de validación). Para la comparación tuvimos en cuenta principalmente los valores de F1-score promedio, ya que permiten equilibrar la precisión y el recall de cada clase.

<img width="989" height="590" alt="image" src="https://github.com/user-attachments/assets/3d29faf9-1d97-4e5c-a5d5-333700b2ab76" />

De acuerdo con estos resultados, los tres modelos con mejor rendimiento fueron Regresión Logística, Ridge Classifier y Linear SVC, los cuales se destacaron por mantener un F1-score macro superior al 0.96 y un desempeño consistente en las tres clases.

Luego, estos tres modelos se evaluaron con el conjunto de validación. La siguiente gráfica muestra sus métricas comparativas:

<img width="989" height="590" alt="image" src="https://github.com/user-attachments/assets/ac496e29-538d-4f40-abbe-f1e590126b05" />

Los resultados en validación mostraron un buen desempeño de estos tres algoritmos, con métricas muy cercanas entre sí. En particular, la Regresión Logística alcanzó el mejor F1-score (0.974), seguida por Ridge Classifier y, por último, Linear SVC. Con base en esto, se decidió escoger la **Regresión Logística** como el modelo final del proyecto, al ser el que mostró un mejor resultado y balance de metricas como la precisión, recall y F1-score, además de tener buen rendimiento en los datos de prueba y en la validación.


Esto ahora funciona para convertir miles de comentarios en información mas ordenada y comparable en el tiempo. El modelo elegido demostró un desempeño confiable al clasificar las opiniones ciudadanas en los tres temas priorizados: pobreza, salud y educación. De esta manera, la organización puede transformar una gran cantidad de comentarios en información clara y organizada, con un nivel de precisión alto. En términos prácticos, esto significa que ahora es posible entender mejor qué preocupa a la gente, seguir tendencias a lo largo del tiempo y contar con bases sólidas para tomar decisiones, para luego medir el impacto de las acciones implementadas. Igualmente, se identificaron las palabras más destacadas en cada ODS, que sirven para resumir el contenido típico de las opiniones y ayudan a interpretar el enfoque de las conversaciones.


- ### Trabajo en equipo  

**Rol de cada integrante:**

Juan Diego fue el líder de proyecto y de analítica. Se encargó de coordinar las reuniones, organizar la distribución de tareas y subir la entrega final al repositorio. Además, realizó la vectorización de los datos e implementó el modelo de SGDClassifier y RidgeClassifier, revisó sus resultados en prueba y validación, y participó en la comparación con los demás algoritmos.

Santiago asumió el rol de líder de negocio. Fue responsable de redactar la descripción general y los objetivos del proyecto, ayudo con el perfilamiento de los datos. También implementó el modelo de Complement NB  y SVC lineal calibrado, analizó las diferentes matrices de confusión y documentó los resultados en la wiki.

Juan Pablo trabajó como líder de datos. Ayudo a completar el canvas. Preparó el conjunto de datos, verificó su validez y completitud. Implementó el modelo de Regresión Logística y SVC lineal revisó sus métricas de evaluación y colaboro para poder juntar los resultados de los distintos algoritmos para integrarlos en la wiki.


**Tiempo requerido para el desarrollo de la entrega:**

- Juan Diego : 3,5 horas
- Santiago : 3 horas
- Juan Pablo : 3 horas

**Distribución de puntos:**

- Juan Diego : 34 puntos
- Santiago : 33 puntos
- Juan Pablo : 33 puntos


**Uso de ChatGPT en el proyecto:**

Esta IA fue de apoyo en el proyecto en aquellos momentos en los que se desconocían los métodos para poder desarrollar ciertas acciones que se requerían. Se comprende desde código desconocido para el desarrollo de modelos, los inputs correctos para poder integrar las gráficas de análisis, ademas de ayuda con la redacción de la wiki. Cumplió la labor de recurso en caso de desconocimiento o estancamiento precisamente.


**Reuniones de Grupo:**

| **Reunión** | **Descripción** |
|-------------|-----------------|
| **Reunión de lanzamiento y planeación** | El día jueves 4 de Septiembre, se desarrollo dicha reunión, en la que fueron participes todos los integrantes del grupo. Sobre todo, se establecieron los roles, las tareas a realizar, y todas las consideraciones relevantes que debíamos de tener en cuenta para la culminación exitosa del proyecto. Los detalles asociados a la misma se encuentran en la parte posterior de la sección, en la que se indaga en las labores personales de cada uno. |
| **Reunión de ideación** | El día jueves 4 de Septiembre se llevó a cabo esta reunión, que es una continuación de la de lanzamiento. Precisamente analizamos a cabalidad las diferentes implicaciones para el negocio de que tan bueno o malo haría sido nuestro modelo. Para eso mismo tuvimos bastante presentes los objetivos iniciales de la organización, así como las motivaciones sociales envueltas. Igualmente, al ser un segmento de soluciones bastante amplio acotamos el enfoque que se le tenía que dar; particularmente a los ODSs asignados preliminarmente.|
| **Reuniones de seguimiento** | Las reuniones de seguimiento se designaron desde la fecha de reunión inicial, todos los lunes luego de la clase de Inteligencia de Negocios, a las 12:30 del mediodía. Básicamente comentamos en horario presencial los avances y dudas que surgían, y considerando lo complementarias que eran cada una de las asignaciones, al presentarse cualquier problema, nos apoyamos mutuamente en espacio virtual en las noches del mismo día. De ese modo teníamos los tres bastante presente el desarrollo y el enfoque que se le estaba dando al proyecto, todo con el fin de poder proveer el mejor producto posible.  |
| **Reunión de finalización** | El día 13 de Septiembre a las 2:00pm se llevó a cabo la consolidación del trabajo final. Esta fecha fue sustancial ya que luego de desarrollar el Notebook en su totalidad, completamos aspectos de documentación y de explicación del proceso dentro de la Wiki. Además de eso, se grabo exitosamente el vídeo requerido, que es prueba del proceso atravesado, y que lo finaliza de la mejor manera. Finalmente, destacamos los puntos de mejora para las siguientes entregas, entre los que se encuentra el manejo del tiempo, y la posibilidad de llevar a cabo más reuniones de seguimiento. Esto sabiendo que fueron situaciones académicas externas las que retuvieron un poco el avance exponencial. |





## IV. Datos de Prueba

[Archivo de datos de prueba](https://github.com/BI-202502-LosPowerBI/Proyecto1-Grupo28/blob/main/datos_prediccion_proyecto.xlsx)


## V. Video




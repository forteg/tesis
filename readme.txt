-----Generación de datasets sintéticos-----

data_sintetica_make_classification(n_muestras, n_caracteristicas, porcentaje_correlacion, porcentaje_solapamiento, desbalance)

n_muestras → Controla el tamaño del dataset (cantidad de instancias).

n_caracteristicas → Número de features, que afecta la dimensionalidad y complejidad del espacio de características.

porcentaje_correlacion → Define cuántas features son redundantes, simulando correlación entre variables. 
Más correlación → menos información
independiente → afecta la complejidad intrínseca.

porcentaje_solapamiento → Ajusta la separabilidad (class_sep) entre clases. 
Más solapamiento → clases menos distinguibles → mayor complejidad.

desbalance → Ajusta los pesos de las clases para simular desequilibrio de clases, lo cual aumenta la dificultad de los modelos para generalizar.

-----Resampling / Oversampling-----
resampling_method(method, X_train, y_train)

Métodos implementados: SMOTE, Borderline-SMOTE, KMeans-SMOTE, ADASYN, RandomOverSampler, None.

Objetivo: equilibrar clases desbalanceadas y explorar cómo diferentes métodos de re-muestreo afectan la performance del modelo.

Esto es importante porque la complejidad percibida por un modelo no es solo intrínseca al dataset, sino también relativa al desequilibrio de clases.


-----Definición de modelos-----

get_modelos()


Modelos: Logistic Regression, Perceptron, Random Forest, SVM.

Todos están configurados con parámetros balanceados (class_weight='balanced') para lidiar con desbalance.

Sirve para contrastar cómo modelos lineales y no lineales responden a datasets de distinta complejidad


-----Evaluación de modelos-----

evaluar_modelos(modelos, X_train, y_train, X_test, y_test)

Métricas usadas: F1, Precision, Recall, Balanced Accuracy, PR-AUC.

Permite medir el desempeño del modelo en función de la complejidad del dataset, lo cual es clave para tu tesis.

Al aplicar distintos métodos de oversampling y distintos modelos, puedes contrastar qué factores del dataset afectan más la performance.

-----Cálculo de complejidad-----

cc = px.ComplexityCalculator()
cc.fit(X, y)
score = cc.score()



Uso de la librería pmlb (o px en tu código) para calcular un score de complejidad.

Esto mide, de manera agregada, cuán difícil es aprender el dataset para un modelo.

Influye directamente tamaño, correlación, solapamiento, desbalance y número de features, porque el algoritmo calcula complejidad basada en:

Separabilidad de clases.

Correlaciones y redundancia.

Distribución de instancias en el espacio de características.

Este score se guarda y luego se relaciona con el rendimiento de los modelos (F1, PR-AUC, etc.) para ver cómo la complejidad del dataset impacta en la performance.






-----Loop principal (Main)-----

Itera sobre escenarios parametrizados (CSV con combinaciones de tamaño, correlación, solapamiento, desbalance, features).

Por cada escenario:

Genera el dataset sintético.

Calcula complejidad (cc.score()).

Divide en train/test.

Aplica diferentes métodos de oversampling.

Ajusta modelos (opcional Grid/RandomizedSearchCV).

Evalúa métricas de desempeño.

Guarda resultados y errores en CSV.

Esto te permite tener un registro exhaustivo de cómo la complejidad afecta la performance de cada modelo y cada técnica de oversampling.

















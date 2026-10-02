# Decisiones del nuevo pipeline

## Qué se filtra

Se parte del COCO de `raw_selected`. Se convierten sus anotaciones a polígonos YOLO,
con índices de categoría contiguos desde cero; no se presupone que COCO ya tenga
esos índices. Cada parte de un polígono multipart se trata como una instancia,
siguiendo el criterio del conversor heredado. Las coordenadas se normalizan y
limitan al intervalo [0,1]. Se calcula el área por la fórmula del cordón y se
descartan partes menores que `min_area_fraction` o degeneradas. Se quitan también
líneas idénticas tras redondear a seis decimales.

El dataset contiene RLE, así que no se omite esa representación. Se decodifica
con pycocotools y se extraen contornos externos simplificados con tolerancia de un
píxel. Los agujeros de las máscaras no se representan en el formato poligonal
usado; se rellenan y se cuentan en el informe. Los recuentos de partes antes/después
no son directamente comparables al número original de anotaciones multipart.

Las imágenes no se retocan ni se recortan al filtrar anotaciones. Los píxeles de
estructuras descartadas siguen visibles. Por eso el filtro altera la supervisión
de YOLO, no elimina visualmente ese contenido para DINOv2. Si se quisiera ocultar
estructuras en píxeles sería un experimento distinto y habría que aplicarlo de
manera compatible a imágenes nuevas sin usar sus etiquetas reales.

## División y prevención de fugas

El criterio de división usa especies y presencia de rasgos para estratificar, pero
ninguna característica se normaliza con val/test. Los grupos de duplicados exactos
son indivisibles. Se resuelven redondeos por especie y globales; cada especie recibe
al menos un grupo en cada split. Una búsqueda aleatoria reproducible minimiza
carencias de cobertura anatómica y desviaciones de sus proporciones. Sus objetivos
y la semilla están en `splits.py` y en la configuración.

YOLO se ajusta con train y su mejor checkpoint se elige con val. DINOv2 está
congelado. Los vectores anatómicos de train, val y test se obtienen siempre a partir
de predicciones del mismo checkpoint, no de etiquetas reales. Los clasificadores
se ajustan solo con train, se seleccionan por F1 macro en val y se evalúa el elegido
en test. Los transformadores y PCA se ajustan solo con train.

Los vectores YOLO de train proceden de imágenes vistas por el segmentador. Esto
puede darles una calidad distinta a los de test. Test sigue siendo un conjunto
reservado para este entrenamiento nuevo; para un estudio más estricto de la
segunda etapa se podrían generar predicciones out-of-fold del segmentador, lo
que requeriría entrenar varios segmentadores. Esa extensión no está implementada.

Solo hay identificadores de especie. No se garantiza independencia por espécimen
físico ni por lote de adquisición. Las métricas describen clasificación de imágenes
del mismo catálogo; no evalúan reconocimiento de especies desconocidas.

## Qué contienen los vectores

YOLO produce, para cada clase anatómica: número de instancias, suma, media,
desviación y máximo de fracciones de área, confianza media y fracción del número
total de instancias. Se añade el total de instancias de la imagen. Con 14 clases,
son `1 + 14*7 = 99` componentes. Las máscaras predichas también pasan el umbral de
área. El umbral de confianza y NMS quedan fijados en configuración.

`area_sum` suma áreas de instancias, no la unión de sus píxeles. Puede superar 1
si hay solapamientos. Una imagen sin detecciones conserva un vector anatómico de
ceros y se incluye en el clasificador; no se elimina para mejorar artificialmente
el resultado.

DINOv2 ViT-S/14 entrega 384 componentes visuales por imagen. Se utiliza RGB,
redimensionado del lado corto a 256, recorte central de 224×224 y normalización
ImageNet. Es la transformación de evaluación elegida, no una comparación píxel a
píxel con las máscaras. Para otro `image_size`, el lado corto crece en proporción
256/224. El descriptor resume ese recorte central.

La fusión tiene **483 componentes**. Cada bloque se estandariza con medias y
desviaciones de train, se normaliza a norma L2 y se concatena con el mismo peso
por bloque. Así, los 384 componentes de DINOv2 no dominan por cantidad a los 99
anatómicos. Este preprocesado se guarda junto al clasificador.

Esta implementación combina los vectores fuera de YOLO. DINOv2 no se inyecta en
su cabeza ni recibe gradientes del segmentador. Tampoco se arrastran la pérdida
semántica personalizada ni los priors del repositorio antiguo. Es una base nueva
cuya contribución de cada representación puede medirse por separado.

## Modelos y métricas

Se entrenan RF y SVM para YOLO, DINO y fusión: seis candidatos con los parámetros
del YAML. RF usa `balanced_subsample`; SVM usa `balanced`. Con
`select_representation: fusion` se elige RF o SVM para la combinación. `auto`
permite seleccionar cualquiera de los seis. Los empates de F1 macro se resuelven
por accuracy de val y, finalmente, por nombre de candidato.

RF y SVM guardan modelos separados. La SVM estima probabilidades con la calibración
interna de libsvm usando únicamente train; con pocas muestras por especie esas
probabilidades pueden ser poco fiables. `predict` puede diferir de la especie con
mayor probabilidad en SVM, por lo que accuracy y top-1 por probabilidad no están
obligados a coincidir.

Accuracy mide la proporción de imágenes acertadas. Recall macro promedia el recall
de cada especie, F1 macro promedia su F1 y les da el mismo peso. Balanced accuracy
coincide con recall macro cuando se evalúan todas las especies. Precision macro,
F1 ponderado, top-3/top-5, matriz de confusión y resultados por especie complementan
la evaluación. El top-k se limita al número de especies disponibles. Como análisis
secundario se calculan también accuracy, balanced accuracy, F1 macro y top-k por
género, considerando como género la primera palabra del nombre científico. Estas
métricas permiten reconocer errores dentro del mismo género, pero no intervienen en
la selección del modelo, que sigue priorizando la clasificación exacta de especie.
El resumen de candidatos incluye accuracy y F1 de train con el prefijo `train_`
únicamente como diagnóstico de sobreajuste; la selección usa solo validación.

No se reportan cifras reales antes de entrenar. La prueba sintética comprueba
funcionamiento, no calidad científica. La selección y sus ajustes se deben cerrar
antes de usar test; explorar repetidamente test para cambiar umbrales invalida su
papel como evaluación final.

## Similitud y representación

Se calculan similitudes coseno sobre los vectores transformados. Un valor cercano
a 1 indica orientación parecida; la distancia es `1 - similitud`. El resultado no
es una probabilidad de compartir especie. Para vectores nulos no hay orientación
definida; la implementación de sklearn devuelve similitud 0 y el informe cuenta
esos casos para evitar interpretarlos como evidencia de diferencia biológica.

Hay matrices imagen-imagen y especie-especie. Las segundas comparan centroides del
split analizado. El informe compara distancias de pares de la misma especie y de
especies distintas; `within_species.csv` añade número de imágenes, pares disponibles
y especie vecina. Las medias globales ponderan por pares y favorecen especies más
numerosas. No se atribuye significación estadística a los pares, que comparten
imágenes y no son observaciones independientes.

PCA se ajusta con train, proyecta el split configurado y muestra cuánta varianza de
train explican sus dos componentes. Se guarda una fila por imagen con coordenadas
y especie. Con 96 especies la figura es un resumen; utiliza el CSV para inspeccionar
identificadores concretos. El silhouette es exploratorio, puede ser bajo y no
sustituye la evaluación supervisada.

## Referencias de las interfaces empleadas

- [Ultralytics: entrenamiento y reanudación](https://docs.ultralytics.com/modes/train/)
- [Meta: DINOv2](https://github.com/facebookresearch/dinov2)
- [Meta: transformaciones de imagen](https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/transforms.py)
- [scikit-learn: métricas de evaluación](https://scikit-learn.org/stable/modules/model_evaluation.html)

Consultadas el 19 de septiembre de 2026. El código depende de las bibliotecas
indicadas en `pyproject.toml`; revisa sus licencias si distribuyes el proyecto.

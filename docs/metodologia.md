# Metodología del caso de estudio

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

La configuración principal aplica el filtro del catálogo EUTR y conserva
los géneros con al menos tres piezas. En esta colección se asume que cada
código corresponde a una pieza física. Las fotos y vistas de cada pieza
permanecen juntas. La ejecución de Whood reserva 9 piezas para prueba y utiliza
20 para desarrollo. En Anacardium, `split.genus_test_specimens` fija la pieza
0035 para prueba. El resto de la partición utiliza la semilla configurada.

YOLO se ajusta con una subdivisión de las piezas de desarrollo. Se reserva
una pieza por género para seleccionar sus pesos. DINOv2 permanece congelado.
El segmentador es común a los pliegues LOSO del clasificador, de modo que
una pieza de validación del clasificador puede haber intervenido en el ajuste
del segmentador. Esta limitación afecta a los candidatos de YOLO y fusión.
Las piezas de prueba se mantienen fuera del ajuste de ambos componentes.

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

DINOv2 ViT-S/14 produce un descriptor de 384 componentes. La configuración
principal alinea la imagen RGB, la divide en 4 × 4 teselas y prepara cada una
a 224 × 224 píxeles con normalización ImageNet. La media de los 16 descriptores
conserva las 384 componentes. El segmentador procesa la vista completa.

La fusión tiene **483 componentes**. Cada bloque se estandariza con medias y
desviaciones de train, se normaliza a norma L2 y se concatena con el mismo peso
por bloque. Así, los 384 componentes de DINOv2 no dominan por cantidad a los 99
anatómicos. Este preprocesado se guarda junto al clasificador.

Esta implementación combina los vectores fuera de YOLO. DINOv2 no se inyecta en
su cabeza ni recibe gradientes del segmentador. Tampoco se arrastran la pérdida
semántica personalizada ni los priors del repositorio antiguo. Es una base nueva
cuya contribución de cada representación puede medirse por separado.

## Modelos y métricas

El generador combina tres representaciones con RF, SVM y kNN. Para cada
combinación compara tres valores de un hiperparámetro en 20 pliegues LOSO.
En cada pliegue se excluye una pieza completa, se ajustan el escalado y el
clasificador con las demás y se promedian las probabilidades de las fotografías
originales de la pieza reservada. Se selecciona por F1 macro por pieza.
El modelo elegido se ajusta con las 20 piezas de desarrollo.

La calibración utiliza las predicciones de LOSO para géneros conocidos y
excluye un género completo por pliegue (LOGO) para simular desconocidos.
Whood aplica dos umbrales a la confianza máxima del mismo clasificador.
Los objetivos del 90 % corresponden a la calibración. En prueba se informa
también de cobertura, acierto entre las aceptadas y rechazo de desconocidas.

Las categorías de evaluación distinguen las fotografías de una pieza de
entrenamiento (S), una pieza nueva de género conocido (G) y un género ajeno
al catálogo (N). La exactitud y el top-k de clasificación se interpretan sobre
los géneros conocidos. Consulta las [configuraciones alternativas](variantes.md)
para los experimentos por especie, con partición fija o por centroides.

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
y especie. La figura resume la distribución de los datos; utiliza el CSV para inspeccionar
identificadores concretos. El silhouette es exploratorio, puede ser bajo y no
sustituye la evaluación supervisada.

## Referencias de las interfaces empleadas

- [Ultralytics: entrenamiento y reanudación](https://docs.ultralytics.com/modes/train/)
- [Meta: DINOv2](https://github.com/facebookresearch/dinov2)
- [Meta: transformaciones de imagen](https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/transforms.py)
- [scikit-learn: métricas de evaluación](https://scikit-learn.org/stable/modules/model_evaluation.html)

Consultadas el 19 de septiembre de 2026. El código depende de las bibliotecas
indicadas en `pyproject.toml`; revisa sus licencias si distribuyes el proyecto.

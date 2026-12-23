# Maderas: clasificación de especies y predicción de género

Pipeline de imágenes macroscópicas de madera con YOLO11-seg, DINOv2 y
clasificadores Random Forest, SVM y KNN. Compara tres representaciones:
anatomía predicha por YOLO, características visuales de DINO y su fusión.
También puede predecir el género mediante distancias a centroides de especies.

## Configuración de partida

El ejemplo principal clasifica por género y compara YOLO11-seg, DINOv2 y su
fusión con RF, SVM y KNN. Usa una separación por pieza física, validación
LOSO y calibración del rechazo con datos de entrenamiento. Las 16 vistas
adicionales se promedian con la fotografía original. Los umbrales de Whood
se obtienen de la ejecución exportada que carga su servidor independiente.

## Modos de datos: COCO y DINO sin COCO

El comportamiento del pipeline lo determina exclusivamente `data.mode` en el
YAML:

- `data.mode: coco` es el modo original. `raw_dir` debe contener `images/`, el
  archivo COCO y las anotaciones; se entrenan y usan YOLO, DINO y, si se pide,
  la fusión de ambos.
- `data.mode: dino` activa el modo sin COCO. `raw_dir` es una carpeta plana de
  fotografías y no se leen anotaciones ni se carga YOLO. En este modo,
  `classifier.select_representation` debe ser `dino`.

Por tanto, el flujo descrito a continuación se ejecuta solo cuando el YAML
contiene `data.mode: dino`. Cambiar ese valor a `coco` conserva el flujo
original basado en anotaciones.

### Ejemplo alternativo por especie con DINO sin COCO: `test_images_EUTR_100`

Crea config.dino.yaml a partir del YAML principal. En este archivo usa `classifier.target: species`,
`genus_rejection.enabled: false` y `classifier.average_training_views: false`.
Configura `data.mode: dino`, una carpeta plana
`data.raw_dir: test_images_EUTR_100`, `classifier.select_representation: dino`
y `run_dir: artifacts/experiment_new_input`. Cada archivo debe empezar por el
identificador de especie seguido de `-` o `_`, por ejemplo `0030-1.JPG`. El
identificador se busca en `data/raw_selected/especies.json` para recuperar el
nombre científico. No se leen anotaciones COCO ni se carga YOLO.

En esta configuración, `data.eutr_species_xlsx: null` desactiva el filtro EUTR
para incluir todas las especies presentes en la carpeta. Para aplicar de nuevo
ese filtro, se indica la ruta del Excel y su hoja en el YAML.

Desde la raíz del proyecto, con `maderas_limpio` activado:

```powershell
python -m maderas doctor --config config.dino.yaml
python -m maderas audit-data --config config.dino.yaml  # opcional
python -m maderas prepare --config config.dino.yaml
python -m maderas extract --config config.dino.yaml
python -m maderas train-classifiers --config config.dino.yaml
python -m maderas analyze --config config.dino.yaml
```

`prepare` divide por especie en train, val y test y mantiene juntas las copias
idénticas. `extract` crea únicamente vectores DINO de 384 valores, además de
las vistas aumentadas de train configuradas. `train-classifiers` ajusta
`dino_rf`, `dino_svm` y `dino_knn`, selecciona por F1 macro de validación y
evalúa el elegido una única vez en test; también ajusta centroides de género si
están habilitados. `train-yolo` no está disponible en este modo.

`audit-data` inspecciona los archivos y el filtrado sin crear el dataset de
entrenamiento. Las fotos de piezas distintas no pueden agruparse si no existen
identificadores de pieza. Para iniciar otro entrenamiento, asigna un `run_dir`
nuevo; no reutilices una carpeta de experimento ya creada.

## 1. Entorno y directorio de trabajo

Los ejemplos siguientes son para PowerShell y se ejecutan desde la raíz del proyecto:

```powershell
conda activate maderas_limpio
Set-Location "C:\Users\oliga\Desktop\CDIA\CDIA-4\TFG\maderas_proyecto"
```

Para una instalación nueva, Python 3.10 o superior:

```powershell
conda create -n maderas_limpio python=3.10 -y
conda activate maderas_limpio
python -m pip install -e ".[demo,external]"
```

El extra `demo` instala Streamlit; `external` instala soporte HEIC mediante
pillow-heif. Con un entorno ya instalado, no es necesario recrearlo.
Comprueba que PyTorch y torchvision sean compatibles con tu GPU/CUDA:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Las versiones de dependencias se definen en `pyproject.toml` y las versiones
reales se registran en los experimentos. DINOv2 y los pesos base de YOLO pueden
descargarse la primera vez. Conserva sus hashes y la revisión del código DINO
para reproducir un experimento.

## 2. Configuración y datos

Esta sección describe principalmente la estructura del modo `coco`. Para el
modo `dino`, la configuración de ejemplo y los comandos específicos están al inicio
del documento.

La configuración versionada es `config.yaml`. Los comandos de esta guía usan
`config.local.yaml`, una copia local excluida de Git. En un clon nuevo puedes
crearla desde la raíz del proyecto con el siguiente comando de PowerShell.

```powershell
if (-not (Test-Path -LiteralPath config.local.yaml)) {
    Copy-Item -LiteralPath config.yaml -Destination config.local.yaml
}
```

- La configuración de partida usa `data.mode: coco`, `dino.tiles: 4` y
  `wide_augment.copies: 16`. Los rangos del perfil `legacy` se definen en
  `maderas/wide_augment.py`. Para cambiarlos, añade las claves correspondientes
  en `wide_augment`.
- La selección manual de `Anacardium` solo se aplica a la división `train_test`
  por género de esta colección. Retira `split.genus_test_specimens` si cambias
  de catálogo o quieres que la semilla determine todas las piezas de prueba.
- `run_dir` identifica el experimento completo. Para un entrenamiento nuevo,
  cambia ese valor a una carpeta nueva, por ejemplo
  `artifacts/experiment_augmentation_002`. No reutilices una carpeta entrenada
  para cambiar sus datos, aumentos o descriptores.
- En `evaluate_external.py`, el argumento `experiment_augmentation` es el
  nombre de la carpeta dentro de `artifacts/`, no la ruta al YAML.
  Cámbialo también en los comandos si eliges otro experimento.
- Las rutas relativas del YAML se resuelven desde ese archivo. Las rutas de
  entrada/salida escritas en los comandos se indican desde la raíz del proyecto.

Entrada de entrenamiento:

```text
data/raw_selected/
  images/
    0003-1.jpg
    ...
  instances_selected.json
  especies.json
  2026_03_23 Listado maderas EUTR marcadas 1.xlsx
```

El COCO aporta estructuras anatómicas y polígonos/RLE. El prefijo del nombre
aporta el ID de especie; `especies.json` lo relaciona con el nombre científico.
`prepare` conserva solo los IDs del catálogo EUTR configurado mediante
`data.eutr_species_xlsx` y `data.eutr_species_sheet`. Registra especies
excluidas, imágenes ausentes, partes filtradas y cobertura por split.

El filtro `filter.min_area_fraction` es una fracción del área de la imagen:
0,001 equivale al 0,1 % y 0,003 al 0,3 %. El local actual usa 0,001.
Las imágenes sin polígonos válidos no se eliminan: reciben etiquetas vacías.

## 3. Entrenamiento completo de un experimento nuevo

**Si el experimento ya está entrenado y solo quieres probar fotos externas,
ve directamente al apartado 5.** No repitas `prepare`, `extract` o el
entrenamiento sobre sus carpetas existentes.

Antes de empezar, configura un `run_dir` nuevo en `config.local.yaml`.
Para la configuración COCO, sigue el orden de abajo. Si ya completaste prepare, continúa en train-yolo con el mismo YAML. Pasa al siguiente comando solo cuando el anterior termine correctamente.

```powershell
# Comprueba rutas, versiones y disponibilidad de CUDA.
python -m maderas doctor --config config.local.yaml

# Opcional: inspecciona datos, filtros y splits sin crear el dataset YOLO.
python -m maderas audit-data --config config.local.yaml

# Prepara las etiquetas, el manifiesto y las particiones.
python -m maderas prepare --config config.local.yaml

# Entrena YOLO11-seg con train; el checkpoint se selecciona con val.
python -m maderas train-yolo --config config.local.yaml

# Extrae originales y, si se ha activado, vistas adicionales solo de train.
python -m maderas extract --config config.local.yaml

# En la configuración actual, selecciona por LOSO y evalúa en test.
# También ajusta los centroides si genus_distance.enabled es true.
python -m maderas train-classifiers --config config.local.yaml

# Genera PCA, similitudes, distancias y gráficas.
python -m maderas analyze --config config.local.yaml
```

La configuración actual compara nueve candidatos de género con YOLO, DINOv2
y fusión. Selecciona por F1 macro por pieza física mediante LOSO. Con el
rechazo activado, train-classifiers guarda también su calibración.


Las etapas principales protegen sus carpetas existentes. Si una ejecución
deja una etapa incompleta, conserva los archivos para diagnóstico; no supongas
que se puede relanzar o reanudar cualquier etapa automáticamente.
Solo `train-yolo` ofrece reanudación explícita:

```powershell
python -m maderas train-yolo --config config.local.yaml --resume
```

Necesita `yolo/weights/last.pt` y la configuración original. Un entrenamiento
ya finalizado puede no admitir más reanudación en Ultralytics.

## 4. Aumento de datos: solo train

Los parámetros se encuentran en el bloque `augment` de ambos YAML:

```yaml
augment:
  views_per_image: 4
  rotation_angles: [0, 90, 180, 270]
  flip_types: [none, horizontal, vertical, both]
  scale: [0.7, 1.0]
  color: 0.5
  clahe_probability: 0.5
  clahe_clip_limit: 2.0
  clahe_tile_grid: 8
```

| Parámetro | Función | Cómo desactivarlo |
|---|---|---|
| `views_per_image` | Vistas adicionales por foto original de train | `0` desactiva todo |
| `rotation_angles` | Un giro aleatorio de cuarto de vuelta por vista | `[0]` |
| `flip_types` | Una opción: ninguna, horizontal, vertical o ambas | `[none]` |
| `scale` | Fracción de cada lado conservada en un recorte aleatorio | `[1.0, 1.0]` |
| `color` | Intensidad de cambios de brillo, contraste, saturación y ganancias RGB | `0` |
| `clahe_probability` | Probabilidad de CLAHE sobre luminancia | `0` |
| `clahe_clip_limit` | Límite del contraste local de CLAHE | Positivo; se ignora si la probabilidad es 0 |
| `clahe_tile_grid` | Cuadrícula local de CLAHE, no parches de DINO | Se ignora si la probabilidad es 0 |

Las transformaciones se pueden combinar. Con `color: 0.5`, brillo y contraste
varían entre 0,85 y 1,15; saturación entre 0,80 y 1,20; ganancias RGB entre
0,95 y 1,05 por canal. CLAHE modifica el canal L de Lab, no convierte la salida
a escala de grises. `scale: [0.7, 1.0]` conserva entre el 70 % y el 100 %
de cada lado: el mínimo de área es aproximadamente el 49 %.

Las vistas se generan después de fijar los splits. YOLO y DINO recalculan sus
vectores sobre **la misma imagen transformada**. Los nueve clasificadores,
sus escaladores y los centroides usan originales de train más vistas.
Esta etapa no ajusta los pesos neuronales de YOLO ni DINO; el entrenamiento
de YOLO sigue siendo una etapa anterior independiente.

Las métricas de train, val y test cuentan fotografías originales, no las
vistas adicionales. Las vistas no son nuevos especímenes independientes.
El aumento busca robustez frente a variaciones similares a las simuladas;
no garantiza mejora externa ni reproduce otro plano anatómico de corte.

`augment.rotation_angles` controla giros aleatorios de las vistas adicionales de
train. `classifier.rotation_angles` controla las vistas de inferencia: `[0]`
mantiene una sola vista; `[0, 90, 180, 270]` promedia las probabilidades de
especie de las cuatro. Las imágenes rectangulares se giran sin recortar bordes.
El género por centroides y el rechazo usan siempre el vector original (0°).
Cambiar solo los ángulos de inferencia no requiere volver a entrenar, pero sí
una evaluación nueva con otro `--output-name`.
`evaluate_external.py` permite comparar `[0]` y cuatro vistas sobre los mismos
modelos usando `--rotation-angles 0` o `--rotation-angles 0 90 180 270`.

## Rechazo de especies desconocidas

```yaml
species_rejection:
  enabled: true
  target_known_acceptance: 0.95
```

`train-classifiers` ajusta un centroide DINO por especie utilizando únicamente
las fotografías originales de train. Para cada foto de train de una especie con
al menos dos fotos, calcula su distancia al centroide dejando esa foto fuera.
El percentil indicado fija un umbral de distancia coseno. El informe
`species_rejection/metadata.json` guarda el umbral, la aceptación aparente de
conocidas y la tasa de falsa aceptación de clases simuladas como desconocidas.
Estas cifras de calibración proceden de train y pueden ser optimistas si varias
fotos son de la misma pieza. Una imagen alejada de todos los centroides recibe
`final_species: null`, además de la predicción cerrada para el diagnóstico.
La salida no demuestra que la especie sea desconocida: también puede deberse
a otro dispositivo, escala o calidad de imagen.

Para un experimento ya entrenado, se puede ajustar únicamente esta rama si el
directorio `species_rejection/` todavía no existe:

```powershell
python -m maderas train-species-rejection --config config.local.yaml
```

La evaluación externa guarda cobertura, exactitud entre imágenes aceptadas,
exactitud efectiva contando rechazos y falsas aceptaciones de especies ausentes.
La rama de género sigue siendo independiente del rechazo de especie.
En la evaluación externa, `--rejection on` y `--rejection off` permiten comparar
el mismo clasificador y las mismas fotos con o sin el umbral guardado.

## 5. Probar test_images_EUTR_100 con recortes

Ejemplo para el experimento ya entrenado `experiment_augmentation`.
La carpeta de entrada debe contener las fotos directamente, sin subcarpetas,
con nombres como `0003-1.JPG` o `0003_foto.jpg`.
El ID inicial debe existir en `especies.json`; el nombre se usa como etiqueta,
no se infiere del contenido.

### 5.1. Preparar la región útil de madera

```powershell
python -m maderas prepare-external --config config.local.yaml `
  --input test_images_EUTR_100 `
  --output artifacts/external_inputs/eutr_100_roi
```

La salida debe ser nueva y estar fuera de la entrada. **Si ya tienes
`artifacts/external_inputs/eutr_100_roi/manifest.csv`, no repitas esta orden
sobre la misma carpeta: revisa los recortes y pasa a la evaluación.**
Para cambiar parámetros de recorte, usa otra salida y su nuevo manifiesto.

`prepare-external` necesita que exista el dataset preparado del `run_dir`
local, pero no necesita haber entrenado los modelos. Conserva las fotos
originales y produce:

```text
artifacts/external_inputs/eutr_100_roi/
  images/        JPEG numerados, orientados mediante EXIF y recortados
  review/        miniaturas originales con la caja de recorte en rojo
  manifest.csv   etiquetas, rutas, procedencia, coordenadas y hashes
  skipped.csv    duplicados exactos excluidos del dataset interno
  summary.json   recuentos, parámetros y fotos marcadas para revisión
```

Revisa todas las hojas de `review/`, especialmente las alertas.
El recorte es una estimación por brillo: busca el mayor cuadrado en la
componente luminosa principal, rellena huecos solo en la máscara y aplica un
margen de erosión. **No es segmentación anatómica ni garantiza reconocer
correctamente madera oscura.** Los parámetros están en `external_preprocess`:

```yaml
external_preprocess:
  crop_wood: true
  mask_side: 400
  relative_level: 0.5
  min_level: 30
  erosion: 0.01
  review_fraction: 0.6
```

`crop_wood: false` exporta la foto orientada sin recorte. `mask_side` limita
la copia usada para estimar la máscara, no la resolución final.
El umbral es `max(min_level, relative_level * mediana_central)`.
`erosion: 0` quita el margen; `review_fraction` marca recortes pequeños sin
descartarlos automáticamente. Las imágenes sin región válida producen error.

Se admiten JPG/JPEG, PNG, TIFF, BMP y HEIC/HEIF. HEIC requiere pillow-heif:

```powershell
python -m pip install pillow-heif
```

No se recorren subcarpetas ni se usan los archivos `._` de macOS.
Se excluyen copias exactas del dataset interno, pero no se deduplican
automáticamente las fotos externas entre sí. Las 12 copias conservadas al
aplanar `test_images_EUTR_100` pueden contar varias veces si no se revisan.

### 5.2. Evaluar las imágenes preparadas

```powershell
python evaluate_external.py experiment_augmentation `
  --manifest artifacts/external_inputs/eutr_100_roi/manifest.csv `
  --models dino_rf dino_svm dino_knn `
  --batch 1 `
  --output-name external_evaluation_eutr_100_roi
```

No hace falta Excel: `--manifest` contiene las etiquetas y las rutas de
las imágenes recortadas. El evaluador verifica sus hashes antes de inferir.
No combines `--manifest` con `--xlsx`.

`--models dino_rf dino_svm dino_knn` evalúa solo DINO y evita cargar/ejecutar
YOLO. No cambia los modelos entrenados. Sin `--models` se evalúan todos los
candidatos guardados. El género por centroides, si está habilitado en el
experimento, se evalúa también y se muestra separado del género derivado
de la especie predicha.

Resultados de este ejemplo:

```text
artifacts/experiment_augmentation/external_evaluation_eutr_100_roi/
  model_comparison.csv
  external_predictions.csv
  summary.json
  magnification.json
  magnification_search.csv
  dino_rf/   summary.json, external_predictions.csv, rankings.csv
  dino_svm/  summary.json, external_predictions.csv, rankings.csv
  dino_knn/  summary.json, external_predictions.csv, rankings.csv
```

Repetir la evaluación con el mismo `--output-name` actualiza esos resultados.
Usa un nombre distinto, siempre `external_evaluation_<nombre>`, para conservar
condiciones diferentes. No se reentrena ningún modelo con estas fotos.

### 5.3. Abrir el visualizador

```powershell
python -m streamlit run external_evaluation_app.py -- `
  --experiment experiment_augmentation `
  --evaluation external_evaluation_eutr_100_roi
```

Abre la dirección que muestre Streamlit en la terminal. El visualizador muestra
los recortes evaluados y sus rankings guardados, sin volver a extraer vectores
para los resultados nuevos. No necesitas ejecutar antes `predict`.

## 6. Otras carpetas y evaluación con Excel

Para `test_images_genero`, la misma preparación permite otra salida:

```powershell
python -m maderas prepare-external --config config.local.yaml `
  --input test_images_genero `
  --output artifacts/external_inputs/genero_roi

python evaluate_external.py experiment_augmentation `
  --manifest artifacts/external_inputs/genero_roi/manifest.csv `
  --models dino_rf dino_svm dino_knn --batch 1 `
  --output-name external_evaluation_genero_roi

python -m streamlit run external_evaluation_app.py -- `
  --experiment experiment_augmentation `
  --evaluation external_evaluation_genero_roi
```

Si ya existe el manifiesto, omite la preparación. Para otra carpeta con
prefijos de especie, cambia `--input`, `--output`, `--manifest` y el nombre
de evaluación de forma coherente.

La ruta antigua con Excel sigue disponible para imágenes numeradas como
`1.jpg`, `2.png`, etc. Por ejemplo, sin el recorte de `prepare-external`:

```powershell
python evaluate_external.py experiment_augmentation `
  --images-dir test_images_ext `
  --xlsx "test_images_ext/Listado fotos para prueba.xlsx" `
  --models dino_rf dino_svm dino_knn --batch 1 `
  --output-name external_evaluation_ext

python -m streamlit run external_evaluation_app.py -- `
  --experiment experiment_augmentation --evaluation external_evaluation_ext
```

La hoja por defecto es `ordenadas`; usa `--sheet` si tiene otro nombre.
Debe contener `Numero`, `Codigo Madera` y `Especie`. Las filas sin número
no se evalúan. Debe existir una imagen para cada número válido y no haber
números repetidos. `--top-k N` controla el ranking evaluado.
El script obtiene los vectores directamente: no necesita JSON de `predict`.

Para `test_images`, las imagenes 17 y 23 se han retirado intencionadamente.
Excluyelas tambien de las etiquetas y metricas de esta ejecucion, sin editar
el Excel original:

```powershell
python evaluate_external.py experiment_augmentation `
  --images-dir test_images `
  --xlsx "data/raw_selected/Listado fotos para prueba.xlsx" `
  --exclude-numbers 17 23 `
  --models dino_rf dino_svm dino_knn --batch 1 `
  --output-name external_evaluation_test_images
```

`--exclude-numbers` omite exclusivamente los numeros indicados, tanto de la
inferencia como del denominador de las metricas. Los registra en `summary.json`.
Si falta cualquier otra imagen etiquetada, se sigue produciendo un error.

## 7. Género por centroides DINO

```yaml
genus_distance:
  enabled: true
  metric: mahalanobis  # cosine, euclidean o mahalanobis
```

El escalador y los centroides por especie se ajustan solo con train, incluidas
sus vistas aumentadas si existen. Los vectores se estandarizan y normalizan
por L2. La salida es el género de la especie cuyo centro quede más cerca;
el ranking compara géneros distintos tomando su menor distancia.

- `cosine`: distancia angular respecto a cada centro.
- `euclidean`: distancia recta en el espacio transformado, sin blanqueo.
- `mahalanobis`: usa una covarianza compartida estimada con LedoitWolf
  sobre residuos intraespecie para ponderar las diferencias entre direcciones.

Las distancias y el margen entre géneros no son probabilidades. Esta rama no
detecta géneros desconocidos: necesita alguna especie entrenada de cada género.
Es independiente del clasificador de especie, por lo que sus métricas son
iguales en los candidatos RF/SVM/KNN evaluados sobre las mismas fotos.

`train-classifiers` ajusta esta rama si está activada. Para calcular otra
métrica a partir de los vectores guardados, cambia `genus_distance.metric`
en el YAML del mismo experimento y ejecuta:

```powershell
python -m maderas train-genus --config config.local.yaml
```

Se guarda en `genus_distance/<metric>/`; una carpeta de métrica existente
no se sobrescribe. No hace falta reentrenar YOLO/DINO ni los clasificadores.
El evaluador lee la última métrica guardada en `genus_distance/config.json`.
Puedes añadir `--config config.local.yaml` a la evaluación para aplicar
explícitamente sus opciones de género/inferencia: su `run_dir` debe coincidir
con el experimento indicado y sus descriptores con los guardados.

## 8. Zoom, tiling y memoria

El tiling y la corrección de escala ya existentes son opciones independientes
del aumento de train y del recorte externo. No se activan por usar recortes.

- `dino.tiles: 1` mantiene una vista por imagen. Un valor N promedia los
  descriptores de N × N celdas. Cambiarlo requiere extraer y entrenar otra vez
  en un experimento nuevo; las dimensiones del descriptor no aumentan.
- `dino.tile_batch` limita parches por pasada de DINO, no la cuadrícula.
- `--zoom 2` significa una relación lineal de campo de visión externo/train
  de 2. La cuadrícula de inferencia es `max(1, round(dino.tiles * zoom))`.
  No es una medida física del objetivo ni depende solo de los píxeles.
- `--zoom auto` prueba las cuadrículas de `magnification.grids` sobre una
  muestra reproducible. Usa la mediana de distancia coseno al train de referencia,
  incluidas vistas aumentadas si existen, y exige `min_gain` para cambiar
  de cuadrícula. No usa etiquetas externas ni garantiza mejorar el acierto.
- La corrección afecta a DINO, no a YOLO. Sin `--output-name`, una evaluación
  con zoom usa `external_evaluation_zoom`; sin zoom usa `external_evaluation`.

Ejemplo opcional de adaptación de escala sobre los mismos recortes:

```powershell
python evaluate_external.py experiment_augmentation `
  --manifest artifacts/external_inputs/eutr_100_roi/manifest.csv `
  --models dino_rf dino_svm dino_knn --batch 1 --zoom auto `
  --output-name external_evaluation_eutr_100_roi_zoom
```

`Magnification sample: 1/30` indica el avance de esa búsqueda, no un
entrenamiento. Si no hay ganancia suficiente, conserva la cuadrícula inicial.
El aumento aleatorio de train no realiza esta búsqueda.

Si aparece CUDA out of memory durante evaluación, selecciona solo DINO con
`--models`. Si sigue ocurriendo, añade `--device cpu` al evaluador: mueve los
extractores utilizados a CPU para esa ejecución, sin cambiar pesos ni resultados
guardados de entrenamiento. Es más lento y requiere RAM suficiente.
Un `--batch 1` por sí solo no limita la memoria de todas las máscaras YOLO.

## 9. Resultados, independencia y reproducibilidad

Dentro de `run_dir`:

| Ruta | Contenido |
|---|---|
| `dataset/` | Imágenes/etiquetas preparadas, data.yaml, manifest.csv, config_snapshot.json e informes |
| `verification/` | Informes de preparación/auditoría del experimento |
| `yolo/weights/best.pt` | Checkpoint de segmentación seleccionado con val |
| `yolo/results.csv` y `provenance.json` | Curvas de segmentación y vínculo con el dataset |
| `features/vectors.csv` | Una fila por foto original, con especie y split |
| `features/augmented.csv` | Solo vistas adicionales de train; existe si se activó el aumento |
| `features/schema.json` | Dimensiones, columnas, parámetros y hashes de vectores/modelos/aumento |
| `classifiers/validation_comparison.csv` | Train diagnóstico y validación de los nueve candidatos |
| `classifiers/selection.json` | Nombre del candidato elegido, configuración y procedencia |
| `classifiers/test_metrics.json` | Test del candidato seleccionado |
| `classifiers/per_species_report.csv` | Informe de ese candidato; comprueba selection.json para saber cuál es |
| `classifiers/per_genus_report.csv` | Género derivado de las especies predichas por ese candidato |
| `genus_distance/<metric>/` | Modelo de centroides, metadatos, métricas y predicciones por split |
| `analysis/` | PCA, distancias, similitudes y gráficas de balance |
| `external_evaluation*/` | Resultados de cada condición externa, separados por candidato |

La separación mantiene juntas las copias exactas mediante SHA-256. Se exige
al menos un grupo distinto de cada especie por split y se busca cobertura
anatómica reproducible. Esto no iguala el tamaño de todas las clases.
Sin IDs de espécimen no se puede garantizar independencia entre fotos
distintas de la misma pieza; una validación alta no demuestra generalización
a otros dispositivos o condiciones.

Las métricas principales de especie incluyen accuracy, balanced accuracy,
F1 macro/ponderado, precision, recall y top-k. Distingue:
género de la especie predicha, género por centroides y acierto restringido a
géneros presentes en train. Una especie ausente no puede acertarse con un
clasificador cerrado; un género ausente tampoco puede recuperarse por estos
centroides. No compares porcentajes con denominadores diferentes.

Para medir el efecto de los cambios, compara las mismas fotos con/sin recorte
y modelos con/sin aumento. No selecciones parámetros o candidatos mirando el
test externo final. Registra semilla, configuración, originales/vistas y hashes.
Consulta también [docs/metodologia.md](docs/metodologia.md).

`prepare` puede crear enlaces duros en lugar de copias. No edites las fotos
originales después: los enlaces apuntan al mismo contenido. Los hashes se
comprueban antes de entrenar o extraer.

## 10. Predicción individual y pruebas

Predicción de una imagen con el modelo seleccionado del YAML:

```powershell
python -m maderas predict --config config.local.yaml --image "ruta/a/imagen.jpg"
```

Para garantizar el mismo recorte de región útil del flujo externo, utiliza
una imagen ya exportada por `prepare-external`: `predict` no ejecuta por sí
solo ese paso de preparación.

Pruebas automatizadas y comprobación opcional con modelos reales:

```powershell
python -m unittest discover -s tests -v

# Puede descargar modelos si no están en caché.
python tests/smoke_models.py
```

Estas pruebas verifican operaciones, procedencia y regresiones. No equivalen
a medir la exactitud externa ni sustituyen un entrenamiento completo.

## 11. Organización del código

| Módulo | Responsabilidad |
|---|---|
| `common.py` | Configuración, validación, hashes y metadatos |
| `prepare.py` | Limpieza COCO y preparación/recorte de fotos externas |
| `splits.py` | Cuotas por especie, agrupación por hash y cobertura anatómica |
| `segment.py` | Entrenamiento y comprobación del checkpoint YOLO |
| `features.py` | Descriptores YOLO/DINO, vistas aumentadas y corrección de escala |
| `classify.py` | Escalado, RF/SVM/KNN, selección y centroides de género |
| `analyze.py` | PCA, distancias, similitudes y gráficas |
| `predict.py` | Predicción individual |
| `cli.py` | Comandos de las etapas |
| `evaluate_external.py` | Evaluación con manifiesto o Excel |
| `external_evaluation_app.py` | Visualización de resultados externos guardados |

No se necesitan scripts auxiliares de generación de PDF o de verificación
manual para ejecutar el pipeline.
# Direct genus training (specimen-disjoint)

Direct genus training uses `classifier.target: genus` and
`data.specimen_unit: species_id`. For DINO alone, use `data.mode: dino`;
for YOLO or YOLO+DINO fusion, use `data.mode: coco`. This collection-specific assumption means
one distinct physical specimen per catalog code; it is based on the acquisition
information, not inferred from image appearance. Confirm catalog aliases with the
collection owners. Scientific genus labels come from the first word of the
catalog name, but the **classifier is trained directly on genus**, not on species.

In the original `three_way` strategy, only genera with at least three specimens
are retained. Each complete specimen is assigned to exactly one of train,
validation or test. Exact duplicate files
with conflicting specimen IDs cause an error. Fractions apply to specimen counts,
with a minimum of one specimen per genus per partition. In the earlier
`experiment_genus_001` run on original EUTR data with seed 42:
**8 genera, 29 catalog specimens, 311 photos**;
train/val/test contain **136/93/82 photos** and **13/8/8 specimens**.
Excluded images are listed in `dataset/excluded_insufficient_specimens.csv`;
original source files are never deleted. This is a single grouped holdout,
not cross-validation. External tests that reuse the same physical specimens
are not evidence of independence from training.

The following commands describe the earlier DINO-only `three_way` configuration;
restore that configuration in config.genus_dino.yaml before running them:

```powershell
python -m maderas audit-data --config config.genus_dino.yaml
python -m maderas prepare --config config.genus_dino.yaml
python -m maderas extract --config config.genus_dino.yaml
python -m maderas train-classifiers --config config.genus_dino.yaml
python -m maderas analyze --config config.genus_dino.yaml
```

Use a new `run_dir` for each experiment. There is no YOLO training step in this
mode. DINO remains frozen; tiles, orientation alignment and training augmentation
use the existing settings. Synthetic views are generated **after** splitting.
In `three_way` mode, RF, SVM and KNN are trained with genus labels; the
candidate is selected by validation macro F1 (averaged with degraded-validation
macro F1 when enabled).
Test metrics never select the winner. Scores for other test candidates are
diagnostic and must not be used to change that selection.

Open the existing viewer, even before running an external evaluation:

```powershell
python -m streamlit run external_evaluation_app.py -- --experiment experiment_genus_001 --evaluation external_evaluation_internal_test
```

The evaluation menu also contains `external_evaluation_internal_train` and
`external_evaluation_internal_val`. The genus view shows known-genus accuracy,
macro F1, specimen-balanced accuracy for internal data, per-image rankings and a
confusion matrix. It reads saved predictions without recomputing embeddings.

External evaluation of that earlier experiment uses:

```powershell
python -m maderas prepare-external --config config.local.yaml --input test_images_EUTR_100 --output artifacts/external_inputs/genus_eutr_100_roi
python evaluate_external.py experiment_genus_001 --manifest artifacts/external_inputs/genus_eutr_100_roi/manifest.csv --models dino_rf dino_svm dino_knn --batch 1 --output-name external_evaluation_eutr_100
```

If a verified external manifest already exists, reuse it and skip preparation.
External genera outside the trained eight are counted separately and excluded
from closed-set accuracy/F1. **There is no fitted unknown-genus rejection in this
mode.** The old species rejector and auxiliary species-centroid genus branch are
disabled: their thresholds and targets are inappropriate for direct genus models.
Confidence values are scores, not guarantees of external correctness.

For legacy species experiments omit `classifier.target` or set it to `species`,
restore the appropriate `data.mode`/`raw_dir`, and use a separate experiment.
Old saved experiment configurations and results remain unchanged.

## Two-to-one genus experiment with a fixed candidate (optional)

These settings describe a separate `experiment_genus_2to1_fusion_001` run:

```yaml
split:
  fractions: [0.70, 0.15, 0.15]  # Used by species or three_way genus mode
  genus_strategy: train_test
  genus_scope: min_three
classifier:
  target: genus
  select_representation: fusion
  cv: none
  genus_fixed_candidate: fusion_svm
```

`min_three` keeps the eight EUTR genera with at least three catalog codes
(29 assumed physical specimens in this collection). Whole specimens are assigned
to train or test; three specimens become two train and one test. With four or
more, the integer allocation is the closest feasible approximation to 2:1.
There is no validation set or validation-based model selection. Choose
`genus_fixed_candidate` (for example `fusion_rf`, `fusion_svm` or `fusion_knn`
with the configured fusion representation) **before** inspecting
test. The other candidates' test results are diagnostics, not grounds to switch
the selected model. Degraded validation is skipped in this mode.

With `data.mode: coco`, `prepare` also creates `dataset/yolo_train.txt` and
`dataset/yolo_val.txt`. The lists subdivide only outer-train specimens: YOLO
uses them to choose `best.pt` without seeing the outer genus test. Run
`train-yolo` after `prepare` and before `extract`. Fusion then trains the
genus classifier on the combined anatomical YOLO and visual DINO vectors.
`classifier.select_representation` can be `yolo`, `dino` or `fusion` in COCO
mode; the fixed candidate prefix must match it (for example `yolo_svm`).
In DINO-only mode, use `data.mode: dino`, `data.raw_dir: data/raw_selected/images`,
`select_representation: dino` and `genus_fixed_candidate: dino_svm`.

To include every genus, set `split.genus_scope: all`. A genus represented by
only one catalog specimen is used for training but cannot contribute an
independent test result; two-specimen genera are split one/one. Inspect
`dataset/specimens_by_split.csv` and `dataset/preparation_report.json` for the
actual counts and train-only genera. The eight-genus rule counts catalog codes,
not necessarily named species: three codes are identified only to genus.

To restore the earlier three-part genus experiment, set
`split.genus_strategy: three_way` and `split.genus_scope: min_three`; the
classifier is selected on validation macro F1. To train species instead, set
`classifier.target: species`; the existing species splits and model selection
remain in force. Remove split.genus_test_specimens when switching to three_way, and disable genus_rejection.enabled when switching to species. Use a new `run_dir` whenever changing any of these settings.

Run the configured fusion experiment with `prepare`, `train-yolo`, `extract`,
`train-classifiers`, and optionally `analyze`, using `--config config.local.yaml`.
From the repository directory:

```powershell
python -m maderas audit-data --config config.local.yaml
python -m maderas prepare --config config.local.yaml
python -m maderas train-yolo --config config.local.yaml
python -m maderas extract --config config.local.yaml
python -m maderas train-classifiers --config config.local.yaml
python -m maderas analyze --config config.local.yaml
```

Open the saved test results in the app with
`--evaluation external_evaluation_internal_test`. There is no
`external_evaluation_internal_val` in this mode.

### Calibrating rejection in an existing genus experiment

With the current confidence-based method, train-classifiers already calibrates
rejection when enabled. It uses LOSO predictions for known genera and LOGO
predictions as proxies for unknown genera. Both come from training. A prediction
is accepted when its confidence reaches the saved threshold.

Run the following command only when the classifiers and LOSO predictions
already exist and the run has no genus_rejection output yet. It creates that
directory and refreshes the saved results.

    python -m maderas calibrate-genus-rejection --config config.local.yaml

Run external evaluation again to report the new rejection results.

Closed-set
accuracy and macro F1 still use known genera and raw predictions. The app also
shows known-genus coverage, unknown-genus rejection and open-set accuracy.
These values must be interpreted together: a strict threshold can reject valid
known genera. A species absent from training but belonging to a trained genus
may still receive that genus; this mechanism rejects *unfamiliar genera*, not
individual unknown species.

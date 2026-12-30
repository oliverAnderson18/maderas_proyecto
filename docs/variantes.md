# Configuraciones alternativas y experimentos anteriores

Vuelve a la [guía principal](../README.md) para entrenar por género con LOSO o abrir Whood.
Ejecuta estos ejemplos desde la raíz del repositorio. Los nombres de experimentos
y los archivos de configuración alternativos corresponden a cada ejemplo.

## Modos de datos: COCO y DINO sin COCO

El comportamiento del pipeline lo determina exclusivamente `data.mode` en el
YAML:

- `data.mode: coco` es el modo original. `raw_dir` debe contener `images/`, el
  archivo COCO y las anotaciones; se entrenan y usan YOLO, DINO y, si se pide,
  la fusión de ambos.
- `data.mode: dino` activa el modo sin COCO. `raw_dir` es una carpeta plana de
  fotografías y no se leen anotaciones ni se carga YOLO. En este modo,
  `classifier.select_representation` debe ser `dino`.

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

## Aumento alternativo con el bloque `augment`

Para usar esta variante, desactiva `wide_augment` con `copies: 0` y añade el siguiente bloque al YAML.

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

## Otras carpetas y evaluación con Excel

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

## Género por centroides DINO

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

## Zoom, tiling y memoria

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

## Experimentos anteriores de clasificación por género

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

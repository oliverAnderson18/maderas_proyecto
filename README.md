# Maderas: YOLO11 + DINOv2 + clasificación de especies

Un pipeline nuevo a partir de `raw_selected`, organizado en etapas pequeñas y con
una configuración común. Los scripts antiguos no son dependencias del código.

Cada imagen produce dos bloques de características: estadísticas de estructuras
anatómicas **predichas** por YOLO11-seg y un descriptor visual de DINOv2. Se juntan
en un vector que alimenta Random Forest o SVM. Por defecto se elige entre RF y SVM
usando el vector combinado; también se comparan ambos bloques por separado.

```mermaid
flowchart LR
    A[raw_selected: imágenes + COCO] --> B[Filtrar polígonos pequeños]
    B --> C[Splits por especie y cobertura anatómica]
    C --> D[Entrenar YOLO11 con train; seleccionar con val]
    D --> E[Rasgos anatómicos predichos]
    C --> F[DINOv2 congelado: vector visual]
    E --> G[Normalizar bloques con train y concatenar]
    F --> G
    G --> H[Entrenar RF y SVM con train]
    H --> I[Elegir modelo con val]
    I --> J[Evaluación final con test]
    G --> K[PCA, similitudes y distancias intra/interespecie]
```

## 1. Instalación

Python 3.10 o superior. Puedes usar tu entorno `maderas` actual o uno nuevo:

```powershell
conda create -n maderas_limpio python=3.10 -y
conda activate maderas_limpio
python -m pip install -e ".[demo]"
```

Instala una combinación compatible de PyTorch/torchvision para tu CUDA si necesitas
GPU. `python -c "import torch; print(torch.cuda.is_available())"` permite comprobarla.
El código fija Ultralytics a la versión comprobada localmente, 8.4.147, y usa
scikit-learn 1.7.x. Las versiones reales se registran en cada experimento.
`streamlit` es opcional: `pip install -e .` instala el pipeline sin la demo.

## 2. Datos y configuración

La entrada mínima es:

```text
raw_selected/
  images/
    0003-1.jpg
    ...
  instances_selected.json
```

El COCO determina las clases anatómicas y las anotaciones. El identificador de
especie sale del prefijo del nombre de la imagen, conservando los ceros iniciales.
Antes de crear los splits, `prepare` conserva únicamente los IDs incluidos en el
catálogo EUTR configurado mediante `data.eutr_species_xlsx`. Las filas sin código no
añaden ninguna especie y una celda con varios códigos, como `0700/0701`, incorpora
ambos. El informe de preparación registra las especies e imágenes descartadas.
Los `labels/`, CSV y splits antiguos no se usan para construir el nuevo experimento.

`config.yaml` es la plantilla portable. **`config.local.yaml` ya apunta a
`data/raw_selected` de este proyecto**, al peso base de YOLO11 y a la
caché local de DINOv2 de este equipo. Modifica esas rutas si cambian. No se incluyen
los 2 GB de imágenes ni pesos en el repositorio. Las rutas relativas se resuelven
desde el YAML, no desde el directorio donde abres la terminal.

Parámetros que normalmente cambiarás:

| Parámetro | Significado | Valor inicial |
|---|---|---|
| `run_dir` | Carpeta de un experimento nuevo | `artifacts/experimento_001` |
| `data.eutr_species_xlsx` | Catálogo de especies permitidas | Libro EUTR de `raw_selected` |
| `filter.min_area_fraction` | Área mínima / área de imagen | `0.003` = 0,3 % |
| `split.fractions` | Proporciones train/val/test | 70/15/15 |
| `seed` | Aleatoriedad reproducible | 42 |
| `yolo.epochs` / `patience` | Máximo de épocas / parada temprana | 100 / 20 |
| `yolo.imgsz` / `batch` | Resolución y lote del segmentador | 800 / 4 |
| `yolo.device` | `auto`, `cpu` o índice de GPU | `auto` |
| `dino.image_size` | Recorte central para el descriptor DINOv2 | 224 |
| `classifier.select_representation` | `fusion`, `yolo`, `dino` o `auto` | `fusion` |

El umbral de 0,003 se tomó del filtro heredado. A 1500×1500 píxeles corresponde a
6750 píxeles cuadrados. **Es un filtro fuerte**: comprueba el informe por clase y
elige el umbral antes de mirar los resultados de test. No se eliminan las imágenes
que se quedan sin polígonos; se guardan como imágenes con etiquetas vacías.

## 3. Comandos completos

Ejecuta desde la raíz de este repositorio:

```powershell
python -m maderas doctor --config config.local.yaml

# Inspección previa: calcula filtrado y splits, sin copiar imágenes ni entrenar.
python -m maderas audit-data --config config.local.yaml

# Construye etiquetas y particiones nuevas.
python -m maderas prepare --config config.local.yaml

# Fine-tuning YOLO11-seg: esta es la etapa larga.
python -m maderas train-yolo --config config.local.yaml

# Usa el best.pt de ESTE experimento y DINOv2 para todas las imágenes.
python -m maderas extract --config config.local.yaml

# Entrena seis candidatos, elige RF/SVM con fusión en val y evalúa el elegido en test.
python -m maderas train-classifiers --config config.local.yaml

# Representaciones visuales, distancias y similitudes.
python -m maderas analyze --config config.local.yaml

# Imagen nueva: misma extracción y mismo clasificador seleccionado.
python -m maderas predict --config config.local.yaml --image "ruta/a/imagen.jpg"

# Evaluar con tests tu experimento.
python evaluate_external.py <experimento>

# Interfaz
python -m streamlit run external_evaluation_app.py -- --experiment <experimento>
```

### Rotation augmentation and probability pooling

Set the rotations before starting a new experiment:

```yaml
classifier:
  rotation_angles: [0, 90, 180, 270]
```

`extract` creates one feature row per configured rotation after the original images
have already been assigned to train, validation and test. `train-classifiers` fits on
all training views. Train, validation, test, external evaluation and `predict` average
the class probabilities of the four views and produce one result per original image.
Use `rotation_angles: [0]` for the previous single-orientation behaviour. Changing
the rotations requires a new `run_dir` and a new `extract`/`train-classifiers` run.

Las etapas no sobrescriben experimentos existentes. Para cambiar el filtro, los
splits o repetir la comparación usa otro `run_dir`, por ejemplo
`artifacts/area_0001_seed42`. `audit-data` escribe en `data_audit/` y no sustituye
`prepare`. Si falla una etapa después de crear su carpeta, conserva sus archivos
para el diagnóstico y utiliza un experimento nuevo para repetirla.

Solo el entrenamiento interrumpido tiene reanudación explícita:

```powershell
python -m woodlab train-yolo --config config.local.yaml --resume
```

Necesita `yolo/weights/last.pt` y la configuración original. Un checkpoint ya
finalizado puede no ser reanudable; se conserva el error original de Ultralytics.

Los pesos de YOLO y DINOv2 pueden descargarse la primera vez con `config.yaml`.
La configuración local usa archivos/código en caché. Registra el hash de ambos
modelos para detectar cambios; para repetir en otro equipo conserva también una
copia o revisión fija del código DINOv2 usado.

## 4. Qué significa «balanceado»

Se conservan aproximadamente las proporciones de cada especie y las proporciones
globales 70/15/15. Esto no convierte todas las especies en clases del mismo tamaño.
RF y SVM usan ponderación de clases para compensar diferencias de frecuencia.

- Cada especie debe tener al menos tres imágenes distintas; de lo contrario se
  detiene la preparación para que la decisión sobre esa especie sea explícita.
- Los duplicados exactos, detectados por SHA-256, quedan en un solo split.
- Se prueban asignaciones reproducibles para mejorar la cobertura y el reparto de
  los 14 rasgos anatómicos, manteniendo las cuotas por especie.
- Si un rasgo es demasiado raro para estar en todos los splits, el informe lo
  muestra. La cobertura es un objetivo adicional, no una promesa imposible.
- No se usan IDs de espécimen porque no están disponibles. Fotos distintas de una
  misma pieza podrían quedar repartidas; esta limitación acompaña las métricas.

Con duplicados agrupados o especies de muy pocos ejemplos, las proporciones por
imagen pueden alejarse del objetivo. Se publican los recuentos efectivos.

## 5. Resultados

Dentro de `run_dir`:

```text
dataset/
  images/{train,val,test}/   imágenes enlazadas o copiadas
  labels/{train,val,test}/   etiquetas YOLO nuevas
  data.yaml                 entrada de Ultralytics
  manifest.csv              imagen, especie, split, rutas y hashes
  preparation_report.json   descartes, ausentes y cobertura
  species_by_split.csv      balance por especie
  traits_by_split.csv        balance por rasgo anatómico
yolo/
  weights/{best,last}.pt
  results.csv               pérdidas y métricas de segmentación de Ultralytics
  provenance.json           vínculo entre checkpoint y dataset
features/
  vectors.csv               todos los vectores con metadatos
  schema.json               columnas, dimensiones, modelos y preprocesado
classifiers/
  {yolo,dino,fusion}_{rf,svm}.joblib
  best.joblib
  validation_comparison.csv
  test_metrics.json
  test_predictions.csv
  per_species_report.csv
  confusion_matrix.csv
  per_genus_report.csv
  genus_confusion_matrix.csv
analysis/
  {yolo,dino,fusion}/
    pca.png / pca_coordinates.csv
    species_similarity.png / species_cosine_similarity.csv
    image_cosine_similarity.csv / image_index.csv
    intra_inter.png / within_species.csv
  split_balance.png
  test_confusion_normalized.png
  similarity_summary.json
  README.md
```

Las métricas principales por especie son accuracy, balanced accuracy, F1 macro,
F1 ponderado, precision macro, recall macro y top-k. También se informa de accuracy,
balanced accuracy, F1 macro y top-k por género, obtenido de la primera palabra del
nombre científico. La comparación de los seis candidatos es de **validación**, pero
la elección continúa basándose en el F1 macro por especie. Solo el elegido recibe
evaluación de test; no se elige el modelo mirando test ni se refita con test.

Los análisis muestran por defecto las imágenes de test, con normalización y PCA
ajustadas exclusivamente en train. Las matrices entre especies comparan centroides;
`within_species.csv` resume cuánto se parecen imágenes de una misma especie y cuál
es la especie vecina más próxima. Consulta [docs/metodologia.md](docs/metodologia.md)
para interpretar las escalas y las limitaciones.

## 6. Pruebas y verificación

```powershell
python -m unittest discover -s tests -v

# Prueba opcional con YOLO y DINO reales, imágenes sintéticas y CPU.
# Descarga DINOv2 si no existe la caché; --dino-repo acepta un repositorio local.
python tests/smoke_models.py
```

La segunda prueba hace actualizaciones PyTorch directas, carga/guarda YOLO, extrae
vectores con DINOv2 y ejecuta RF/SVM, análisis e inferencia. No sustituye un
entrenamiento real ni ejercita el Trainer completo de Ultralytics. El informe
[verification/RESULTADOS.md](verification/RESULTADOS.md) especifica qué se comprobó
durante la construcción y qué quedó limitado por el entorno.

## 7. Organización del código

| Módulo | Responsabilidad |
|---|---|
| `common.py` | Configuración, hashes y metadatos |
| `prepare.py` | Conversión y filtro de polígonos/RLE |
| `splits.py` | Estratificación y cobertura |
| `segment.py` | Entrenamiento YOLO11 |
| `features.py` | Descriptores anatómicos y DINOv2 |
| `classify.py` | Normalización, RF/SVM y evaluación |
| `analyze.py` | PCA, gráficas y similitudes |
| `predict.py` | Inferencia sobre imágenes nuevas |
| `cli.py` | Comandos de usuario |

Las imágenes se leen de `raw_selected`. `prepare` intenta usar enlaces duros para
ahorrar espacio; si el sistema no lo permite, copia las imágenes al experimento.
No edites las imágenes originales después de preparar: si están enlazadas, ambos
nombres apuntan al mismo contenido. Los hashes de imágenes y etiquetas se revisan
antes de entrenar o extraer. Cada copia completa puede necesitar unos 2 GB.

## External labelled evaluation

After predicting the numbered images, compare them with the labelled Excel file in
`data/raw_selected`:

```powershell
python evaluate_external.py experiment_area_filter_0.001
```

The command extracts every configured rotation of each external image and evaluates
every saved YOLO, DINO and fusion RF/SVM candidate. Probabilities are averaged per
original image before calculating metrics. Each model receives its own
`external_evaluation/<candidate>/summary.json` and `external_predictions.csv`.
The root evaluation folder also contains a combined summary and model comparison.
The CSV reports confidence, whether the true species appears in top-k, its position
and its probability. It also reports genus accuracy from the first word of each
scientific name, while species accuracy remains the primary result. Use `--top-k N`,
`--batch N`, `--xlsx PATH`, `--images-dir PATH`
or `--sheet NAME` when needed.

Audit and preparation reports are also saved in `<run_dir>/verification/`.
Each successful `audit-data` or `prepare` run refreshes the three reports there;
reports under `data_audit/` and `dataset/` remain in their original locations.
The root `verification/` folder contains historical construction results only.

### Controlled DINO image transformations

Set `augment.mode` to a list such as `[flip, scale, color]`; `[]` disables all
transformations. A single name (for example `flip`) remains accepted for older
configs. Transformations run in this order: random scale crop, sampled flip,
random color change, CLAHE, grayscale. `augment.flip_types` lists allowed
reflections (`horizontal`, `vertical`, `both`); one is sampled per augmented copy.
Any combination containing `flip`, `scale`, or `color` generates exactly one
additional DINO view per training image; there is no copies parameter. Validation,
internal test and external images receive no random augmentation. The classifier
sees original and augmented DINO vectors, while the YOLO anatomy vector of each
augmented view is reused from its original image. This tests the visual descriptor,
not new YOLO training augmentation.

`equalize` (CLAHE on Lab luminance) and/or `grayscale` are applied to DINO inputs
consistently at extraction and inference,
including validation, internal test and external prediction. YOLO still receives
the original RGB input and is trained as before. Keep `classifier.select_representation:
dino` when isolating the effect of these transformations. Change `run_dir` for
each experiment and run `prepare`, `train-yolo`, `extract`, and
`train-classifiers` again. These settings do not add or remove training photos.
Do not choose the winning setting using the final external test; compare on
validation first and reserve external evaluation for a final check.

`dino.tiles: 1` retains the existing resize and center crop. Values above 1 divide
the complete image into a `tiles` by `tiles` non-overlapping grid. As in the
reference ZIP, each tile's shorter side is resized to `dino.image_size`, then
its center is cropped to `image_size` by `image_size`. DINO encodes the tiles and their descriptors are
averaged into one descriptor per image. The same procedure is used for all splits,
training augmentations and external prediction. Tiling affects only DINO, not YOLO;
start with `tiles: 2` because `tiles: 4` requires 16 DINO passes per rotation and
image. Use a new run directory whenever `dino.tiles` changes.

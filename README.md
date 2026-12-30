# Maderas · Identificación de géneros de madera

El generador compara características anatómicas de YOLO11-seg, descriptores
visuales de DINOv2 y su fusión con Random Forest, SVM y kNN. La aplicación
Whood utiliza el modelo seleccionado para identificar fotografías nuevas.

- [Abrir Whood](#whood) con un modelo ya entrenado.
- [Preparar el entorno](#1-entorno-y-directorio-de-trabajo) y entrenar un modelo con la configuración del TFG.
- [Consultar la metodología](docs/metodologia.md) o las [configuraciones alternativas](docs/variantes.md).

## Whood

[Whood](Whood/) utiliza el modelo DINO-SVM ya entrenado para comparar una
fotografía de la sección transversal de la madera con ocho géneros del catálogo.

### Arranque con el modelo entrenado

Desde la raíz de `maderas_proyecto`, con el entorno del apartado 1 instalado,
ejecuta en PowerShell o CMD lo siguiente.

```powershell
conda activate maderas_limpio
python Whood/app.py
```

Abre [http://localhost:18765](http://localhost:18765) en el ordenador y deja
la terminal abierta mientras uses la aplicación. La primera identificación
puede tardar más porque el servidor carga el modelo. Para detenerlo, pulsa
`Ctrl+C` en la terminal.

**Desde el móvil**, conecta ambos dispositivos a la misma red. En el navegador
del ordenador, pulsa **Abrir en el móvil** y escanea el QR o abre en el móvil
la dirección que aparece junto al código. Si la red aísla los dispositivos,
conecta el ordenador al punto de acceso del móvil y vuelve a abrir el cuadro
para obtener la nueva dirección.

### Identificar una muestra

Sube una imagen JPG, PNG o WebP o pulsa **Hacer una foto** en el móvil.
Elige un perfil y pulsa **Identificar muestra**.

- **Conservador** busca que al menos el 90 % de las identificaciones aceptadas
  sean correctas durante la calibración.
- **Filtro de desconocidos** busca rechazar al menos el 90 % de las imágenes
  de géneros desconocidos simulados durante la calibración.

Ambos perfiles usan el mismo clasificador con distintos umbrales. Los porcentajes
son objetivos de calibración y el rendimiento puede variar en otras colecciones.
Si la primera propuesta queda por debajo del umbral, Whood muestra
**Identificación no concluyente**. En ambos casos se pueden consultar los cinco
géneros con mayor puntuación y cambiar de perfil sin repetir la inferencia.

### Archivos necesarios

La variable `RUN` de [Whood/app.py](Whood/app.py) apunta a
`artifacts/experiment_genus_wide_augment_anacardium_0035/`. Whood lee
`dataset/config_snapshot.json` de esa ejecución. Para cambiar de experimento,
actualiza `RUN` y reinicia el servidor. La ejecución debe haber seleccionado
`dino_svm` para `genus` y tener calibrado el rechazo mediante LOSO y LOGO.

Git excluye los datos y los modelos entrenados. En un clon nuevo, recupera
la carpeta completa de la ejecución, incluidos los pesos de YOLO, el esquema
de características, el clasificador y la calibración. Comprueba que la ruta
`data.species_map` de la configuración guardada apunte al catálogo
`especies.json` en ese equipo y que DINOv2 pueda cargar los pesos originales.
El apartado 3 explica cómo generar una ejecución nueva.

## 1. Entorno y directorio de trabajo

Los ejemplos siguientes son para PowerShell y se ejecutan desde la raíz del proyecto:

```powershell
conda activate maderas_limpio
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
modo `dino`, consulta los [ejemplos sin COCO](docs/variantes.md).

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
- En `evaluate_external.py`, indica el nombre del experimento dentro de `artifacts/`.
  En el apartado 5, asigna ese nombre a la variable `$experimento`.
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


## 4. Vistas de entrenamiento y rechazo

El [YAML de partida](config.yaml) utiliza `wide_augment.preset: legacy` y
`wide_augment.copies: 16`. Después de la partición, cada fotografía de entrenamiento
produce 16 vistas adicionales con variaciones geométricas, de iluminación y de
calidad. Con `classifier.average_training_views: false`, el clasificador recibe
17 filas por fotografía. Todas las vistas de una pieza quedan juntas en cada
pliegue de validación. DINOv2 promedia las 16 teselas de cada vista.

En la ejecución de Whood, `train-classifiers` selecciona DINO-SVM y guarda las
predicciones de calibración en `genus_rejection/`. Para aplicar un perfil a una
imagen con el experimento indicado en el YAML, consulta el apartado 7.

## 5. Probar test_images_EUTR_100 con recortes

En PowerShell, indica el nombre de la carpeta de la ejecución que figura en
`run_dir` del YAML local. Este ejemplo usa la ejecución de Whood.
Ejecuta los pasos siguientes en la misma terminal.

```powershell
$experimento = "experiment_genus_wide_augment_anacardium_0035"
```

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
python evaluate_external.py $experimento `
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
artifacts/<experimento>/external_evaluation_eutr_100_roi/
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
  --experiment $experimento `
  --evaluation external_evaluation_eutr_100_roi
```

Abre la dirección que muestre Streamlit en la terminal. El visualizador muestra
los recortes evaluados y sus rankings guardados, sin volver a extraer vectores
para los resultados nuevos. No necesitas ejecutar antes `predict`.

## 6. Resultados, independencia y reproducibilidad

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
| `classifiers/best.joblib` | Clasificador seleccionado y transformaciones de sus descriptores |
| `genus_rejection/` | Puntuaciones LOSO y LOGO para calcular los umbrales de aceptación |
| `classifiers/test_metrics.json` | Test del candidato seleccionado |
| `classifiers/per_species_report.csv` | Informe disponible en experimentos por especie |
| `classifiers/per_genus_report.csv` | Resultados por género del candidato seleccionado |
| `genus_distance/<metric>/` | Modelo de centroides, metadatos, métricas y predicciones por split |
| `analysis/` | PCA, distancias, similitudes y gráficas de balance |
| `external_evaluation*/` | Resultados de cada condición externa, separados por candidato |

En el caso de estudio, cada código de catálogo identifica una pieza física.
Comprueba las asignaciones en `dataset/manifest.csv` y el candidato elegido en
`classifiers/selection.json`. La validación agrupa las probabilidades de las
fotografías por pieza y compara el F1 macro de los ocho géneros.

Para medir el efecto de los cambios, compara las mismas fotos con/sin recorte
y modelos con/sin aumento. No selecciones parámetros o candidatos mirando el
test externo final. Registra semilla, configuración, originales/vistas y hashes.
Consulta también [docs/metodologia.md](docs/metodologia.md).

`prepare` puede crear enlaces duros en lugar de copias. No edites las fotos
originales después: los enlaces apuntan al mismo contenido. Los hashes se
comprueban antes de entrenar o extraer.

## 7. Predicción individual y pruebas

Para usar los perfiles de Whood, el YAML debe apuntar a la misma ejecución
que `RUN` en la aplicación. Añade `--rejection-mode accuracy90` para el perfil
conservador o `--rejection-mode reject90` para el filtro de desconocidos.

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

## 8. Organización del código

| Módulo | Responsabilidad |
|---|---|
| `common.py` | Configuración, validación, hashes y metadatos |
| `prepare.py` | Limpieza COCO y preparación/recorte de fotos externas |
| `splits.py` | Partición por pieza para género y división por grupos de duplicados para especie |
| `wide_augment.py` | Generación de vistas aumentadas de entrenamiento |
| `rejection_modes.py` | Cálculo de los perfiles Conservador y Filtro de desconocidos |
| `evaluation_categories.py` | Agrupación de resultados por pieza y género conocidos o desconocidos |
| `rejection_analysis.py` | Preparación de la prueba abierta interna y curvas de rechazo |
| `segment.py` | Entrenamiento y comprobación del checkpoint YOLO |
| `features.py` | Descriptores YOLO/DINO, vistas aumentadas y corrección de escala |
| `classify.py` | Escalado, RF/SVM/KNN, selección y centroides de género |
| `analyze.py` | PCA, distancias, similitudes y gráficas |
| `predict.py` | Predicción individual |
| `cli.py` | Comandos de las etapas |
| `evaluate_external.py` | Evaluación con manifiesto o Excel |
| [Whood/app.py](Whood/app.py) | Servidor web, carga del modelo y predicción con ambos perfiles |
| [Whood/index.html](Whood/index.html) | Interfaz de captura, carga de fotografías y consulta de resultados |
| `external_evaluation_app.py` | Visualización de resultados externos guardados |

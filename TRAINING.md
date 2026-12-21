# Entrenar EcoSort AI con segmentacion de residuos

Esta guia prepara un modelo YOLO de **segmentacion de instancias**. Para aprender
el contorno de cada objeto no basta con una caja: cada residuo debe tener un
poligono anotado. Se importaron 551 pares de fotos y etiquetas compatibles de
TACO en `dataset/raw`; puedes complementarlos con fotos propias anotadas, sobre
todo para las clases con pocos ejemplos.

## 1. Clases que espera el proyecto

El orden de clases esta definido tanto en `config.py` como en `data.yaml`. Cada
numero de etiqueta debe respetar exactamente esta tabla:

| ID | Nombre para anotar | Nombre mostrado |
|---:|---|---|
| 0 | `plastic` | Plastico |
| 1 | `metal` | Metal |
| 2 | `glass` | Vidrio |
| 3 | `paper` | Papel |
| 4 | `organic` | Organico |
| 5 | `cardboard` | Carton |
| 6 | `trash` | Basura general |

No cambies un nombre o el orden solamente en `data.yaml`: `train.py` verifica que
coincida con `CLASSES` de `config.py`, y los IDs de las etiquetas tambien dependen
de ese orden.

**Importante sobre los siete contenedores por color:** estas clases no son todavia
la tabla de siete destinos solicitada para la feria. Por ejemplo, pilas y residuos
electronicos no son clases de entrenamiento independientes en la lista actual.
Para que el sistema distinga esos materiales y recomiende esos colores, primero
habria que actualizar conjuntamente la taxonomia, los metadatos, las categorias
manuales y las reglas de contenedores, con sus pruebas. No etiquetes pilas como
`trash` si tu objetivo es identificarlas como peligrosas.

## 2. Donde colocar las fotos y etiquetas

Usa las carpetas que ya existen en el proyecto:

```text
ecosort_ai/
└── dataset/
    ├── raw/
    │   ├── images/       <- fotos originales .jpg, .jpeg, .png o .webp
    │   └── labels/       <- un .txt YOLO por foto
    ├── images/           <- se genera al separar el conjunto
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/           <- se genera junto con images/
        ├── train/
        ├── val/
        └── test/
```

Ejemplo de pareja: `dataset/raw/images/foto001.jpg` y
`dataset/raw/labels/foto001.txt`. El nombre antes de la extension debe ser
identico. No organices las fotos en subcarpetas por categoria: el preparador
recorre los archivos directamente dentro de `images` y `labels`.

Las fotos originales y etiquetas en `dataset/raw` se quedan en tu computadora y
no se incluyen en Git por defecto. No subas imagenes de personas ni fotos que no
tengas permiso de usar.

### Importar un conjunto publico con mascaras (TACO)

El proyecto incluye un importador de TACO, un conjunto publico de residuos con
anotaciones de segmentacion. El importador conserva solo imagenes cuya licencia
esta ausente en los metadatos de TACO (el sitio oficial indica que ese caso usa
CC BY 4.0 por defecto) y cuyas **todas** las instancias anotadas se pueden mapear
sin adivinar a las siete clases del proyecto. Excluye licencias explicitas que no
se han aprobado para este flujo, etiquetas desconocidas y poligonos no
compatibles. Conserva las URL y atribuciones en
`dataset/raw/taco_attribution.csv`.

Fuentes del dataset y sus condiciones: [sitio TACO](https://tacodataset.org/),
[repositorio y anotaciones fijadas](https://github.com/pedropro/TACO/tree/70479ad9adc3da971a8ae75ac97eb1026910eec7/data)
y [articulo TACO](https://arxiv.org/abs/2003.06975). Conserva el manifiesto y
respeta la licencia indicada para cada imagen si reutilizas o redistribuyes los
datos.

Primero revisa cuantos ejemplos aptos hay, sin descargar las fotos:

```powershell
.\venv\Scripts\python.exe scripts\import_taco.py --dry-run
```

Si el resultado te sirve, descarga todas las imagenes compatibles y sus
poligonos:

```powershell
.\venv\Scripts\python.exe scripts\import_taco.py
```

La descarga puede tardar y requiere internet. Si se interrumpe, vuelve a ejecutar
el mismo comando; los pares ya completos no se descargan otra vez. Para probar
solo las primeras tres imagenes:

```powershell
.\venv\Scripts\python.exe scripts\import_taco.py --limit 3
```

TACO no cubre bien todas las clases. En la version fijada por el importador, el
conteo de prueba fue 551 imagenes compatibles: 635 instancias de plastico, 249 de
metal, 38 de vidrio, 83 de papel, **5 de organico**, 54 de carton y 193 de
cigarrillos clasificados como basura general. En particular, cinco ejemplos
organicos no bastan para entrenar esa clase con fiabilidad; agrega y anota fotos
propias de restos de comida y cáscaras. El importador es un punto de partida,
no una garantía de que el modelo reconozca cualquier residuo.

## 3. Toma fotos utiles

1. Fotografia residuos reales que quieres que el modelo reconozca. Usa distintos
   fondos, angulos, distancias, iluminaciones y dispositivos.
2. Incluye variaciones de la misma clase: envases transparentes y opacos,
   aplastados, parcialmente tapados, limpios y sucios, segun el uso previsto.
3. Procura que una clase no tenga muchas mas fotos que las demas. Como objetivo
   inicial se suelen recomendar cientos de ejemplos variados por clase; la
   cantidad necesaria depende de la diversidad y no garantiza precision.
4. No repartas fotos casi identicas, rafagas o copias del mismo objeto entre
   entrenamiento, validacion y prueba.
5. Si una escena no tiene residuos de las clases, puedes crear un `.txt` vacio
   con el mismo nombre que la foto. No dejes sin etiquetar objetos que si sean
   residuos objetivo.

## 4. Anota las siluetas (no cajas)

Puedes usar CVAT o Roboflow, creando un proyecto de **instance segmentation** con
las siete clases y el orden exacto de la tabla anterior. Exporta en formato
**YOLO Segmentation**. Copia imagenes a `dataset/raw/images` y sus `.txt`
correspondientes a `dataset/raw/labels`.

En cada foto, dibuja un poligono ajustado alrededor de cada residuo y selecciona
su clase. Si hay tres residuos, anota tres instancias; no dibujes una sola
mascara alrededor de todos. Revisa a mano que el poligono no incluya la mesa, el
fondo o el objeto vecino.

Cada linea del `.txt` describe una instancia:

```text
id_clase x1 y1 x2 y2 x3 y3 ...
```

- `id_clase` es un entero de `0` a `6` segun la tabla.
- Las coordenadas `x,y` son vertices normalizados entre `0` y `1`, relativas al
  ancho y alto de la imagen.
- Debe haber al menos tres pares de coordenadas distintos por instancia.
- Una caja YOLO de cinco valores (`clase x_centro y_centro ancho alto`) **no sirve
  para entrenar segmentacion**.

Ejemplo esquematico de una mascara rectangular para la clase 0:

```text
0 0.20 0.15 0.80 0.15 0.80 0.90 0.20 0.90
```

Este ejemplo es solo para explicar el formato; en tus etiquetas los puntos deben
seguir el contorno real del residuo.

## 5. Comprueba el conjunto y crea las divisiones

Abre PowerShell en la carpeta del proyecto. Cuando ya tengas **al menos 10 pares
validos** de foto y etiqueta, ejecuta:

```powershell
cd C:\Users\Kenner\Downloads\ecosort_ai
.\venv\Scripts\python.exe scripts\prepare_dataset.py --source dataset\raw --output dataset --seed 42
```

El script reparte aleatoriamente 70% para entrenamiento, 15% para validacion y
el resto para prueba; crea `dataset\split_report.json` con los conteos por clase.
Revisa el reporte y abre algunas imagenes/etiquetas de cada division para
confirmar que ninguna clase importante quedo ausente o casi sin ejemplos.

**Cuidado:** al volver a ejecutarlo, el preparador elimina y vuelve a crear
`dataset\images\train`, `val`, `test` y sus carpetas de etiquetas. No guardes
archivos propios dentro de esas carpetas. El reparto es aleatorio global, no
estratificado por clase; revisa el reporte antes de entrenar.

## 6. Entrena el modelo de segmentacion

En CPU (puede tardar bastante):

```powershell
.\venv\Scripts\python.exe train.py --task segment --data data.yaml --model yolov8n-seg.pt --epochs 100 --imgsz 640 --batch 4 --device cpu
```

Si tienes una GPU NVIDIA con CUDA configurada y disponible para PyTorch, prueba:

```powershell
.\venv\Scripts\python.exe train.py --task segment --data data.yaml --model yolov8n-seg.pt --epochs 100 --imgsz 640 --batch 8 --device 0
```

Si la GPU se queda sin memoria, reduce `--batch` (por ejemplo a `4` o `2`). Si el
modelo base no esta en cache, Ultralytics puede necesitar internet para
descargarlo. El entrenador comprueba que las carpetas `train` y `val` tengan
pares imagen/etiqueta y que sus etiquetas contengan poligonos validos.

Al finalizar, el proyecto:

- evalua el mejor peso sobre `val`;
- guarda el peso de segmentacion en `models\best_seg.pt`;
- intenta exportar una version NCNN para dispositivos compatibles;
- escribe las metricas en `training_log.txt`.

El exportado NCNN puede fallar sin impedir que se guarde el `.pt`; revisa el
mensaje del comando. No borres `runs\ecosort-segment` hasta confirmar que tienes
el peso final y sus resultados.

## 7. Evalua antes de usarlo

El entrenamiento valida con `val`; para medir el conjunto independiente `test`
sin volver a entrenar, ejecuta:

```powershell
.\venv\Scripts\python.exe -c "from ultralytics import YOLO; m=YOLO('models/best_seg.pt'); r=m.val(data='data.yaml', split='test', device='cpu'); print('Box mAP50-95:', r.box.map, 'Mask mAP50-95:', r.seg.map)"
```

Revisa tambien las predicciones visuales en fotos que no estaban en el
entrenamiento. Los valores de confianza y mAP no garantizan que el modelo acierte
en todos los residuos ni que identifique la composicion de un material ambiguo.
Si confunde clases, mejora las anotaciones y agrega ejemplos variados de esos
casos; luego vuelve a preparar el conjunto y entrenar.

## 8. Comprueba la app

EcoSort busca el peso propio en `models\best_seg.pt`. Si no esta, algunas vistas
pueden recurrir a un modelo general, que no ha aprendido tus residuos.

Para iniciar la aplicacion normal:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Para iniciar la camara en vivo:

```powershell
.\venv\Scripts\python.exe -m streamlit run app_video.py
```

Para la Feria usa `iniciar_feria.bat` como indica `GUIA_FERIA.md`; el QR movil
requiere el enlace HTTPS del tunel para acceder a la camara del telefono.

# Donde poner el dataset

Coloca las fotos originales directamente en `raw/images/` y una etiqueta de
segmentacion YOLO con el mismo nombre base en `raw/labels/`:

```text
dataset/
└── raw/
    ├── images/
    │   ├── botella_001.jpg
    │   └── lata_001.jpg
    └── labels/
        ├── botella_001.txt
        └── lata_001.txt
```

Anota cada residuo con un poligono (YOLO Segmentation), no con una caja. Las
clases y sus IDs son: `0=plastic`, `1=metal`, `2=glass`, `3=paper`,
`4=organic`, `5=cardboard`, `6=trash`. No cambies el orden sin actualizar
tambien `config.py`, `data.yaml` y las etiquetas. Cada linea contiene el ID de
clase y al menos tres pares de coordenadas normalizadas entre 0 y 1.

Despues de reunir al menos 10 parejas validas, desde la raiz del proyecto ejecuta:

```powershell
.\venv\Scripts\python.exe scripts\prepare_dataset.py --source dataset\raw --output dataset --seed 42
```

El comando crea `images/` y `labels/` con las divisiones `train`, `val` y
`test`. Vuelve a crear esas carpetas en cada ejecucion; no guardes ahi archivos
que quieras conservar. Consulta el paso a paso completo en `TRAINING.md`.

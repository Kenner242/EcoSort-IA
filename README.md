# ♻️ EcoSort AI

Sistema de clasificación de residuos sólidos mediante cámara con **YOLOv8**, un sistema gamificado de **Eco-Puntos** persistido en SQLite, un dashboard en **Streamlit** y control opcional de contenedores con servomotores en **Raspberry Pi**.

## Características
- Detección de residuos (plástico, papel/cartón, vidrio, metal, orgánico, electrónicos y peligrosos).
- Segmentación de instancias YOLO: contornos individuales cuando se carga un peso de tarea `segment`.
- Informe JSON con confianza, coordenadas aproximadas, recomendaciones y advertencias de calidad.
- Eco-Puntos solo si la confianza ≥ 0.7; insignias por nivel.
- Prevención de duplicados con hash perceptual (`imagehash.phash`).
- Participación móvil por QR, apodo con PIN y ranking en vivo separado por feria.
- Dashboard con cámara, subida de imágenes y leaderboard (Plotly).
- Entrenamiento con exportación automática a NCNN para Raspberry Pi.

## Instalación en PC
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
> `app.py` puede usar `yolov8n.pt` (COCO) como **modelo demo** cuando no hay pesos personalizados: reconoce objetos comunes mapeados a categorías aproximadas, no materiales con fiabilidad experta. Para resultados del proyecto entrena y evalúa tus propios pesos (ver `TRAINING.md`).
> `app_video.py` prioriza `models/best_seg.pt`; sin pesos personalizados intenta `yolov8n-seg.pt` (puede requerir descarga inicial). Un modelo `best.pt` de detección no contiene máscaras; consulta `TRAINING.md` para entrenar segmentación con polígonos.

## Instalación en Raspberry Pi
```bash
bash install_raspi.sh
# copia el modelo exportado a models/best_ncnn_model/
sudo systemctl start ecosort
```

## Ejecución
```bash
streamlit run app.py                  # dashboard
python -m streamlit run app_video.py   # cámara inteligente, resultados y método
python raspi_controller.py            # controlador (en PC usa GPIO simulado)
```

### Participación de feria con QR

La pestaña **Participación QR** genera un enlace y código para teléfonos. Configura
la dirección que realmente pueden abrir los visitantes antes de imprimirlo:

```powershell
$env:ECOSORT_PUBLIC_URL = "https://tu-dominio-publico"
$env:ECOSORT_EVENT_ID = "feria-ciencias-2026"
$env:ECOSORT_EVENT_NAME = "Feria de Ciencias 2026"
.\venv\Scripts\python.exe -m streamlit run app.py
```

En una red local, inicia el servidor con
`--server.address 0.0.0.0` y pega en la pestaña QR la IP del equipo, por ejemplo
`http://192.168.1.20:8501`. El equipo y los teléfonos deben estar en la misma
red y el firewall debe permitir la conexión. La cámara del teléfono requiere
HTTPS; en HTTP se puede participar subiendo una foto.

El QR abre directamente el portal móvil. Cada visitante crea un apodo con PIN
(6–8 dígitos), puede clasificar una foto y consulta sus puntos y el ranking de ese evento; el
ranking se actualiza cada cinco segundos. Los puntajes de feria se guardan por
`ECOSORT_EVENT_ID` en la misma base SQLite, aparte del total histórico. Usa
apodos, no datos personales. Si omites `ECOSORT_EVENT_ID`, el evento activo se
llama `feria-ecosort`. Ejecuta una sola instancia de la app con una base de datos
persistente para que todos los teléfonos compartan el mismo ranking.

En Windows, desde la carpeta del proyecto, también puedes ejecutar:
```powershell
.\venv\Scripts\python.exe -m streamlit run app_video.py
```
Para priorizar la fluidez de la cámara, usa `480×360` y el perfil `Segmentación rápida` (entrada de 320 px). El perfil `Segmentación detallada` conserva más detalle para residuos pequeños o lejanos, a costa de velocidad.

## Entrenamiento
```bash
python train.py --data data.yaml --epochs 100 --device 0
# Segmentación: requiere etiquetas YOLO poligonales; guarda models/best_seg.pt
python train.py --task segment --data data.yaml --model yolov8n-seg.pt --epochs 100 --device 0
```

## Pruebas
```bash
pytest -v
```

## Estructura
```
ecosort_ai/
├── requirements.txt     dependencias
├── config.py            rutas, puntos, umbrales, clases, insignias
├── detector.py          WasteDetector (YOLOv8)
├── gamification.py      EcoPointsManager (SQLite)
├── app.py               dashboard Streamlit
├── train.py             entrenamiento + exportación NCNN
├── raspi_controller.py  servos GPIO 17/18/27 + bucle de cámara
├── test_detector.py     pruebas pytest
├── install_raspi.sh     instalador para Raspberry Pi + systemd
├── TRAINING.md          guía de entrenamiento
└── README.md
```

## Contenedores (servos)
| GPIO | Contenedor | Clases |
|------|------------|--------|
| 17 | Reciclables | plastic, metal, glass |
| 18 | Papel/cartón | paper, cardboard |
| 27 | Orgánico/otros | organic, trash |

## Guías adicionales
- `GUIA_VSCODE.md`: cómo abrir, instalar y ejecutar en VS Code.
- `PLAN_CIENTIFICO.md`: plan paso a paso (datos, experimentos, evaluación, despliegue).
- `scripts/prepare_dataset.py` y `scripts/evaluate.py`: split reproducible y evaluación por clase.

## Modos de detección (todo en español)
`DETECTION_MODE = "auto"` en `config.py` elige el mejor modelo disponible:
1. **Entrenado** (`models/best.pt`): el más preciso para residuos.
2. **YOLO-World**: reconoce ~43 residuos y objetos sin entrenar. Requiere `pip install -r requirements-openvocab.txt` (necesita Git).
3. **General (COCO)**: 80 objetos comunes; se usa si lo anterior no está disponible.
La app muestra arriba qué modo está activo.

## Etiquetas y estabilidad en video

`config.py` es la fuente central de metadatos de clases. El modo YOLO-World usa
un vocabulario controlado de residuos; las detecciones COCO que no son residuos
se ocultan de la vista por defecto. La casilla **Mostrar objetos que no son
residuo** permite verlas en gris, sin incluirlas en la decisión del contenedor.
La inferencia usa NMS sin distinción de clase y aplica el mayor entre el umbral
general y el umbral configurado para la clase.

En video, `video_stream.py` asigna IDs mediante IoU y conserva las últimas siete
detecciones de cada objeto. Una etiqueta se muestra solo cuando reúne al menos
tres votos, una confianza media de `0.55` y el `60 %` del peso de los votos.
Estos valores y los umbrales de IoU están en `config.py`. Si falta consenso, la
caja y la máscara actuales aparecen en gris como **Sin clasificar**. La máscara
se asocia a la detección actual del mismo ID. Solo etiquetas estables pueden
alimentar la decisión; el estabilizador también requiere el mismo ID y etiqueta.
Ante incertidumbre relevante, el panel indica **Revisar**.

Con los pesos COCO de demostración, objetos potencialmente desechables como una
botella, una taza o un libro se etiquetan en gris como **“[objeto] · sin
clasificar”**. Se muestran para que la detección sea visible, pero no se infiere
su material ni se recomienda un contenedor.

La vista principal conserva el fotograma vivo mientras la inferencia corre en
segundo plano; superpone las últimas máscaras, sus cajas rectangulares y las
etiquetas españolas con confianza en escala `0.00–1.00`, y las descarta si
quedan obsoletas. Por tanto, el video no se congela esperando al modelo, pero
las etiquetas no pueden aparecer hasta completar la primera inferencia.

En la barra lateral se muestra el modo activo. Los modelos COCO y YOLO-World
presentan el aviso: “Modelo general sin entrenamiento propio: las etiquetas
pueden fallar”. La estabilización reduce cambios entre fotogramas, pero no
corrige una predicción que el modelo clasifique incorrectamente de forma
consistente; para medir o mejorar esa exactitud se necesita un conjunto de
prueba representativo y, cuando corresponda, entrenamiento propio. La
segmentación personalizada requiere imágenes etiquetadas con polígonos YOLO
para train y val; las cajas delimitadoras no bastan para entrenar máscaras.

### Evaluar etiquetas

Organiza el conjunto de prueba con una carpeta por clase:

```text
dataset/prueba/
├── control_remoto/
│   └── imagen-001.jpg
└── teléfono celular/
    └── imagen-001.jpg
```

Ejecuta `scripts/evaluate.py` indicando los pesos que quieras evaluar:

```powershell
python scripts/evaluate.py --model models/best.pt
```

El evaluador compara la clase de la carpeta con la detección de mayor confianza
de cada imagen y guarda exactitud por clase, matriz de confusión y confusiones
frecuentes en `reports/` como CSV, JSON e imagen PNG. Es una evaluación por
imagen; no calcula IoU ni métricas de localización. Si `dataset/prueba` no existe
o no contiene imágenes, avisa y no calcula ni muestra métricas. La validación
Ultralytics anterior sigue disponible con `--data data.yaml`.

### Comprobar en Windows

Desde la carpeta del proyecto, ejecuta:

```powershell
python -m pytest -v
python -m streamlit run app_video.py
python scripts/evaluate.py --model models/best.pt
```

## Impacto ambiental y economía circular
- `impact.py` y la pestaña "Impacto ambiental" de la app estiman kg, tasa de desviación y CO2e (valores orientativos, ver supuestos).
- `ECONOMIA_CIRCULAR.md`: ruta de valorización, indicadores, diseño del piloto y alianzas.

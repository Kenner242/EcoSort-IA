"""
config.py - Configuración central de EcoSort AI.

Define rutas, sistema de puntos, umbrales, catálogo de objetos en español
(nombre + categoría de residuo) e insignias. Todos los módulos importan de aquí.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------
# Rutas (todas relativas a la carpeta del proyecto)
# ---------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "best.pt"                    # modelo entrenado en residuos (PyTorch)
SEGMENTATION_MODEL_PATH = MODELS_DIR / "best_seg.pt"  # modelo entrenado con máscaras YOLO
NCNN_MODEL_PATH = MODELS_DIR / "best_ncnn_model"       # modelo exportado para Raspberry Pi
DB_PATH = Path(os.environ.get("ECOSORT_DB_PATH", str(BASE_DIR / "ecosort.db")))
PUBLIC_APP_URL = os.environ.get("ECOSORT_PUBLIC_URL", "").strip()
FAIR_EVENT_ID = os.environ.get("ECOSORT_EVENT_ID", "").strip() or "feria-ecosort"
FAIR_EVENT_NAME = os.environ.get("ECOSORT_EVENT_NAME", "").strip() or "Feria EcoSort"
FERIA_DB_PATH = BASE_DIR / "reports" / "feria.db"
GUARDAR_FOTOS = os.environ.get("ECOSORT_GUARDAR_FOTOS", "").strip().lower() in {
    "1", "true", "sí", "si", "yes",
}
FERIA_COOLDOWN_SECONDS = 20
FERIA_DUPLICATE_MINUTES = 10
FERIA_MAX_POINTS_PER_USER = 3000
FERIA_PHASH_MAX_DISTANCE = 4
DATASET_PATH = BASE_DIR / "dataset"
DATA_YAML_PATH = BASE_DIR / "data.yaml"
RUNS_DIR = BASE_DIR / "runs"

# ---------------------------------------------------------------
# Modo de detección
#   "auto"  : usa models/best.pt si existe; si no, intenta YOLO-World
#             (vocabulario abierto: reconoce muchos residuos sin entrenar);
#             si eso falla, usa el modelo general COCO (80 objetos).
#   "world" : fuerza YOLO-World.   "coco": fuerza el modelo general.
# ---------------------------------------------------------------
DETECTION_MODE = "auto"
WORLD_MODEL = "yolov8s-worldv2.pt"   # se descarga solo la primera vez (~25 MB)
FALLBACK_MODEL = "yolov8s.pt"        # modelo general COCO (se descarga solo)
SEGMENTATION_FALLBACK_MODEL = "yolov8n-seg.pt"  # segmentación COCO para demostración
FALLBACK_FAST_MODEL = "yolov8n.pt"                 # detección ligera para máximo FPS

# (confianza mínima para mostrar, confianza mínima para dar puntos) según el modo.
# YOLO-World entrega confianzas más bajas, por eso sus umbrales son menores.
MODE_THRESHOLDS = {
    "trained": (0.50, 0.70),
    "segment": (0.35, 0.60),
    "world": (0.20, 0.35),
    "coco": (0.40, 0.60),
}

# Umbrales adicionales para clases con confusiones visuales frecuentes.
# Siempre se aplica el mayor entre este valor y el umbral general seleccionado.
CLASS_CONFIDENCE_THRESHOLDS = {
    "plastic bottle": 0.55,
    "glass bottle": 0.60,
    "broken glass": 0.65,
    "plastic cup": 0.55,
    "paper cup": 0.55,
    "remote": 0.55,
    "cell phone": 0.65,
    "battery": 0.60,
}

# Clases COCO que pueden corresponder a un artículo desechado, pero no permiten
# inferir por sí solas si es residuo ni su material.
POTENTIAL_WASTE_CLASSES = frozenset({
    "bottle",
    "cup",
    "wine glass",
    "book",
    "toothbrush",
})

TRACK_HISTORY_SIZE = 7
TRACK_MIN_LABEL_VOTES = 3
TRACK_MIN_LABEL_CONFIDENCE = 0.55
TRACK_MIN_VOTE_SHARE = 0.60
TRACK_IOU_THRESHOLD = 0.25
TRACK_MAX_MISSED_FRAMES = 5

# ---------------------------------------------------------------
# Sistema de puntos (Eco-Puntos por tipo de residuo)
# ---------------------------------------------------------------
POINTS_SYSTEM = {
    "plastic": 150,
    "metal": 200,
    "glass": 120,
    "paper": 100,
    "organic": 80,
    "cardboard": 100,
    "trash": 5,
}

# Umbrales para el modelo entrenado (valores por defecto)
CONFIDENCE_THRESHOLD = 0.5   # confianza mínima para reportar una detección
POINTS_THRESHOLD = 0.7       # confianza mínima para otorgar puntos
BIN_OPEN_THRESHOLD = 0.75    # confianza mínima para abrir un contenedor (Raspberry Pi)

# Clases del modelo entrenado (deben coincidir con 'names' de data.yaml)
CLASSES = ["plastic", "metal", "glass", "paper", "organic", "cardboard", "trash"]

# ---------------------------------------------------------------
# Nombres en español de las categorías (claves internas en inglés)
# ---------------------------------------------------------------
CLASS_NAMES_ES = {
    "plastic": "Plástico",
    "metal": "Metal",
    "glass": "Vidrio",
    "paper": "Papel",
    "organic": "Orgánico",
    "cardboard": "Cartón",
    "trash": "Basura general",
    "electronic": "Residuo electrónico (punto limpio)",
    "hazardous": "Peligroso",
    "none": "Sin clasificar",
}

# Si tu dataset está etiquetado en español, estas etiquetas se convierten a las claves internas.
SPANISH_ALIASES = {
    "plastico": "plastic", "plástico": "plastic",
    "metal": "metal",
    "vidrio": "glass",
    "papel": "paper",
    "organico": "organic", "orgánico": "organic", "organica": "organic", "orgánica": "organic",
    "carton": "cardboard", "cartón": "cardboard",
    "basura": "trash",
}
# ---------------------------------------------------------------
# Catálogo de objetos: etiqueta en inglés -> (nombre en español, categoría)
# 1) Los 80 objetos del modelo COCO
# ---------------------------------------------------------------
_OBJECT_CATALOG_SOURCE = {
    # Personas, vehículos y entorno (no son residuos)
    "person": ("persona", "none"), "bicycle": ("bicicleta", "none"), "car": ("auto", "none"),
    "motorcycle": ("motocicleta", "none"), "airplane": ("avión", "none"), "bus": ("autobús", "none"),
    "train": ("tren", "none"), "truck": ("camión", "none"), "boat": ("bote", "none"),
    "traffic light": ("semáforo", "none"), "fire hydrant": ("grifo de incendio", "none"),
    "stop sign": ("señal de pare", "none"), "parking meter": ("parquímetro", "none"),
    "bench": ("banca", "none"),
    # Animales
    "bird": ("pájaro", "none"), "cat": ("gato", "none"), "dog": ("perro", "none"),
    "horse": ("caballo", "none"), "sheep": ("oveja", "none"), "cow": ("vaca", "none"),
    "elephant": ("elefante", "none"), "bear": ("oso", "none"), "zebra": ("cebra", "none"),
    "giraffe": ("jirafa", "none"),
    # Accesorios y deportes
    "backpack": ("mochila", "none"), "umbrella": ("paraguas", "none"), "handbag": ("cartera", "none"),
    "tie": ("corbata", "none"), "suitcase": ("maleta", "none"), "frisbee": ("disco volador", "none"),
    "skis": ("esquís", "none"), "snowboard": ("tabla de nieve", "none"), "sports ball": ("pelota", "none"),
    "kite": ("volantín", "none"), "baseball bat": ("bate de béisbol", "none"),
    "baseball glove": ("guante de béisbol", "none"), "skateboard": ("skate", "none"),
    "surfboard": ("tabla de surf", "none"), "tennis racket": ("raqueta de tenis", "none"),
    # Cocina y comida
    "bottle": ("botella", "none"), "wine glass": ("copa", "none"),
    "cup": ("vaso o taza", "none"), "fork": ("tenedor", "none"), "knife": ("cuchillo", "none"),
    "spoon": ("cuchara", "none"), "bowl": ("bol", "none"),
    "banana": ("plátano", "none"), "apple": ("manzana", "none"), "sandwich": ("sándwich", "none"),
    "orange": ("naranja", "none"), "broccoli": ("brócoli", "none"), "carrot": ("zanahoria", "none"),
    "hot dog": ("completo", "none"), "pizza": ("pizza", "none"),
    "donut": ("dona", "none"), "cake": ("torta", "none"),
    # Hogar y muebles (no son residuos de este contenedor)
    "chair": ("silla", "none"), "couch": ("sofá", "none"), "potted plant": ("planta en maceta", "none"),
    "bed": ("cama", "none"), "dining table": ("mesa", "none"), "toilet": ("inodoro", "none"),
    "microwave": ("microondas", "none"), "oven": ("horno", "none"), "toaster": ("tostador", "none"),
    "sink": ("lavaplatos", "none"), "refrigerator": ("refrigerador", "none"),
    "clock": ("reloj", "none"), "vase": ("florero", "none"), "teddy bear": ("peluche", "none"),
    # Electrónicos (requieren punto limpio)
    "tv": ("televisor", "electronic"), "laptop": ("computador portátil", "electronic"),
    "mouse": ("mouse de computador", "electronic"), "remote": ("control remoto", "electronic"),
    "keyboard": ("teclado", "electronic"), "cell phone": ("teléfono celular", "electronic"),
    "hair drier": ("secador de pelo", "electronic"),
    # Otros
    "book": ("libro", "none"), "scissors": ("tijeras", "none"),
    "toothbrush": ("cepillo de dientes", "none"),
}

# 2) Vocabulario controlado de residuos para YOLO-World:
#    (prompt en inglés, etiqueta en español, categoría)
WORLD_ITEMS = [
    # Plástico
    ("plastic bottle", "botella de plástico", "plastic"),
    ("shampoo bottle", "envase de shampoo", "plastic"),
    ("plastic container", "envase plástico", "plastic"),
    ("plastic bag", "bolsa plástica", "plastic"),
    ("plastic cup", "vaso plástico", "plastic"),
    ("plastic wrapper", "envoltorio plástico", "plastic"),
    ("drinking straw", "bombilla (pajita)", "plastic"),
    # Metal
    ("aluminum can", "lata de aluminio", "metal"),
    ("soda can", "lata de bebida", "metal"),
    ("tin can", "lata de conserva", "metal"),
    ("aerosol can", "aerosol", "metal"),
    ("aluminum foil", "papel aluminio", "metal"),
    # Vidrio
    ("glass bottle", "botella de vidrio", "glass"),
    ("glass jar", "frasco de vidrio", "glass"),
    ("broken glass", "vidrio roto", "glass"),
    # Papel y cartón
    ("newspaper", "periódico", "paper"),
    ("paper sheet", "hoja de papel", "paper"),
    ("paper bag", "bolsa de papel", "paper"),
    ("paper cup", "vaso de papel", "paper"),
    ("magazine", "revista", "paper"),
    ("cardboard box", "caja de cartón", "cardboard"),
    ("milk carton", "envase de cartón (leche o jugo)", "cardboard"),
    ("egg carton", "cartón de huevos", "cardboard"),
    # Orgánico
    ("banana peel", "cáscara de plátano", "organic"),
    ("apple core", "corazón de manzana", "organic"),
    ("food scraps", "restos de comida", "organic"),
    ("egg shell", "cáscara de huevo", "organic"),
    # Basura general
    ("styrofoam", "plumavit (poliestireno)", "trash"),
    ("cigarette butt", "colilla de cigarro", "trash"),
    ("diaper", "pañal", "trash"),
    # Residuos peligrosos
    ("battery", "pila o batería", "hazardous"),
    # Electrónicos
    ("light bulb", "ampolleta", "electronic"),
    ("headphones", "audífonos", "electronic"),
    ("cell phone", "teléfono celular", "electronic"),
    ("laptop", "computador portátil", "electronic"),
]
WORLD_VOCAB = [item[0] for item in WORLD_ITEMS]
for _en, _es, _cat in WORLD_ITEMS:
    _OBJECT_CATALOG_SOURCE[_en] = (_es, _cat)

# ---------------------------------------------------------------
# Catálogo central de clases
# ---------------------------------------------------------------
WASTE_CATEGORIES = frozenset(POINTS_SYSTEM) | {"electronic", "hazardous"}

CLASS_METADATA = {
    class_name: {
        "label_es": label_es,
        "category": category,
        "category_es": CLASS_NAMES_ES[category],
        "is_waste": category in WASTE_CATEGORIES,
    }
    for class_name, (label_es, category) in _OBJECT_CATALOG_SOURCE.items()
}
for _class_name in CLASSES:
    CLASS_METADATA.setdefault(
        _class_name,
        {
            "label_es": CLASS_NAMES_ES[_class_name],
            "category": _class_name,
            "category_es": CLASS_NAMES_ES[_class_name],
            "is_waste": True,
        },
    )
for _category in ("electronic", "hazardous", "none"):
    CLASS_METADATA.setdefault(
        _category,
        {
            "label_es": CLASS_NAMES_ES[_category],
            "category": _category,
            "category_es": CLASS_NAMES_ES[_category],
            "is_waste": _category in WASTE_CATEGORIES,
        },
    )

# Compatibilidad con integraciones que usaban el catálogo anterior de pares.
OBJECT_CATALOG = {
    class_name: (metadata["label_es"], metadata["category"])
    for class_name, metadata in CLASS_METADATA.items()
}
del _OBJECT_CATALOG_SOURCE

# CLASS_ALIASES conserva el nombre histórico, pero comparte el mapa canónico.
CLASS_ALIASES = SPANISH_ALIASES


def resolve_class_metadata(label):
    """Resuelve una clase del modelo o alias y devuelve sus metadatos canónicos."""
    key = str(label).strip().lower()
    if key in SPANISH_ALIASES:
        key = SPANISH_ALIASES[key]
    return CLASS_METADATA.get(key, CLASS_METADATA["none"]).copy()


def resolve_label(label):
    """Compatibilidad: devuelve (etiqueta española, categoría interna)."""
    metadata = resolve_class_metadata(label)
    return metadata["label_es"], metadata["category"]


def display_name(class_name):
    """Nombre en español de una categoría interna ('plastic' -> 'Plástico') o de una etiqueta."""
    key = str(class_name).strip().lower()
    return resolve_class_metadata(key)["label_es"]

# ---------------------------------------------------------------
# Insignias: nombre -> puntos mínimos necesarios
# ---------------------------------------------------------------
BADGES = {
    "Reciclador Novato": 100,
    "Eco-Héroe": 1000,
    "Guardián del Planeta": 5000,
}

# Ventana (horas) en la que una misma imagen cuenta como duplicada
DUPLICATE_WINDOW_HOURS = 24


if __name__ == "__main__":
    print("Objetos en el catálogo:", len(OBJECT_CATALOG))
    print("Vocabulario YOLO-World:", len(WORLD_VOCAB), "términos")
    for test in ("bottle", "plastic bottle", "remote", "vidrio", "algo raro"):
        print(f"{test!r:>18} ->", resolve_label(test))

"""Panel de EcoSort AI para detección continua de residuos con Streamlit."""

import csv
import html
import io
import time
from collections import Counter
from pathlib import Path

import streamlit as st

from config import (
    MODEL_PATH,
    SEGMENTATION_FALLBACK_MODEL,
    SEGMENTATION_MODEL_PATH,
    resolve_class_metadata,
)
from detectar_camara import REPORTS, Stabilizer, decision_text, log_row
from video_stream import (
    CameraReader,
    DetectionWorker,
    DetectorLoader,
    compose_live_preview,
    encode_preview,
)


st.set_page_config(
    layout="wide",
    page_title="EcoSort AI | Visión inteligente",
    page_icon="♻️",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1500px; padding-top: 1.4rem; }
    [data-testid="stSidebar"] { border-right: 1px solid rgba(120,140,130,.18); }
    .hero {
        padding: 1.5rem 1.7rem; border-radius: 20px; margin-bottom: 1.2rem;
        background: linear-gradient(115deg, #123d32 0%, #176b50 62%, #32a477 100%);
        color: #fff;
    }
    .hero h1 { font-size: 2rem; margin: 0 0 .35rem 0; color: white; }
    .hero p { opacity: .9; margin: 0; font-size: 1rem; }
    .eyebrow {
        text-transform: uppercase; letter-spacing: .14em; font-size: .72rem;
        font-weight: 700; opacity: .8; margin-bottom: .35rem;
    }
    .metric-card {
        border: 1px solid rgba(120,140,130,.25); border-radius: 16px;
        padding: 1rem 1.15rem; min-height: 105px;
        background: rgba(120,140,130,.06);
    }
    .metric-label { font-size: .78rem; opacity: .72; text-transform: uppercase; }
    .metric-value { font-size: 1.7rem; font-weight: 700; margin-top: .25rem; }
    .status-card {
        border: 1px solid rgba(120,140,130,.25); border-left: 5px solid #35a878;
        border-radius: 14px; padding: 1.15rem 1.25rem;
        background: rgba(120,140,130,.06); min-height: 130px;
    }
    .status-card.review { border-left-color: #e3a32f; }
    .status-card .eyebrow { color: #4a8f70; opacity: 1; }
    .status-card h3 { margin: .15rem 0 .35rem 0; }
    .muted { opacity: .72; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_detector(segment=False):
    from detector import WasteDetector

    mode = "segment" if segment else "fast"
    return WasteDetector(str(MODEL_PATH), mode=mode, segment=segment)


SESSION_DEFAULTS = {
    "video_reader": None,
    "video_worker": None,
    "video_detector_loader": None,
    "video_detector": None,
    "video_model_error": None,
    "video_camera_signature": None,
    "video_worker_signature": None,
    "video_stabilizer": None,
    "video_confirmados": [],
    "video_last_version": 0,
    "video_last_snapshot": None,
    "video_last_detection": None,
    "video_last_text": "",
    "video_last_log_error": None,
    "video_last_completed_at": None,
    "video_inference_fps": 0.0,
    "video_camera_missing_since": None,
    "video_last_submitted_at": 0.0,
    "video_preview_key": None,
    "video_preview_bytes": None,
    "video_model_profile": None,
}
for key, default in SESSION_DEFAULTS.items():
    if isinstance(default, list):
        default = default.copy()
    st.session_state.setdefault(key, default)


def stop_camera():
    """Detiene los hilos activos y libera el dispositivo de captura."""
    reader = st.session_state.get("video_reader")
    worker = st.session_state.get("video_worker")
    if reader is not None:
        reader.stop()
    if worker is not None:
        worker.stop()
    st.session_state["video_reader"] = None
    st.session_state["video_worker"] = None
    st.session_state["video_detector_loader"] = None
    st.session_state["video_detector"] = None
    st.session_state["video_model_error"] = None
    st.session_state["video_camera_signature"] = None
    st.session_state["video_worker_signature"] = None
    st.session_state["video_stabilizer"] = None
    st.session_state["video_last_version"] = 0
    st.session_state["video_last_snapshot"] = None
    st.session_state["video_last_detection"] = None
    st.session_state["video_last_text"] = ""
    st.session_state["video_last_log_error"] = None
    st.session_state["video_last_completed_at"] = None
    st.session_state["video_inference_fps"] = 0.0
    st.session_state["video_camera_missing_since"] = None
    st.session_state["video_last_submitted_at"] = 0.0
    st.session_state["video_preview_key"] = None
    st.session_state["video_preview_bytes"] = None
    st.session_state["video_model_profile"] = None


def get_preview_bytes(frame, key):
    """Codifica una sola vez cada fotograma antes de enviarlo al navegador."""
    if st.session_state["video_preview_key"] != key:
        st.session_state["video_preview_bytes"] = encode_preview(
            frame,
            max_width=480,
            quality=60,
        )
        st.session_state["video_preview_key"] = key
    return st.session_state["video_preview_bytes"]


def render_hero(title, subtitle, eyebrow="ECOSORT AI · VISIÓN ARTIFICIAL"):
    st.markdown(
        f"""
        <section class="hero">
            <div class="eyebrow">{html.escape(eyebrow)}</div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_metric(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(str(label))}</div>
            <div class="metric-value">{html.escape(str(value))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status(kind, heading, title, detail):
    status_class = "review" if kind == "review" else ""
    st.markdown(
        f"""
        <div class="status-card {status_class}">
            <div class="eyebrow">{html.escape(str(heading))}</div>
            <h3>{html.escape(str(title))}</h3>
            <div>{html.escape(str(detail))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_sidebar(detector, segment_enabled=False):
    st.sidebar.subheader("Modo del modelo")
    if detector is None or detector.model is None:
        error = st.session_state.get("video_model_error")
        if error:
            st.sidebar.error(f"No se pudo cargar el modelo: {error}")
        else:
            st.sidebar.caption("Cargando modelo...")
        return

    mode_labels = {
        "trained": "Entrenado",
        "world": "Vocabulario abierto (YOLO-World)",
        "segment": "COCO (segmentación general)",
        "coco": "COCO (detección general)",
        "fast": "COCO (rápido)",
    }
    st.sidebar.caption(f"Modo activo: {mode_labels.get(detector.mode, 'Sin modelo')}")
    if detector.mode in {"world", "segment", "coco", "fast"}:
        st.sidebar.warning(
            "Modelo general sin entrenamiento propio: las etiquetas pueden fallar"
        )
    if (
        segment_enabled
        and Path(detector.model_source or "").name == SEGMENTATION_FALLBACK_MODEL
    ):
        st.sidebar.info(
            "YOLO-World no genera máscaras. Se usa segmentación COCO; "
            "las clases disponibles son las de COCO, no categorías de residuos entrenadas."
        )


def get_report_rows():
    report_path = REPORTS / "detecciones.csv"
    if not report_path.exists():
        return []
    with report_path.open("r", newline="", encoding="utf-8") as report_file:
        return list(csv.DictReader(report_file))[-500:]


def render_results():
    rows = st.session_state["video_confirmados"]
    categories = Counter(row["Categoría"] for row in rows)
    confidence_values = []
    for row in rows:
        try:
            confidence_values.append(float(row["Confianza"].rstrip("%")))
        except (TypeError, ValueError):
            continue
    average_confidence = (
        f"{sum(confidence_values) / len(confidence_values):.1f}%"
        if confidence_values else "—"
    )

    total_column, types_column, confidence_column = st.columns(3)
    with total_column:
        render_metric("Confirmaciones de esta sesión", len(rows))
    with types_column:
        render_metric("Categorías observadas", len(categories))
    with confidence_column:
        render_metric("Confianza media", average_confidence)

    chart_column, list_column = st.columns([1, 1], gap="large")
    with chart_column:
        st.subheader("Distribución por categoría")
        if categories:
            st.bar_chart(
                [{"Categoría": category, "Detecciones": count}
                 for category, count in sorted(categories.items())],
                x="Categoría",
                y="Detecciones",
                color="#24966b",
            )
        else:
            st.info("Aún no hay detecciones confirmadas en esta sesión.")

    with list_column:
        st.subheader("Actividad reciente")
        if rows:
            st.dataframe(
                list(reversed(rows)),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.caption("Las detecciones confirmadas aparecerán aquí.")

    export_column, note_column = st.columns([1, 3])
    with export_column:
        if rows:
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            st.download_button(
                "Descargar sesión CSV",
                data=output.getvalue(),
                file_name="ecosort_sesion.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with note_column:
        st.caption(
            "La confianza representa la puntuación del modelo, no sustituye "
            "una evaluación de precisión con imágenes etiquetadas."
        )

    st.subheader("Historial guardado")
    try:
        report_rows = get_report_rows()
    except OSError as exc:
        st.warning(f"No se pudo leer el historial CSV: {exc}")
    else:
        if report_rows:
            st.dataframe(
                list(reversed(report_rows)),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.caption("Todavía no existe un historial guardado.")


st.sidebar.markdown("## ♻️ EcoSort AI")
st.sidebar.caption("Clasificación inteligente de residuos sólidos")
section = st.sidebar.radio(
    "Navegación",
    ["Inicio", "Cámara inteligente", "Resultados", "Método y alcance"],
    label_visibility="collapsed",
    index=1,
)
st.sidebar.divider()
st.sidebar.caption("Sistema de apoyo experimental · no sustituye la separación local.")

if section != "Cámara inteligente":
    if st.session_state.get("video_running", False):
        st.session_state["video_running"] = False
    stop_camera()

if section == "Inicio":
    render_hero(
        "Clasificación inteligente de residuos",
        "Una interfaz de demostración para explorar detección visual, "
        "confirmación temporal y recomendaciones de separación.",
    )
    st.markdown("### Panel de proyecto")
    total = len(st.session_state["video_confirmados"])
    categories = Counter(
        row["Categoría"] for row in st.session_state["video_confirmados"]
    )
    metrics = st.columns(3)
    with metrics[0]:
        render_metric("Residuos confirmados", total)
    with metrics[1]:
        render_metric("Categorías observadas", len(categories))
    with metrics[2]:
        render_metric("Estado", "Listo para iniciar")

    st.markdown("### Recorrido de demostración")
    first, second, third = st.columns(3, gap="medium")
    with first:
        st.markdown("**01 · Captura**")
        st.write("Inicia la cámara y coloca un residuo visible frente al lente.")
    with second:
        st.markdown("**02 · Análisis**")
        st.write("El detector propone etiquetas y cajas; la estabilización reduce cambios fugaces.")
    with third:
        st.markdown("**03 · Recomendación**")
        st.write("Consulta el destino sugerido y exporta el registro de la sesión.")
    st.info(
        "Para una demostración más fluida, usa la resolución 480×360 y el "
        "perfil Rápido. Activa Segmentación de instancias para mostrar máscaras; "
        "los objetos pequeños pueden requerir el perfil Detallado."
    )
    st.stop()

if section == "Resultados":
    render_hero(
        "Resultados y actividad",
        "Resumen de las confirmaciones de esta sesión y del historial CSV.",
        "ECOSORT AI · INFORME DE SESIÓN",
    )
    render_results()
    st.stop()

if section == "Método y alcance":
    render_hero(
        "Método y alcance del prototipo",
        "Flujo de visión artificial con inferencia asíncrona y revisión "
        "responsable de los resultados.",
        "ECOSORT AI · NOTAS PARA EXPOSICIÓN",
    )
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Flujo del sistema")
        st.markdown(
            """
            1. La cámara mantiene disponible el fotograma más reciente.
            2. Un trabajador procesa un fotograma pendiente, sin bloquear la interfaz.
            3. YOLO predice etiquetas, puntuaciones y, con un peso de segmentación,
               el contorno de cada instancia.
            4. La estabilización temporal confirma una categoría persistente.
            5. El sistema propone una recomendación y registra el evento.
            """
        )
        st.subheader("Controles de rendimiento")
        st.markdown(
            "- **Ancho de análisis:** reduce cómputo; objetos pequeños pueden perderse.\n"
            "- **Confianza mínima:** un umbral más alto suele reducir falsos positivos, "
            "pero también puede omitir residuos.\n"
            "- **Confirmación temporal:** evita confirmar una detección fugaz.\n"
            "- **Segmentación:** requiere un modelo YOLO con tarea `segment`; un modelo "
            "de detección solo produce cajas."
        )
    with right:
        st.subheader("Limitaciones que deben explicarse")
        st.warning(
            "La confianza del modelo no equivale a exactitud. La calidad real "
            "debe medirse con un conjunto de prueba etiquetado y separado del "
            "entrenamiento."
        )
        st.markdown(
            """
            - El modelo general puede confundir envases de materiales distintos.
            - Iluminación, oclusión, distancia y fondos afectan la detección.
            - La disposición final depende de las reglas locales de reciclaje.
            - No se certifica una precisión experta sin evaluación experimental.
            """
        )
        if SEGMENTATION_MODEL_PATH.exists():
            st.success(
                f"Peso personalizado de segmentación disponible: "
                f"`{SEGMENTATION_MODEL_PATH.name}`"
            )
        elif MODEL_PATH.exists():
            st.info(
                f"Se encontró `{MODEL_PATH.name}`. Si es un peso de detección, "
                "producirá cajas; para máscaras, añade `models/best_seg.pt`."
            )
        else:
            st.info(
                "No hay pesos personalizados. En modo automático se intenta "
                "`yolov8n-seg.pt` para una demostración; puede requerir conexión "
                "inicial a internet."
            )
        st.markdown(
            "Para entrenar máscaras propias, anota polígonos y consulta "
            "`TRAINING.md`; las etiquetas YOLO de cajas no contienen máscaras."
        )
    st.stop()


render_hero(
    "Cámara inteligente",
    "Captura continua con inferencia independiente para mantener la interfaz "
    "receptiva.",
    "ECOSORT AI · DETECCIÓN EN TIEMPO REAL",
)

st.sidebar.header("📷 Captura")
camera_index = st.sidebar.number_input(
    "Dispositivo de cámara", min_value=0, max_value=5, value=0, step=1
)
resolution_label = st.sidebar.selectbox(
    "Resolución de captura",
    ["480×360 · máximo FPS", "640×480 · equilibrada", "1280×720", "1920×1080"],
    index=0,
)
resolutions = {
    "480×360 · máximo FPS": (480, 360),
    "640×480 · equilibrada": (640, 480),
    "1280×720": (1280, 720),
    "1920×1080": (1920, 1080),
}
camera_width, camera_height = resolutions[resolution_label]

st.sidebar.header("⚙️ Inferencia")
performance_profile = st.sidebar.selectbox(
    "Perfil de velocidad",
    [
        "Rápido",
        "Detallado",
        "Máximo FPS · cajas",
    ],
    index=0,
    help=(
        "El perfil cambia el tamaño de entrada y el máximo de detecciones. "
        "La máscara se controla por separado."
    ),
)
profile_settings = {
    "Rápido": (256, 5),
    "Detallado": (416, 10),
    "Máximo FPS · cajas": (320, 12),
}
analysis_width, max_detections = profile_settings[performance_profile]
st.sidebar.caption(
    f"Entrada YOLO: {analysis_width} px · máximo {max_detections} objetos"
)
segment_instances = st.sidebar.checkbox(
    "Segmentación de instancias",
    value=True,
    key="video_segment_instances",
    help=(
        "Dibuja máscaras semitransparentes de cada instancia. Si se usa el "
        "modelo general, las clases son COCO; no equivale a un modelo entrenado "
        "específicamente con residuos."
    ),
)
confidence = st.sidebar.slider(
    "Confianza mínima",
    min_value=0.40,
    max_value=0.85,
    value=0.40,
    step=0.05,
    help="Auméntala para filtrar predicciones débiles; ajusta con pruebas de validación.",
)
show_non_waste = st.sidebar.checkbox(
    "Mostrar objetos que no son residuo",
    value=False,
    help=(
        "Los mostrará en gris, sin incluirlos en la detección ni en la decisión "
        "del contenedor."
    ),
)
confirm_frames = st.sidebar.slider(
    "Inferencias para confirmar",
    min_value=2,
    max_value=8,
    value=3,
)
running = st.sidebar.toggle("Iniciar cámara", value=True, key="video_running")
st.sidebar.caption(
    "Al abrir esta vista, la cámara del equipo que ejecuta Streamlit se inicia "
    "automáticamente. Windows puede requerir acceso a la cámara."
)

if not running:
    stop_camera()
    render_status(
        "normal",
        "Estado del dispositivo",
        "Cámara apagada",
        "Activa el interruptor de la barra lateral para comenzar.",
    )
    st.caption("La sesión y el historial de resultados se conservan al apagar la cámara.")
    st.stop()

camera_signature = (
    int(camera_index),
    camera_width,
    camera_height,
)
if st.session_state["video_camera_signature"] != camera_signature:
    stop_camera()
    reader = CameraReader(int(camera_index), camera_width, camera_height)
    try:
        reader.start()
    except Exception as exc:
        reader.stop()
        render_status("review", "Error de inicio", "Cámara detenida", str(exc))
        st.stop()

    st.session_state["video_reader"] = reader
    st.session_state["video_camera_signature"] = camera_signature
    st.session_state["video_stabilizer"] = Stabilizer(confirm_frames)
    st.session_state["video_last_version"] = 0
    st.session_state["video_last_snapshot"] = None
    st.session_state["video_last_detection"] = None
    st.session_state["video_last_text"] = ""
    st.session_state["video_last_log_error"] = None
    st.session_state["video_last_completed_at"] = None
    st.session_state["video_inference_fps"] = 0.0
    st.session_state["video_camera_missing_since"] = None
    st.session_state["video_last_submitted_at"] = 0.0
    st.session_state["video_preview_key"] = None
    st.session_state["video_preview_bytes"] = None
elif st.session_state["video_stabilizer"].confirm_frames != confirm_frames:
    st.session_state["video_stabilizer"] = Stabilizer(confirm_frames)
    st.session_state["video_last_detection"] = None
    st.session_state["video_last_text"] = ""

if (
    st.session_state["video_detector_loader"] is None
    or st.session_state["video_model_profile"]
    != (performance_profile, segment_instances)
):
    old_worker = st.session_state["video_worker"]
    if old_worker is not None:
        old_worker.stop()
        st.session_state["video_worker"] = None
        st.session_state["video_worker_signature"] = None
    st.session_state["video_model_profile"] = (
        performance_profile,
        segment_instances,
    )
    st.session_state["video_model_error"] = None
    st.session_state["video_detector"] = None
    st.session_state["video_detector_loader"] = DetectorLoader(
        lambda: load_detector(segment_instances)
    ).start()


def ensure_detection_worker():
    loader = st.session_state["video_detector_loader"]
    detector, done, error = loader.latest()
    if not done:
        return None, None
    if error is not None:
        st.session_state["video_model_error"] = error
        return None, None
    if detector is None or detector.model is None:
        st.session_state["video_model_error"] = "No se pudo cargar ningún modelo."
        return None, detector

    st.session_state["video_model_error"] = None
    st.session_state["video_detector"] = detector
    worker_signature = (
        analysis_width,
        float(confidence),
        int(max_detections),
        show_non_waste,
        segment_instances,
    )
    if st.session_state["video_worker_signature"] != worker_signature:
        old_worker = st.session_state["video_worker"]
        if old_worker is not None:
            old_worker.stop()
        st.session_state["video_worker"] = DetectionWorker(
            detector,
            int(analysis_width),
            confidence=float(confidence),
            max_detections=int(max_detections),
            warmup=True,
            show_non_waste=show_non_waste,
            show_segmentation=segment_instances,
        ).start()
        st.session_state["video_worker_signature"] = worker_signature
        st.session_state["video_last_version"] = 0
        st.session_state["video_last_snapshot"] = None
        st.session_state["video_last_completed_at"] = None
        st.session_state["video_last_submitted_at"] = 0.0
        st.session_state["video_stabilizer"] = Stabilizer(confirm_frames)
        st.session_state["video_last_detection"] = None
        st.session_state["video_last_text"] = ""
    return st.session_state["video_worker"], detector


@st.fragment(run_every=0.06)
def render_live_video():
    reader = st.session_state["video_reader"]
    worker, detector = ensure_detection_worker()
    render_model_sidebar(detector, segment_instances)
    stabilizer = st.session_state["video_stabilizer"]

    camera_ok, frame, captured_at = reader.read(max_age=0.75)
    if camera_ok and frame is not None:
        submitted_at = st.session_state["video_last_submitted_at"]
        if worker is not None and captured_at > submitted_at:
            worker.submit(frame, captured_at)
            st.session_state["video_last_submitted_at"] = captured_at
        st.session_state["video_camera_missing_since"] = None
    elif st.session_state["video_camera_missing_since"] is None:
        st.session_state["video_camera_missing_since"] = time.monotonic()

    if worker is None:
        snapshot, version, error = None, 0, None
    else:
        snapshot, version, error = worker.latest()
    if error is not None:
        st.error(f"Error durante la inferencia: {error}")

    if (
        snapshot is not None
        and error is None
        and version != st.session_state["video_last_version"]
    ):
        st.session_state["video_last_version"] = version
        previous_completed = st.session_state["video_last_completed_at"]
        if previous_completed is not None:
            elapsed = snapshot.completed_at - previous_completed
            if elapsed > 0:
                st.session_state["video_inference_fps"] = 1.0 / elapsed
        st.session_state["video_last_completed_at"] = snapshot.completed_at
        st.session_state["video_last_snapshot"] = snapshot

        confirmed = stabilizer.update(snapshot.best)
        if confirmed is not None:
            text = decision_text(confirmed)
            st.session_state["video_last_detection"] = confirmed
            st.session_state["video_last_text"] = text
            try:
                log_row(REPORTS / "detecciones.csv", confirmed, text)
                st.session_state["video_last_log_error"] = None
            except OSError as exc:
                st.session_state["video_last_log_error"] = str(exc)

            st.session_state["video_confirmados"].append({
                "Hora": time.strftime("%H:%M:%S"),
                "Objeto": confirmed["label_es"],
                "Categoría": confirmed["category_es"],
                "Confianza": f"{confirmed['confidence']:.0%}",
                "Decisión": text,
            })
            st.session_state["video_confirmados"] = (
                st.session_state["video_confirmados"][-500:]
            )

    video_column, info_column = st.columns([2.2, 1], gap="large")
    with video_column:
        if camera_ok and frame is not None:
            detections_are_fresh = (
                snapshot is not None
                and time.monotonic() - snapshot.captured_at <= 0.75
            )
            preview_frame = frame
            if detections_are_fresh:
                preview_frame = compose_live_preview(
                    frame,
                    snapshot.detections,
                    show_non_waste=show_non_waste,
                    show_segmentation=segment_instances,
                )
            preview_bytes = get_preview_bytes(
                preview_frame,
                ("live-overlay", captured_at, version),
            )
            st.image(preview_bytes, use_container_width=True)
            if not detections_are_fresh:
                status = "Video en vivo · esperando la primera detección · "
            elif segment_instances and detector is not None and detector.supports_segmentation:
                status = "Video en vivo · máscaras y etiquetas del análisis más reciente · "
            elif segment_instances:
                status = "Video en vivo · el modelo no ofrece máscaras · "
            else:
                status = "Video en vivo · cajas y etiquetas · "
            st.caption(
                status
                + (
                    f"inferencia: {st.session_state['video_inference_fps']:.1f} FPS"
                    if worker is not None
                    else "cargando modelo en segundo plano"
                )
            )
        elif snapshot is not None:
            preview_bytes = get_preview_bytes(
                snapshot.annotated,
                ("analysis", version),
            )
            st.image(preview_bytes, use_container_width=True, caption="Último fotograma analizado.")
        else:
            missing_since = st.session_state["video_camera_missing_since"]
            missing_for = 0.0 if missing_since is None else time.monotonic() - missing_since
            if reader.error:
                st.error(f"No se pudo iniciar la cámara: {reader.error}")
            elif reader.opening:
                st.info("Abriendo la cámara; la interfaz permanece disponible...")
            elif not reader.opened:
                st.info("Esperando que la cámara se abra...")
            else:
                st.info("Cámara abierta; esperando el primer fotograma...")
            if missing_for > 5 and not reader.opening:
                st.warning("No llegan fotogramas. Revisa el dispositivo y sus permisos.")

    with info_column:
        best = None if snapshot is None else snapshot.best
        last_detection = st.session_state["video_last_detection"]
        uncertain = None
        if snapshot is not None:
            uncertain_detections = [
                detection
                for detection in snapshot.detections
                if (
                    detection.get("is_waste_candidate", False)
                    and (
                        not detection.get("label_stable", False)
                        or detection.get("category") == "none"
                    )
                )
            ]
            if uncertain_detections:
                uncertain = max(
                    uncertain_detections,
                    key=lambda detection: detection["confidence"],
                )
        if uncertain is not None and (
            best is None or uncertain["confidence"] >= best["confidence"]
        ):
            render_status(
                "review",
                "Revisar clasificación",
                "Sin clasificar",
                (
                    f"ID {uncertain['track_id']} · El objeto detectado no permite "
                    "confirmar si es residuo ni su material."
                    if uncertain.get("label_stable")
                    else f"ID {uncertain['track_id']} · No hay acuerdo suficiente "
                    "entre las últimas detecciones."
                ),
            )
        elif stabilizer.confirmed and last_detection is not None:
            kind = "normal" if st.session_state["video_last_text"].startswith("Depositar") else "review"
            render_status(
                kind,
                "Detección confirmada",
                last_detection["label_es"],
                f"{last_detection['category_es']} · "
                f"{last_detection['confidence']:.0%} · "
                f"{st.session_state['video_last_text']}",
            )
        elif stabilizer.analyzing and best is not None:
            render_status(
                "review",
                "Estabilizando detección",
                best["label_es"],
                f"{best['category_es']} · {best['confidence']:.0%}. "
                "Mantén el objeto visible.",
            )
        else:
            render_status(
                "normal",
                "Sistema activo",
                "Esperando un residuo",
                "Usa buena iluminación y evita cubrir el objeto.",
            )

        st.metric("Confianza mínima", f"{confidence:.0%}")
        st.metric("Ancho de análisis", f"{analysis_width} px")
        if detector is not None and detector.model is not None:
            st.metric(
                "Tarea del modelo",
                "Segmentación" if segment_instances and detector.supports_segmentation
                else "Detección (cajas)",
            )
            st.caption(f"Modelo activo: {detector.mode_description}")
            if segment_instances and not detector.supports_segmentation:
                st.info(
                    "Este peso genera cajas, no máscaras. Comprueba que se haya "
                    "cargado `models/best_seg.pt` o el modelo general de segmentación."
                )
        elif st.session_state["video_model_error"]:
            st.error(
                "No se pudo cargar el modelo: "
                f"{st.session_state['video_model_error']}"
            )
        else:
            st.info("La cámara ya está activa; el modelo se está cargando en segundo plano.")
        if st.session_state["video_last_log_error"]:
            st.warning(
                "Detección confirmada, pero falló el registro CSV: "
                f"{st.session_state['video_last_log_error']}"
            )

@st.fragment(run_every=1.0)
def render_detection_details():
    """Actualiza tablas con menor frecuencia para no frenar la vista previa."""
    snapshot = st.session_state["video_last_snapshot"]
    if snapshot is not None and snapshot.detections:
        st.subheader("Objetos detectados en el último análisis")
        st.dataframe(
            [
                _detection_details_row(item)
                for item in snapshot.detections
            ],
            hide_index=True,
            use_container_width=True,
        )

    rows = st.session_state["video_confirmados"]
    st.subheader("Confirmaciones de esta sesión")
    if rows:
        st.dataframe(
            list(reversed(rows[-10:])),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("Los residuos confirmados aparecerán aquí y en la sección Resultados.")


def _detection_details_row(item):
    """Construye la fila visible usando las etiquetas canónicas del modelo."""
    metadata = resolve_class_metadata(
        item.get("label_en", item.get("class_name", ""))
    )
    return {
        "ID": item.get("track_id", "—"),
        "Objeto": item.get("label_es", metadata["label_es"]),
        "Categoría": metadata["category_es"],
        "Confianza": f"{item['confidence']:.0%}",
        "Residuo": (
            "Sí" if item.get("is_waste", metadata["is_waste"])
            else "Revisar · posible residuo"
            if item.get("is_waste_candidate", False)
            else "No confirmado"
        ),
        "Instancia": (
            "Máscara disponible" if item.get("segmentation") else "Sin máscara"
        ),
        "Caja [x1, y1, x2, y2]": [round(value) for value in item["bbox"]],
    }


render_live_video()
render_detection_details()

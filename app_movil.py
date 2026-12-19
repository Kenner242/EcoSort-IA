"""Experiencia móvil privada de EcoSort Feria."""

import re
import threading
import unicodedata
from datetime import datetime
from pathlib import Path

import streamlit as st

from config import (
    FERIA_DB_PATH,
    FERIA_DUPLICATE_MINUTES,
    FERIA_MAX_POINTS_PER_USER,
    GUARDAR_FOTOS,
    POINTS_SYSTEM,
    SEGMENTATION_MODEL_PATH,
)
from eco_db import (
    apodo_disponible,
    hash_reciente,
    inicializar_db,
    puntos_usuario,
    puesto_usuario,
    registrar_usuario,
    segundos_para_confirmar,
    sumar_evento,
)
from feria_vision import (
    PHOTO_CATEGORIES,
    anotar_candidatos_segmentados,
    cargar_detector_segmentacion,
    detecciones_para_mostrar,
    preparar_foto,
    recomendar_deteccion,
    recomendacion_manual,
)

_INFERENCE_LOCK = threading.Lock()
_OFFENSIVE_WORDS = {
    "puta", "puto", "mierda", "pendejo", "pendeja", "idiota",
    "maricon", "maricón", "conchetumare", "weon", "huevon",
}

st.set_page_config(
    page_title="EcoSort Feria",
    page_icon="♻️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 700px; padding: 1.2rem 1rem 3rem; }
    .hero {
        padding: 1.25rem; border-radius: 20px; color: white;
        background: linear-gradient(120deg, #123d32, #19845e);
        margin-bottom: 1rem;
    }
    .hero h1 { color: white; margin: 0; font-size: 2rem; }
    .hero p { margin: .45rem 0 0; font-size: 1.05rem; }
    div.stButton > button {
        min-height: 3.2rem; width: 100%; font-size: 1.05rem;
        border-radius: 14px; font-weight: 650;
    }
    [data-testid="stCameraInput"] { width: 100%; }
    </style>
    """,
    unsafe_allow_html=True,
)

inicializar_db(FERIA_DB_PATH)
st.session_state.setdefault("feria_apodo", None)
st.session_state.setdefault("feria_foto_hash", None)
st.session_state.setdefault("feria_analisis_hash", None)
st.session_state.setdefault("feria_analisis", None)
st.session_state.setdefault("feria_categoria_manual", None)
st.session_state.setdefault("feria_confirmado_hash", None)
st.session_state.setdefault("feria_error_modelo", None)
st.session_state.setdefault("feria_imagen_anotada", None)
st.session_state.setdefault("feria_modelo_descripcion", None)
st.session_state.setdefault("feria_modelo_propio", False)
st.session_state.setdefault("feria_detecciones", [])


@st.cache_resource(show_spinner="Cargando el detector...")
def cargar_detector():
    return cargar_detector_segmentacion()


def apodo_valido(apodo):
    value = str(apodo).strip()
    if not 3 <= len(value) <= 16:
        return False
    if not re.fullmatch(r"[\w áéíóúüñÁÉÍÓÚÜÑ-]+", value, flags=re.UNICODE):
        return False
    normalized = unicodedata.normalize("NFKD", value.casefold())
    normalized = "".join(
        character for character in normalized
        if not unicodedata.combining(character)
    )
    words = set(re.findall(r"[a-z0-9]+", normalized))
    return not words.intersection(
        unicodedata.normalize("NFKD", word.casefold())
        .encode("ascii", "ignore")
        .decode("ascii")
        for word in _OFFENSIVE_WORDS
    )


def solicitud_https(headers):
    forwarded = str(headers.get("X-Forwarded-Proto", "")).lower()
    cloudflare_visitor = str(headers.get("CF-Visitor", "")).lower()
    host = str(headers.get("Host", "")).split(":", 1)[0].lower()
    return (
        forwarded == "https"
        or '"scheme":"https"' in cloudflare_visitor.replace(" ", "")
        or host in {"localhost", "127.0.0.1", "::1"}
    )


def guardar_foto_si_activado(image, photo_hash):
    if not GUARDAR_FOTOS:
        return None
    destination = Path(__file__).resolve().parent / "reports" / "feria_fotos"
    destination.mkdir(parents=True, exist_ok=True)
    filename = f"{photo_hash}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    path = destination / filename
    image.save(path, format="JPEG", quality=90, optimize=True)
    return path


@st.fragment(run_every=1)
def render_confirmation(apodo, photo_hash, recommendation, is_duplicate):
    category = recommendation["category"]
    points = int(POINTS_SYSTEM.get(category, 0))
    st.markdown(f"### 4 · Deposita y confirma · **{points} puntos**")
    remaining = segundos_para_confirmar(apodo, FERIA_DB_PATH)
    photo_already_confirmed = (
        st.session_state["feria_confirmado_hash"] == photo_hash
    )
    if remaining:
        st.caption(f"Espera {remaining} s antes de confirmar otro evento.")
    if photo_already_confirmed:
        st.success("Este residuo ya fue confirmado en esta sesión.")

    if st.button(
        "✅ Ya lo deposité · Confirmar",
        key="confirmar_evento",
        type="primary",
        use_container_width=True,
        disabled=is_duplicate or remaining > 0 or photo_already_confirmed,
    ):
        try:
            event_id = sumar_evento(
                apodo=apodo,
                categoria=category,
                contenedor=recommendation["container"],
                puntos=points,
                hash_foto=photo_hash,
                db_path=FERIA_DB_PATH,
            )
            st.session_state["feria_confirmado_hash"] = photo_hash
            st.session_state["feria_ultimo_evento_id"] = event_id
            try:
                saved_path = guardar_foto_si_activado(
                    st.session_state["feria_photo_for_save"],
                    photo_hash,
                )
            except OSError as exc:
                st.warning(f"El evento se registró, pero no se pudo guardar la foto: {exc}")
                saved_path = None
            st.success(f"¡Confirmación registrada! Sumaste {points} Eco-Puntos.")
            if recommendation["manual"]:
                st.caption("Registro elegido por el usuario; no verificado por un sensor.")
            if saved_path is not None:
                st.caption("La foto quedó guardada localmente por configuración del equipo.")
            st.metric("Tus puntos en la feria", puntos_usuario(apodo, FERIA_DB_PATH))
            position = puesto_usuario(apodo, FERIA_DB_PATH)
            st.metric(
                "Tu posición actual",
                f"#{position}" if position is not None else "Aún sin puesto",
            )
        except ValueError as exc:
            st.error(str(exc))


st.markdown(
    """
    <section class="hero">
      <h1>♻️ EcoSort Feria</h1>
      <p>Fotografía un residuo, revisa su destino y confirma cuando lo deposites.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

if st.session_state["feria_apodo"] is None:
    st.subheader("Elige tu apodo")
    st.caption("Usa un apodo de 3 a 16 caracteres. No escribas tu nombre real ni datos personales.")
    with st.form("registro_apodo", clear_on_submit=False):
        alias_input = st.text_input(
            "Apodo",
            max_chars=16,
            placeholder="Ejemplo: EcoAmigo7",
        )
        register = st.form_submit_button("Entrar a la feria", use_container_width=True)
    if register:
        alias_input = alias_input.strip()
        if not apodo_valido(alias_input):
            st.error("Ese apodo no es válido. Usa 3–16 letras, números, espacios o guiones.")
        elif not apodo_disponible(alias_input, FERIA_DB_PATH):
            st.error("Ese apodo ya está ocupado. Prueba otro.")
        else:
            try:
                registrar_usuario(alias_input, FERIA_DB_PATH)
                st.session_state["feria_apodo"] = alias_input
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    st.stop()

apodo = st.session_state["feria_apodo"]
header_col, exit_col = st.columns([4, 1])
with header_col:
    st.subheader(f"¡Hola, {apodo}!")
with exit_col:
    if st.button("Salir", key="salir_feria"):
        st.session_state["feria_apodo"] = None
        st.session_state["feria_foto_hash"] = None
        st.session_state["feria_analisis_hash"] = None
        st.session_state["feria_analisis"] = None
        st.session_state["feria_categoria_manual"] = None
        st.rerun()

try:
    request_headers = st.context.headers
except (AttributeError, RuntimeError):
    request_headers = {}
if not solicitud_https(request_headers):
    st.warning(
        "Abre esta página con el enlace https del QR y acepta el permiso de "
        "cámara del navegador. La cámara no puede abrirse sin autorización; "
        "los navegadores de celular bloquean el acceso por HTTP local."
    )

st.info(
    "Tus Eco-Puntos se otorgan por confirmación. No hay un sensor que verifique "
    "físicamente el depósito."
)
if GUARDAR_FOTOS:
    st.warning(
        "Aviso de privacidad: el equipo tiene activada la opción GUARDAR_FOTOS. "
        "Las fotos confirmadas se guardarán localmente en reports/feria_fotos."
    )
else:
    st.caption("Privacidad: las fotos se analizan en memoria y no se guardan por defecto.")

st.markdown("### 1 · Fotografía el residuo")
st.caption(
    "Al abrir esta página la cámara no puede iniciarse en silencio: toca el "
    "control de captura y acepta el permiso del navegador si lo solicita. "
    "La máscara y su etiqueta se mostrarán sobre la foto después de capturarla."
)
camera_file = st.camera_input("Toma una foto", key="feria_camera")
if camera_file is None:
    st.caption("Permite el acceso a la cámara y centra un residuo en la imagen.")
    st.stop()

try:
    photo, image_bgr, photo_hash = preparar_foto(camera_file.getvalue())
except (OSError, ValueError) as exc:
    st.error(f"No se pudo leer la foto: {exc}")
    st.stop()

if st.session_state["feria_foto_hash"] != photo_hash:
    st.session_state["feria_foto_hash"] = photo_hash
    st.session_state["feria_analisis_hash"] = None
    st.session_state["feria_analisis"] = None
    st.session_state["feria_categoria_manual"] = None
    st.session_state["feria_confirmado_hash"] = None
    st.session_state["feria_imagen_anotada"] = None
    st.session_state["feria_modelo_descripcion"] = None
    st.session_state["feria_modelo_propio"] = False
    st.session_state["feria_detecciones"] = []
st.session_state["feria_photo_for_save"] = photo

is_duplicate = hash_reciente(
    photo_hash,
    FERIA_DUPLICATE_MINUTES,
    FERIA_DB_PATH,
)
if is_duplicate:
    st.error(
        f"Esta foto ya se registró en los últimos {FERIA_DUPLICATE_MINUTES} minutos. "
        "Toma una nueva foto del residuo."
    )

if st.session_state["feria_analisis_hash"] != photo_hash:
    try:
        with st.spinner("Analizando la imagen..."):
            detector = cargar_detector()
            with _INFERENCE_LOCK:
                detections = detector.detect(image_bgr)
            st.session_state["feria_detecciones"] = detecciones_para_mostrar(detections)
            st.session_state["feria_imagen_anotada"] = anotar_candidatos_segmentados(
                image_bgr,
                detections,
            )
            st.session_state["feria_modelo_descripcion"] = detector.mode_description
            st.session_state["feria_modelo_propio"] = (
                detector.model_source is not None
                and Path(detector.model_source).resolve()
                == SEGMENTATION_MODEL_PATH.resolve()
            )
        st.session_state["feria_analisis"] = recomendar_deteccion(detections)
        st.session_state["feria_analisis_hash"] = photo_hash
        st.session_state["feria_error_modelo"] = None
    except Exception as exc:
        st.session_state["feria_analisis"] = None
        st.session_state["feria_analisis_hash"] = photo_hash
        st.session_state["feria_error_modelo"] = str(exc)
        st.error(f"No se pudo analizar la foto: {exc}")

recommendation = st.session_state["feria_analisis"]
st.markdown("### 2 · Compara la foto y la segmentación")
original_column, segmented_column = st.columns(2)
with original_column:
    st.image(
        camera_file.getvalue(),
        caption="Imagen original",
        use_container_width=True,
    )
with segmented_column:
    annotated_image = st.session_state["feria_imagen_anotada"]
    if annotated_image is not None:
        st.image(
            annotated_image,
            channels="BGR",
            use_container_width=True,
            caption="Imagen analizada · máscaras y etiquetas de instancias",
        )
    elif st.session_state["feria_error_modelo"]:
        st.info("La imagen segmentada no está disponible porque falló el modelo.")
    else:
        st.info("Preparando la vista segmentada…")

visible_detections = st.session_state["feria_detecciones"]
if visible_detections:
    st.markdown("#### Instancias encontradas")
    st.dataframe(
        [
            {
                "Objeto": detection["label_es"],
                "Categoría": (
                    detection["category_es"]
                    if detection.get("is_waste", False)
                    else "Sin clasificar"
                ),
                "Confianza": f"{float(detection['confidence']):.0%}",
                "Máscara": (
                    "Segmentada"
                    if detection.get("polygon") or detection.get("segmentation")
                    else "No disponible"
                ),
            }
            for detection in visible_detections
        ],
        hide_index=True,
        use_container_width=True,
    )
else:
    st.caption("No se detectaron instancias candidatas a residuo en esta foto.")

if st.session_state["feria_error_modelo"]:
    st.warning(
        "No se pudo cargar la segmentación. Puedes elegir manualmente la "
        "categoría; esa selección no es una detección de IA."
    )
    st.error(st.session_state["feria_error_modelo"])
elif recommendation is not None:
    st.markdown("### 3 · Clasificación y recomendación")
    st.caption(f"Modelo: {st.session_state['feria_modelo_descripcion']}")
    if not st.session_state["feria_modelo_propio"]:
        st.warning(
            "Se usa un modelo general de segmentación, no entrenado específicamente "
            "con tus residuos. Puede producir máscaras, pero no garantiza una "
            "clasificación correcta del material."
        )
    st.success(f"Residuo: **{recommendation['label']}**")
    st.metric("Confianza del modelo", f"{recommendation['confidence']:.0%}")
    st.markdown(f"## Contenedor: {recommendation['container']}")
    st.write(recommendation["rationale"])
else:
    st.warning(
        "No se confirmó un residuo con confianza suficiente. Elige la categoría "
        "que mejor describa el objeto."
    )

if recommendation is None:
    st.markdown("### Categoría")
    for row_start in range(0, len(PHOTO_CATEGORIES), 2):
        columns = st.columns(2)
        for column, (category, label) in zip(
            columns,
            PHOTO_CATEGORIES[row_start:row_start + 2],
        ):
            with column:
                if st.button(
                    label,
                    key=f"categoria_{category}",
                    use_container_width=True,
                ):
                    st.session_state["feria_categoria_manual"] = category
    selected_category = st.session_state["feria_categoria_manual"]
    if selected_category is not None:
        recommendation = recomendacion_manual(selected_category)
        st.info(
            f"Elegido por el usuario: **{recommendation['label']}** → "
            f"**{recommendation['container']}**"
        )

if recommendation is not None:
    render_confirmation(apodo, photo_hash, recommendation, is_duplicate)

if st.session_state.get("feria_confirmado_hash") == photo_hash:
    st.markdown("### Tu resultado")
    st.metric("Eco-Puntos acumulados", puntos_usuario(apodo, FERIA_DB_PATH))
    position = puesto_usuario(apodo, FERIA_DB_PATH)
    st.metric("Puesto en la feria", f"#{position}" if position else "—")

st.divider()
st.caption(
    f"Tope por apodo: {FERIA_MAX_POINTS_PER_USER} puntos. "
    f"Las recomendaciones son orientativas y dependen del modelo y de las reglas locales."
)

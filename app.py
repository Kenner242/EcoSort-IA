"""
app.py - Dashboard Streamlit de EcoSort AI (interfaz en español).

Permite capturar o subir una imagen, identificar objetos y residuos,
otorgar Eco-Puntos (evitando duplicados con phash) y ver el ranking.

Ejecutar con:  streamlit run app.py

ADVERTENCIA sobre la cámara:
 - En LOCAL (localhost) st.camera_input funciona directamente en el navegador.
 - En CLOUD (Streamlit Cloud, servidores remotos) el navegador SOLO permite la
   cámara si la página se sirve por HTTPS; la cámara es la del cliente, no la del
   servidor. Para usar una cámara conectada al servidor (p. ej. Raspberry Pi)
   utiliza raspi_controller.py, no esta app.

Si ves el error "removeChild" en pantalla, desactiva el traductor automático del
navegador para localhost: no es un fallo del programa.
"""

import html
import sqlite3

import cv2
import imagehash
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from config import (
    BADGES,
    DB_PATH,
    FAIR_EVENT_ID,
    FAIR_EVENT_NAME,
    MODEL_PATH,
    POINTS_SYSTEM,
    PUBLIC_APP_URL,
    display_name,
)
from gamification import EcoPointsManager
from impact import CIRCULAR_ROUTES, SUPUESTOS, compute_impact
from participation import build_participation_url, make_qr_image
from waste_report import build_detection_report, build_insufficient_report

st.set_page_config(layout="wide", page_title="EcoSort AI", page_icon="♻️")


# ---------------------------------------------------------------
# Recursos compartidos (se cargan una sola vez por servidor)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Cargando modelo de detección (la primera vez descarga archivos)...")
def load_detector():
    """Carga el detector una sola vez (evita recargar el modelo en cada interacción)."""
    from detector import WasteDetector

    return WasteDetector(str(MODEL_PATH))


@st.cache_resource
def load_manager():
    """Crea el gestor de puntos (cada operación abre su propia conexión SQLite)."""
    return EcoPointsManager(DB_PATH)

manager = load_manager()

# ---------------------------------------------------------------
# Estado de sesión
# ---------------------------------------------------------------
st.session_state.setdefault("user_id", None)
st.session_state.setdefault("username", "")
st.session_state.setdefault("analysis_cache", {})  # evita recalcular la misma imagen


def render_participant_portal():
    """Experiencia móvil pública de puntos y clasificación de la feria."""
    st.title(f"♻️ {FAIR_EVENT_NAME}")
    st.write("Participa reciclando, suma Eco-Puntos y sigue tu posición en vivo.")
    st.caption(
        "Usa un apodo público; no escribas tu nombre completo, teléfono ni correo."
    )
    form_version = st.session_state.setdefault("fair_portal_form_version", 0)
    previous_form_version = st.session_state.get("fair_portal_active_form_version")
    if previous_form_version is not None and previous_form_version != form_version:
        st.session_state.pop(f"fair_portal_nickname_{previous_form_version}", None)
        st.session_state.pop(f"fair_portal_pin_{previous_form_version}", None)
    st.session_state["fair_portal_active_form_version"] = form_version
    login_error = st.session_state.pop("fair_portal_login_error", None)
    if login_error:
        st.error(login_error)
    nickname_key = f"fair_portal_nickname_{form_version}"
    pin_key = f"fair_portal_pin_{form_version}"
    with st.form(f"fair_participant_login_{form_version}"):
        nickname = st.text_input(
            "Elige tu apodo (3–24 caracteres)",
            max_chars=24,
            placeholder="Ej.: EcoLuna",
            value=st.session_state.get("fair_portal_username", ""),
            key=nickname_key,
        ).strip()
        pin = st.text_input(
            "PIN personal (6–8 dígitos)",
            type="password",
            max_chars=8,
            help="Créalo la primera vez y consérvalo para volver a entrar.",
            key=pin_key,
        )
        login_submitted = st.form_submit_button(
            "Entrar o crear participante",
            type="primary",
            use_container_width=True,
        )
    if login_submitted:
        st.session_state["fair_portal_user_id"] = None
        st.session_state["fair_portal_username"] = ""
        try:
            user_id = manager.authenticate_or_create_user(nickname, pin)
            st.session_state["fair_portal_user_id"] = user_id
            st.session_state["fair_portal_username"] = nickname
        except (ValueError, sqlite3.Error) as exc:
            st.session_state["fair_portal_login_error"] = (
                f"No se pudo iniciar tu participación: {exc}"
            )
        finally:
            st.session_state["fair_portal_form_version"] = form_version + 1
        st.rerun()
    user_id = st.session_state.get("fair_portal_user_id")
    if user_id is not None:
        nickname = st.session_state.get("fair_portal_username", nickname)
        st.success(f"¡Hola, {html.escape(nickname)}! Tu cuenta está protegida con PIN.")
        if st.button("Cerrar sesión", key="fair_portal_logout"):
            st.session_state["fair_portal_user_id"] = None
            st.session_state["fair_portal_username"] = ""
            st.session_state["fair_portal_form_version"] += 1
            st.rerun()

    @st.fragment(run_every=5)
    def render_live_fair_score():
        leaderboard = manager.get_event_leaderboard(FAIR_EVENT_ID, limit=10)
        if user_id is not None:
            points = manager.get_user_event_points(user_id, FAIR_EVENT_ID)
            rank = manager.get_user_event_rank(user_id, FAIR_EVENT_ID)
            score_column, rank_column = st.columns(2)
            score_column.metric("Tus Eco-Puntos", points)
            rank_column.metric(
                "Tu puesto",
                f"#{rank}" if rank is not None else "—",
            )
        st.subheader("🏆 Ranking de la feria")
        if leaderboard:
            st.dataframe(
                [
                    {
                        "Puesto": row["rank"],
                        "Participante": row["username"],
                        "Eco-Puntos": row["total_points"],
                        "Insignia": row["badge"],
                    }
                    for row in leaderboard
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("¡Aún no hay puntos en esta feria! Sé la primera persona en participar.")
        st.caption("El puntaje se actualiza automáticamente cada 5 segundos.")

    render_live_fair_score()
    if user_id is None:
        st.info("Escribe un apodo para ver tus puntos y participar.")
        return

    st.subheader("♻️ Clasifica un residuo")
    camera_tab, upload_tab = st.tabs(["Tomar foto", "Subir foto"])
    with camera_tab:
        camera_photo = st.camera_input(
            "Toma una foto del residuo",
            help="En celulares la cámara requiere HTTPS; también puedes subir una foto.",
            key="fair_camera",
        )
    with upload_tab:
        uploaded_photo = st.file_uploader(
            "Selecciona una imagen",
            type=["jpg", "jpeg", "png", "webp"],
            key="fair_upload",
        )

    photo = camera_photo or uploaded_photo
    if photo is None:
        st.caption("La foto se analiza al pulsar el botón; no se guarda en el servidor.")
        return

    try:
        pil_image = Image.open(photo).convert("RGB")
    except (OSError, ValueError) as exc:
        st.error(f"No se pudo leer la imagen: {exc}")
        return

    st.image(pil_image, caption="Residuo seleccionado", use_container_width=True)
    if st.button("Analizar y sumar Eco-Puntos", type="primary", use_container_width=True):
        try:
            detector = load_detector()
            if detector.model is None:
                st.error(
                    "El modelo no está disponible. Revisa la instalación o la conexión "
                    "necesaria para descargar sus pesos."
                )
            else:
                image_hash = str(imagehash.phash(pil_image))
                image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                annotated, detections = detector.detect_from_frame(image_bgr)
                st.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    caption="Resultado de la detección",
                    use_container_width=True,
                )
                wastes = [item for item in detections if item["is_waste"]]
                best = max(wastes, key=lambda item: item["confidence"]) if wastes else None
                if best is None:
                    st.warning("No se identificó un residuo que otorgue puntos.")
                else:
                    points = detector.get_points_for_detection(
                        best["class_name"],
                        best["confidence"],
                        detector.points_threshold,
                    )
                    st.write(
                        f"**{best['label_es']}** · {best['category_es']} · "
                        f"confianza {best['confidence']:.0%}"
                    )
                    if points <= 0:
                        st.warning(
                            f"La confianza no alcanza el mínimo de "
                            f"{detector.points_threshold:.0%}; no se suman puntos."
                        )
                    elif manager.is_duplicate_scan(
                        image_hash,
                        user_id,
                        event_id=FAIR_EVENT_ID,
                    ):
                        st.warning("Esta foto ya se registró recientemente.")
                    else:
                        manager.add_scan(
                            user_id,
                            best["class_name"],
                            points,
                            best["confidence"],
                            image_hash,
                            event_id=FAIR_EVENT_ID,
                        )
                        st.success(f"¡Residuo registrado! Sumaste {points} Eco-Puntos.")
                        st.balloons()
        except Exception as exc:
            st.error(f"No se pudo completar el análisis: {exc}")


if st.query_params.get("participar") == "1":
    render_participant_portal()
    st.stop()

detector = load_detector()
if detector.model is None:
    st.error("⚠️ No se pudo cargar ningún modelo. Revisa la instalación de ultralytics y tu conexión a internet.")

# ---------------------------------------------------------------
# Sidebar: usuario (las métricas se pintan al final para reflejar cambios)
# ---------------------------------------------------------------
st.sidebar.title("♻️ EcoSort AI")
username_input = st.sidebar.text_input("Nombre de usuario", max_chars=32, placeholder="Ej: ana")
stats_box = st.sidebar.container()

username = username_input.strip()
if username and username != st.session_state["username"]:
    try:
        st.session_state["user_id"] = manager.get_or_create_user(username)
        st.session_state["username"] = username
    except Exception as exc:
        st.sidebar.error(f"No se pudo iniciar sesión: {exc}")
elif not username:
    st.session_state["user_id"] = None
    st.session_state["username"] = ""

user_id = st.session_state["user_id"]


# ---------------------------------------------------------------
# Lógica de análisis
# ---------------------------------------------------------------
def analyze_image(pil_img):
    """Detecta objetos, calcula hash y puntos. Resultado cacheado por hash de imagen."""
    image_hash = str(imagehash.phash(pil_img))
    cache = st.session_state["analysis_cache"]
    if image_hash in cache:
        return cache[image_hash]

    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    annotated_bgr, detections = detector.detect_from_frame(bgr)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    # El "residuo principal" es la detección de residuo con más confianza
    wastes = [d for d in detections if d["is_waste"]]
    best = max(wastes, key=lambda d: d["confidence"]) if wastes else None
    points = (
        detector.get_points_for_detection(best["class_name"], best["confidence"], detector.points_threshold)
        if best else 0
    )

    analysis = {
        "hash": image_hash,
        "annotated": annotated_rgb,
        "detections": detections,
        "best": best,
        "points": points,
    }
    if len(cache) > 20:  # límite simple de memoria
        cache.clear()
    cache[image_hash] = analysis
    return analysis


def render_scan_panel(pil_img, key_prefix):
    """Muestra detección + botón 'Confirmar y sumar puntos'."""
    try:
        analysis = analyze_image(pil_img)
    except Exception as exc:
        st.json(build_insufficient_report([f"No se pudo analizar la imagen: {exc}"]))
        return

    col_a, col_b = st.columns(2)
    col_a.image(pil_img, caption="Imagen original", use_container_width=True)
    col_b.image(
        analysis["annotated"],
        caption=(
            "Segmentación de instancias · máscara, etiqueta y confianza"
            if detector.supports_segmentation
            else "Detección con cajas · máscara no disponible en este modelo"
        ),
        use_container_width=True,
    )

    detections = analysis["detections"]
    report = build_detection_report(
        pil_img,
        detections,
        model_available=detector.model is not None,
        detector_mode=detector.mode,
        detector_source=detector.model_source,
    )
    st.json(report)

    report_objects = report["objetos"]
    if not report_objects:
        if report["estado"] == "imagen_insuficiente":
            st.warning(report["resumen"])
        else:
            st.info("No se identificaron residuos. Prueba con una imagen más clara o con otro encuadre.")
        return

    table = pd.DataFrame([
        {
            "Objeto": item["etiqueta"],
            "Categoría": item["categoria"],
            "Confianza": f"{item['confianza']:.0%}",
        }
        for item in report_objects
    ])
    st.dataframe(table, use_container_width=True, hide_index=True)

    best, points = analysis["best"], analysis["points"]
    if best is None:
        st.info("Los residuos detectados no generan Eco-Puntos.")
    elif points > 0:
        st.success(
            f"Residuo principal: **{best['label_es']}** → categoría **{best['category_es']}** "
            f"({best['confidence']:.0%}) → **{points} Eco-Puntos**"
        )
    else:
        st.warning(
            f"**{best['label_es']}** ({best['confidence']:.0%}): la confianza está por debajo del "
            f"mínimo para dar puntos ({detector.points_threshold:.0%}). Prueba con una foto más nítida."
        )

    disabled = user_id is None or points == 0
    if user_id is None:
        st.caption("👈 Ingresa tu nombre de usuario en la barra lateral para sumar puntos.")

    if st.button("Confirmar y sumar puntos", key=f"{key_prefix}_confirm", disabled=disabled, type="primary"):
        try:
            if manager.is_duplicate_scan(
                analysis["hash"],
                user_id,
                event_id=FAIR_EVENT_ID,
            ):
                st.warning("🔁 Esta imagen ya fue registrada recientemente. No se suman puntos duplicados.")
            else:
                manager.add_scan(
                    user_id,
                    best["class_name"],
                    points,
                    best["confidence"],
                    analysis["hash"],
                    event_id=FAIR_EVENT_ID,
                )
                st.success(f"✅ ¡+{points} Eco-Puntos!")
                st.balloons()
        except Exception as exc:
            st.error(f"No se pudo guardar el escaneo: {exc}")


# ---------------------------------------------------------------
# Pestañas
# ---------------------------------------------------------------
st.caption(f"Modo de detección: **{detector.mode_description}**")
tab_cam, tab_upload, tab_board, tab_impact, tab_qr = st.tabs(
    [
        "📷 Capturar con cámara",
        "🖼️ Subir Imagen",
        "🏆 Clasificación",
        "🌍 Impacto ambiental",
        "🎟️ Participación QR",
    ]
)

with tab_cam:
    st.caption(
        "La cámara requiere autorización del navegador. La máscara, la etiqueta "
        "y la confianza aparecen sobre la foto después de capturarla; para video "
        "continuo usa la ventana Cámara inteligente."
    )
    photo = st.camera_input("Toma una foto del residuo")
    if photo is not None:
        try:
            render_scan_panel(Image.open(photo).convert("RGB"), "cam")
        except Exception as exc:
            st.json(build_insufficient_report([f"No se pudo leer la foto: {exc}"]))

with tab_upload:
    uploaded = st.file_uploader("Sube una imagen del residuo", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        try:
            render_scan_panel(Image.open(uploaded).convert("RGB"), "upload")
        except Exception as exc:
            st.json(build_insufficient_report([f"Imagen inválida: {exc}"]))

with tab_board:
    st.subheader(f"🏆 {FAIR_EVENT_NAME}")
    st.caption("Puntaje acumulado durante esta feria; se actualiza al recargar.")
    board = manager.get_event_leaderboard(FAIR_EVENT_ID, limit=10)
    if board:
        board_df = pd.DataFrame(board).rename(columns={
            "rank": "Puesto", "username": "Participante", "total_points": "Eco-Puntos", "badge": "Insignia",
        })
        left, right = st.columns([1, 1])
        left.dataframe(board_df, use_container_width=True, hide_index=True)
        fig = px.bar(
            board_df,
            x="Participante",
            y="Eco-Puntos",
            color="Insignia",
            title="Eco-Recicladores de la feria",
        )
        right.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Aún no hay participantes con puntos. ¡Sé el primero!")

    with st.expander("Tabla de puntos y niveles"):
        st.write(pd.DataFrame([(display_name(k), v) for k, v in POINTS_SYSTEM.items()],
                              columns=["Residuo", "Puntos"]))
        st.write(pd.DataFrame(list(BADGES.items()), columns=["Insignia", "Puntos mínimos"]))

with tab_qr:
    st.subheader(f"🎟️ Participa en {FAIR_EVENT_NAME}")
    st.write(
        "Escanea este código con tu celular para registrarte con un apodo, "
        "clasificar residuos, sumar Eco-Puntos y consultar el ranking en vivo."
    )
    public_url = st.text_input(
        "Dirección de esta app accesible desde los celulares",
        value=PUBLIC_APP_URL,
        placeholder="https://tu-stand.example.com",
        help=(
            "Usa la URL HTTPS pública o la dirección IP del servidor en la red "
            "de la feria. No uses localhost: el QR debe abrirse desde el celular."
        ),
    )
    if public_url.strip():
        try:
            participation_url = build_participation_url(public_url)
            qr_column, instruction_column = st.columns([1, 2])
            with qr_column:
                st.image(
                    make_qr_image(participation_url),
                    caption="Escanéame para participar",
                    use_container_width=True,
                )
            with instruction_column:
                st.markdown("#### ¿Cómo funciona?")
                st.markdown(
                    "1. Escanea el QR y elige un apodo público.\n"
                    "2. Toma o sube una foto de un residuo.\n"
                    "3. Confirma la clasificación y suma puntos si cumple la confianza mínima.\n"
                    "4. Consulta tu puntaje y el ranking, actualizado cada 5 segundos."
                )
                st.code(participation_url, language=None)
                st.caption(
                    "La dirección debe permanecer disponible durante la feria. "
                    "Para usar la cámara del celular, el sitio debe servirse por HTTPS; "
                    "la opción de subir foto también está disponible."
                )
        except ValueError as exc:
            st.error(str(exc))
    else:
        st.info(
            "Configura `ECOSORT_PUBLIC_URL` o pega aquí la URL accesible desde los "
            "celulares. Para acceso en red local, inicia Streamlit con "
            "`--server.address 0.0.0.0` y usa la IP del equipo."
        )


with tab_impact:
    st.subheader("Impacto ambiental y economía circular")
    options = ["Toda la comunidad"] + (["Solo mis residuos"] if user_id is not None else [])
    scope = st.radio("Ver datos de:", options, horizontal=True)
    counts = manager.get_category_counts(user_id if scope == "Solo mis residuos" else None)
    impact = compute_impact(counts)

    if impact["items"] == 0:
        st.info("Aún no hay residuos registrados. Confirma escaneos para ver el impacto.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Residuos registrados", impact["items"])
        m2.metric("Peso estimado", f"{impact['kg_total']:.2f} kg")
        m3.metric("Desviado de relleno", f"{impact['diversion_rate']:.0%}")
        m4.metric("CO₂e evitado (est.)", f"{impact['co2e_avoided']:.2f} kg")

        impact_df = pd.DataFrame(impact["rows"])
        fig_kg = px.bar(impact_df, x="categoria", y="kg", title="Peso estimado por tipo de residuo",
                        labels={"categoria": "Categoría", "kg": "kg"})
        st.plotly_chart(fig_kg, use_container_width=True)

        st.markdown("**¿A dónde va cada material? (ruta de economía circular)**")
        routes_df = pd.DataFrame([
            {"Residuo": r["categoria"], "Unidades": r["unidades"], "Destino": r["destino"],
             "Producto": CIRCULAR_ROUTES[r["category"]]["producto"],
             "Socio requerido": CIRCULAR_ROUTES[r["category"]]["socio"]}
            for r in impact["rows"]
        ])
        st.dataframe(routes_df, use_container_width=True, hide_index=True)

    with st.expander("Supuestos y límites (léelo antes de citar estas cifras)"):
        for item in SUPUESTOS:
            st.write(f"• {item}")

# ---------------------------------------------------------------
# Sidebar (al final para reflejar los puntos recién sumados)
# ---------------------------------------------------------------
with stats_box:
    if user_id is not None:
        st.metric("Eco-Puntos", manager.get_user_points(user_id))
        st.write(f"🏅 Insignia: **{manager.get_user_badge(user_id)}**")
        st.subheader("Últimos 5 escaneos")
        history = manager.get_user_history(user_id, limit=5)
        if history:
            for h in history:
                st.write(f"• {display_name(h['class_name'])} — {h['points']} pts ({h['confidence']:.0%})")
        else:
            st.caption("Sin escaneos todavía.")
    else:
        st.info("Ingresa un usuario para comenzar.")


if __name__ == "__main__":
    # Esta app se lanza con Streamlit; ejecutar con python no inicia el servidor.
    print("Ejecuta con: streamlit run app.py")

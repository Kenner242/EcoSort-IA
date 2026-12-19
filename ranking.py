"""Pantalla independiente de ranking y estadísticas de EcoSort Feria."""

import html
from pathlib import Path

import streamlit as st

from config import FERIA_DB_PATH, FAIR_EVENT_NAME, POINTS_SYSTEM
from eco_db import (
    conteos_categoria,
    inicializar_db,
    por_contenedor,
    ranking,
    totales,
)
from impact import compute_impact
from twin.fusion import BIN_NAMES

st.set_page_config(
    page_title="EcoSort Feria · Ranking",
    page_icon="🏆",
    layout="wide",
)
st.markdown(
    """
    <style>
    .block-container { max-width: 1500px; padding-top: 1.2rem; }
    .board-hero {
        padding: 1.35rem 1.7rem; border-radius: 22px; color: white;
        background: linear-gradient(115deg, #123d32, #16754f 65%, #41a875);
    }
    .board-hero h1 { margin: 0; color: white; font-size: 2.3rem; }
    .board-hero p { margin: .4rem 0 0; font-size: 1.05rem; opacity: .9; }
    .rank-row { margin: .45rem 0; }
    .rank-head { display:flex; justify-content:space-between; font-size:1.05rem; }
    .rank-track { height:14px; border-radius:9px; background:#e9efeb; overflow:hidden; }
    .rank-fill { height:14px; border-radius:9px; background:linear-gradient(90deg,#178452,#64c58c); }
    .stat-card {
        border:1px solid #dce8df; border-radius:16px; padding:1rem;
        background:#f7faf8; min-height:95px;
    }
    .stat-label { color:#52645a; font-size:.8rem; text-transform:uppercase; }
    .stat-value { color:#153d2d; font-size:1.7rem; font-weight:750; }
    </style>
    """,
    unsafe_allow_html=True,
)

inicializar_db(FERIA_DB_PATH)


def stat_card(label, value):
    st.markdown(
        f"""
        <div class="stat-card">
          <div class="stat-label">{html.escape(str(label))}</div>
          <div class="stat-value">{html.escape(str(value))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.fragment(run_every=3)
def render_live_board():
    totals = totales(FERIA_DB_PATH)
    container_totals = por_contenedor(FERIA_DB_PATH)
    category_totals = conteos_categoria(FERIA_DB_PATH)
    leaders = ranking(10, FERIA_DB_PATH)
    impact = compute_impact(category_totals)

    title_col, qr_col = st.columns([4, 1])
    with title_col:
        st.markdown(
            f"""
            <section class="board-hero">
              <h1>🏆 EcoSort Feria</h1>
              <p>{html.escape(FAIR_EVENT_NAME)} · Ranking actualizado automáticamente</p>
            </section>
            """,
            unsafe_allow_html=True,
        )
    with qr_col:
        qr_path = Path(__file__).resolve().parent / "qr_feria.png"
        if qr_path.is_file():
            st.image(str(qr_path), caption="Escanea para participar", use_container_width=True)
        else:
            st.info("Genera qr_feria.png al iniciar la feria.")

    st.write("")
    stats = st.columns(4)
    with stats[0]:
        stat_card("Residuos confirmados", totals["residuos"])
    with stats[1]:
        stat_card("Participantes", totals["participantes"])
    with stats[2]:
        stat_card("Eco-Puntos", totals["puntos"])
    with stats[3]:
        stat_card("Última actualización", "En vivo · 3 s")

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.subheader("🥇 Ranking")
        if not leaders:
            st.info("El ranking aparecerá cuando se confirme el primer residuo.")
        else:
            max_points = max(1, leaders[0]["puntos"])
            for entry in leaders:
                ratio = min(100, round(100 * entry["puntos"] / max_points))
                apodo = html.escape(entry["apodo"])
                st.markdown(
                    f"""
                    <div class="rank-row">
                      <div class="rank-head">
                        <span><b>#{entry['puesto']}</b> · {apodo}</span>
                        <span><b>{entry['puntos']}</b> pts</span>
                      </div>
                      <div class="rank-track">
                        <div class="rank-fill" style="width:{ratio}%"></div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.subheader("Contenedores")
        container_columns = st.columns(2)
        for index, label in enumerate(BIN_NAMES.values()):
            with container_columns[index % 2]:
                values = container_totals[label]
                stat_card(label, f"{values['eventos']} residuos")

    with right:
        st.subheader("Impacto · estimaciones orientativas")
        st.caption(
            "Cálculos por promedios de peso y factores de emisión; no son pesajes "
            "ni mediciones reales del evento."
        )
        impact_columns = st.columns(2)
        with impact_columns[0]:
            stat_card("Peso estimado", f"{impact['kg_total']:.3f} kg")
        with impact_columns[1]:
            stat_card("Emisiones estimadas evitadas", f"{impact['co2e_avoided']:.3f} kg CO₂e")
        st.caption(
            f"Desviación estimada: {impact['diversion_rate']:.0%}. "
            "Estimación orientativa calculada solo para categorías con factores de impacto definidos."
        )
        without_estimate = sum(
            count
            for category, count in category_totals.items()
            if category not in POINTS_SYSTEM
        )
        if without_estimate:
            st.caption(
                f"{without_estimate} evento(s) no tienen factores de impacto definidos "
                "y no se incluyen en estas estimaciones."
            )

        st.subheader("Residuos registrados por tipo")
        if category_totals:
            rows = [
                {
                    "Categoría": category,
                    "Residuos": count,
                }
                for category, count in sorted(
                    category_totals.items(),
                    key=lambda item: (-item[1], item[0]),
                )
            ]
            st.bar_chart(rows, x="Categoría", y="Residuos", color="#21865b")
        else:
            st.caption("Aún no hay registros.")


render_live_board()

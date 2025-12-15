"""
Dynamic notifications banner component.
"""
import streamlit as st
import time
import random
from utils.helpers import get_market_insights


def render_notifications(df):
    """
    Renders the dynamic market notifications banner.
    Shows insights that rotate on each page interaction.
    
    Args:
        df: DataFrame with job data
    """
    if len(df) == 0:
        return
    
    # Generar insights
    insights = get_market_insights(df)
    
    # Seleccionar notificación aleatoria (cambia en cada recarga de página)
    random.seed(int(time.time() / 5))  # Cambia cada 5 segundos aprox
    current_insight = random.choice(insights)
    
    # Colores según tipo
    color_map = {
        "trending": "#FB923C",  # Naranja
        "demand": "#818CF8",    # Indigo
        "remote": "#2DD4BF",    # Cyan
        "skills": "#F59E0B",    # Amarillo
        "info": "#94A3B8",      # Gris
        "error": "#EF4444"      # Rojo
    }
    
    bg_color = color_map.get(current_insight['type'], "#334155")
    
    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, {bg_color}22, {bg_color}11);
        border-left: 4px solid {bg_color};
        padding: 1rem 1.5rem;
        border-radius: 8px;
        margin: 1rem 0 2rem 0;
        backdrop-filter: blur(10px);
    ">
        <p style="margin: 0; font-size: 1.1rem; color: #F8FAFC;">
            {current_insight['icon']} {current_insight['text']}
        </p>
    </div>
    """, unsafe_allow_html=True)

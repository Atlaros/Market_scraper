"""
Helper utility functions for Market Scraper application.
"""
import streamlit as st
import pandas as pd
import re


@st.cache_data(ttl=300)  # Cache por 5 minutos
def get_market_insights(df):
    """
    Analiza el DataFrame de ofertas y genera insights dinámicos para notificaciones.
    Retorna lista de diccionarios con tipo, icono y texto.
    """
    insights = []
    
    if df.empty:
        return [{"type": "info", "icon": "ℹ️", "text": "No hay datos disponibles"}]
    
    try:
        # 1. 🔥 Roles más demandados (top 3)
        top_roles = df['title'].value_counts().head(3)
        for idx, (role, count) in enumerate(top_roles.items()):
            # Limpiar nombre de rol
            clean_role = str(role).replace(r'^\s*\([^)]*\)\s*', '')
            insights.append({
                "type": "trending",
                "icon": "🔥",
                "text": f"**Tendencia #{idx+1}**: {clean_role} - {count} ofertas activas"
            })
        
        # 2. 🏢 Empresas que más contratan (top 3)
        top_companies = df['company'].value_counts().head(3)
        for idx, (company, count) in enumerate(top_companies.items()):
            insights.append({
                "type": "demand",
                "icon": "📈",
                "text": f"**Alta demanda**: {company} publicó {count} ofertas"
            })
        
        # 3. 🌟 Oportunidades remotas
        if 'is_remote' in df.columns:
            remote_count = df['is_remote'].sum()
            total = len(df)
            remote_pct = (remote_count / total * 100) if total > 0 else 0
            insights.append({
                "type": "remote",
                "icon": "🌍",
                "text": f"**Trabajo remoto**: {remote_pct:.0f}% de ofertas ({remote_count}/{total})"
            })
        
        # 4. 💡 Skills más demandadas (top 3)
        if 'skills' in df.columns:
            all_skills = df['skills'].str.split(', ').explode()
            # Filtrar skills válidas
            all_skills = all_skills[all_skills.notna() & (all_skills != 'N/A') & (all_skills != '')]
            top_skills = all_skills.value_counts().head(3)
            for idx, (skill, count) in enumerate(top_skills.items()):
                insights.append({
                    "type": "skills",
                    "icon": "⭐",
                    "text": f"**Skill #{idx+1}**: {skill} requerida en {count} ofertas"
                })
    
    except Exception as e:
        insights.append({
            "type": "error",
            "icon": "⚠️",
            "text": f"Error analizando datos: {str(e)}"
        })
    
    return insights if insights else [{"type": "info", "icon": "ℹ️", "text": "Analizando mercado..."}]


def clean_role_names(role_series_or_str):
    """
    Limpia nombres de roles eliminando prefijos de ubicación como '(USA)'.
    Puede recibir una Serie de pandas o un string.
    
    Args:
        role_series_or_str: pd.Series o str con nombres de roles
    
    Returns:
        pd.Series o str con nombres limpios
    """
    if isinstance(role_series_or_str, pd.Series):
        return role_series_or_str.astype(str).str.replace(r'^\s*\([^)]*\)\s*', '', regex=True)
    else:
        return re.sub(r'^\s*\([^)]*\)\s*', '', str(role_series_or_str))


def filter_valid_skills(skills_series):
    """
    Filtra una Serie de skills para remover valores inválidos (N/A, vacíos, etc.).
    
    Args:
        skills_series: pd.Series con skills
    
    Returns:
        pd.Series filtrada con solo skills válidas
    """
    return skills_series[
        skills_series.notna() & 
        (skills_series != 'N/A')  &
        (skills_series != '') &
        (skills_series.str.strip() != '')
    ]

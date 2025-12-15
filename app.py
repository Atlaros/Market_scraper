import streamlit as st
import pandas as pd
import altair as alt
import pypdf
from scraper import MarketScraper
from rag_engine import RAGProvider
from database import DatabaseManager
import os
from datetime import datetime
from dotenv import load_dotenv
import time
import base64

# Import modular components
from utils.helpers import get_market_insights, clean_role_names, filter_valid_skills
from components.notifications import render_notifications

# Helper function to convert image to base64
def get_base64_image(image_path):
    """Convert image to base64 string for inline HTML embedding"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

# Load environment variables
load_dotenv()

# Page Config
st.set_page_config(
    page_title="Talentify - Inteligencia de Mercado Laboral",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS from external file
with open('assets/style.css') as f:
    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)



# Talentify Brand Altair Theme - Matching Logo Gradient Colors
alt.themes.register('dark_theme', lambda: {
    'config': {
        'view': {'strokeWidth': 0, 'fill': '#0F172A'},
        'background': '#0F172A',
        'title': {'color': '#F8FAFC', 'fontSize': 18, 'font': 'Inter', 'fontWeight': 600},
        'axis': {
            'domainColor': '#475569',
            'gridColor': '#334155',
            'tickColor': '#64748B',
            'labelColor': '#94A3B8',
            'titleColor': '#F8FAFC',
            'labelFont': 'Inter',
            'titleFont': 'Inter',
            'labelFontSize': 12,
            'titleFontSize': 14,
            'labelFontWeight': 500,
            'titleFontWeight': 600
        },
        'legend': {
            'labelColor': '#F8FAFC',
            'titleColor': '#F8FAFC',
            'labelFont': 'Inter',
            'titleFont': 'Inter',
            'labelFontSize': 12,
            'titleFontSize': 14,
            'symbolSize': 120,
            'symbolStrokeWidth': 2
        },
        'range': {
            # Logo gradient colors: Dark Blue → Medium Blue → Cyan → Purple → Orange → Yellow
            'category': ['#1E3A8A', '#3B82F6', '#06B6D4', '#A855F7', '#EC4899', '#F97316', '#FBBF24', '#FCD34D'],
            'diverging': ['#1E3A8A', '#3B82F6', '#06B6D4', '#A855F7', '#F97316', '#FBBF24'],
            'heatmap': ['#0F172A', '#1E293B', '#334155', '#475569', '#64748B', '#94A3B8', '#E2E8F0']
        },
        'mark': {'color': '#06B6D4', 'strokeWidth': 2},
        'bar': {'fill': '#06B6D4', 'stroke': '#0891B2', 'strokeWidth': 1},
        'line': {'stroke': '#A855F7', 'strokeWidth': 3, 'point': True},
        'point': {'fill': '#06B6D4', 'stroke': '#0891B2', 'strokeWidth': 1, 'size': 80},
        'arc': {'fill': '#A855F7', 'stroke': '#8B5CF6', 'strokeWidth': 1},
        'area': {'fill': '#06B6D4', 'stroke': '#0891B2', 'strokeWidth': 1},
        'rect': {'fill': '#06B6D4', 'stroke': '#0891B2', 'strokeWidth': 1}
    }
})
alt.themes.enable('dark_theme')

# --- Helper Functions ---
def filter_valid_skills(skills_series):
    """
    Filtra habilidades inválidas (N/A, vacíos, nulos).
    
    Args:
        skills_series: pandas Series con habilidades
        
    Returns:
        Series filtrada solo con valores válidos
    """
    return skills_series[
        skills_series.notna() & 
        (skills_series.str.strip() != '') & 
        (skills_series.str.lower() != 'n/a') &
        (skills_series.str.lower() != 'na')
    ]


# --- Sidebar & Setup ---
# Logo and Brand Header
st.sidebar.markdown("""
<div style="text-align: center; margin-bottom: 2rem;">
    <div style="
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 20%, #06B6D4 40%, #A855F7 60%, #F97316 80%, #FBBF24 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        letter-spacing: -0.02em;
    ">Talentify</div>
    <p style="color: #94A3B8; font-size: 0.85rem; margin: 0;">Inteligencia de Mercado Laboral</p>
</div>
""", unsafe_allow_html=True)

# Load API keys from environment (no UI inputs needed)
api_key = os.getenv("GROQ_API_KEY", "")
mongo_uri = os.getenv("MONGO_URI", "")

# Data Source Configuration
with st.sidebar.expander("📈 Data Source", expanded=True):
    use_real_scraper = st.checkbox(
        "🌐 Use Real Job APIs",
        value=True,
        help="Fetch from 6 real APIs or use synthetic data"
    )
    
    if use_real_scraper:
        st.caption("✅ Up to 6 real APIs active")
        num_jobs = st.slider("Jobs per API", 50, 1000, 800, 50)
    else:
        st.caption("⚡ Synthetic data mode")
        num_jobs = st.slider("Jobs to generate", 100, 5000, 500, 100)


if api_key:
    os.environ["GROQ_API_KEY"] = api_key
if mongo_uri:
    os.environ["MONGO_URI"] = mongo_uri

# Database Connection (minimized logging)
if "db" not in st.session_state and mongo_uri:
    try:
        st.session_state.db = DatabaseManager(mongo_uri)
    except Exception:
        st.session_state.db = None

# Inicializar Estado de Sesión
if "data" not in st.session_state:
    # Intentar cargar desde base de datos primero
    if "db" in st.session_state and st.session_state.db:
        # ⚡ OPTIMIZACIÓN: Cargar solo las primeras 500 ofertas para carga inicial rápida
        with st.spinner("📥 Cargando datos desde MongoDB..."):
            # Guardar el conteo total para referencia
            st.session_state.total_jobs_count = st.session_state.db.get_job_count()
            
            # Cargar solo 500 iniciales (paginadas)
            df = st.session_state.db.get_all_jobs(limit=500, skip=0)
            
            # Si la base de datos está vacía, obtener nuevos datos
            if df.empty:
                st.info("La base de datos está vacía. Obteniendo nuevos datos...")
                scraper = MarketScraper(
                    st.session_state.db, 
                    use_real_data=use_real_scraper,
                    llm_provider=st.session_state.get('rag')  # Para inferencia de skills
                )
                st.session_state.data = scraper.scrape_jobs(num_jobs)
                st.session_state.total_jobs_count = len(st.session_state.data)
            else:
                st.session_state.data = df
                st.toast(f"📥 Cargadas {len(df):,} de {st.session_state.total_jobs_count:,} ofertas", icon="✅")
            
            st.session_state.last_update = datetime.now()
    else:
        # Sin base de datos, usar scraping en memoria
        scraper = MarketScraper(
            use_real_data=use_real_scraper,
            llm_provider=st.session_state.get('rag')  # Para inferencia de skills
        )
        
        if use_real_scraper:
            with st.spinner("🌐 Obteniendo de APIs REALES (RemoteOK, Arbeitnow, etc.)..."):
                st.session_state.data = scraper.scrape_jobs(num_jobs)
                st.session_state.last_update = datetime.now()
        else:
            with st.spinner(f"🕷️ Generando {num_jobs} empleos sintéticos (modo en memoria)..."):
                st.session_state.data = scraper.scrape_jobs(num_jobs)
                st.session_state.last_update = datetime.now()

# Inicializar o Sincronizar RAG automáticamente
if api_key:
    if "rag" not in st.session_state:
        # Primera inicialización - aprovechar caché si existe
        with st.spinner("🧠 Inicializando Motor RAG..."):
            try:
                rag = RAGProvider(api_key)
                # Solo ingerir datos si no hay caché válido
                if not rag.embeddings_loaded_from_cache:
                    rag.ingest_data(st.session_state.data, incremental=False)
                st.session_state.rag = rag
                st.session_state.rag_last_sync = datetime.now()
                
                if rag.embeddings_loaded_from_cache:
                    st.toast("🧠 Motor RAG listo (caché)", icon="✅")
                else:
                    st.toast("🧠 Motor RAG listo (embeddings generados)", icon="✅")
            except Exception as e:
                st.error(f"❌ Falló la inicialización del RAG: {e}")
    else:
        # Auto-sincronización inteligente: verificar si hay datos nuevos
        if "last_update" in st.session_state and "rag_last_sync" in st.session_state:
            # Si los datos son más recientes que la última sincronización
            if st.session_state.last_update > st.session_state.rag_last_sync:
                with st.spinner("🔄 Sincronizando RAG (modo incremental)..."):
                    try:
                        # Usar modo incremental para evitar regeneración innecesaria
                        st.session_state.rag.ingest_data(
                            st.session_state.data, 
                            clear_existing=False,  # ← No limpiar
                            incremental=True       # ← Detectar cambios
                        )
                        st.session_state.rag_last_sync = datetime.now()
                        st.toast(f"🔄 RAG sincronizado", icon="✅")
                    except Exception as e:
                        st.warning(f"⚠️ Error en auto-sync del RAG: {e}")
        elif "rag_last_sync" not in st.session_state:
            # Primera sincronización si no existe timestamp
            st.session_state.rag_last_sync = datetime.now()

df = st.session_state.data
total_jobs = len(df)




# System Status (compact)
st.sidebar.divider()
with st.sidebar.expander("🛠️ System Status"):
    # MongoDB
    if "db" in st.session_state and st.session_state.db:
        st.success("🟢 MongoDB Connected")
        st.caption(f"{st.session_state.db.get_job_count()} jobs in database")
    else:
        st.warning("🟡 In-Memory Mode")
    
    # RAG Engine
    if "rag" in st.session_state:
        st.success("🟢 RAG Engine Active")
        try:
            stats = st.session_state.rag.get_collection_stats()
            st.caption(f"{stats['total_documents']} docs indexed")
        except Exception:
            st.caption("Semantic search ready")
    else:
        st.error("🔴 RAG Unavailable")
        st.caption("Add API key to enable")
    
    # Groq API
    if api_key:
        st.success("🟢 Groq API Ready")
        st.caption("Llama 3.1 8B Instant")
    else:
        st.error("🔴 No API Key")

# Advanced Controls (collapsed by default)
if "db" in st.session_state and st.session_state.db:
    with st.sidebar.expander("⚙️ Advanced"):
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Reload", use_container_width=True):
                st.session_state.pop("data", None)
                st.rerun()
        with col2:
            if st.button("🗑️ Clear DB", use_container_width=True):
                st.session_state.db.clear_jobs()
                st.session_state.pop("data", None)
                st.rerun()
else:
    # In-memory refresh
    if st.sidebar.button("🔄 Refresh Data", use_container_width=True):
        st.session_state.clear()
        st.rerun()


# --- Main Layout ---
# Talentify Logo and Header - aligned with flexbox
st.markdown(f"""
<div style="display: flex; align-items: center; gap: 20px; margin-bottom: 20px; margin-top: 20px;">
    <img src="data:image/png;base64,{get_base64_image('assets/talentify_logo.png')}" width="90" style="margin: 0; display: block;">
    <div style="display: flex; flex-direction: column; justify-content: center;">
        <h1 style="
            margin: 0;
            line-height: 1;
            font-size: 3rem;
            font-weight: 900;
            background-image: linear-gradient(to right, #3b82f6, #06b6d4, #a855f7, #ec4899, #f97316);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
            -webkit-text-fill-color: transparent;
            display: inline-block;
            letter-spacing: -0.02em;
        ">Talentify</h1>
        <p style="
            margin: 0;
            color: #94A3B8;
            font-size: 1.1rem;
            font-weight: 400;
            line-height: 1.2;
        ">Inteligencia de Mercado Laboral Potenciada por IA</p>
    </div>
</div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Dynamic Notifications Banner
render_notifications(df)


# Initialize active tab in session state
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "📊 Market Intelligence"

# Main Navigation - 3 Pillars
st.session_state.active_tab = st.radio(
    "Navegación Principal",
    ["📊 Market Intelligence", "🚀 Career Center", "🤖 AI Lab", "📖 Info"],
    index=["📊 Market Intelligence", "🚀 Career Center", "🤖 AI Lab", "📖 Info"].index(st.session_state.active_tab),
    horizontal=True,
    label_visibility="collapsed"
)


# ========================================================================
# PILLAR 1: 📊 MARKET INTELLIGENCE
# ========================================================================
if st.session_state.active_tab == "📊 Market Intelligence":
    # Title with emoji and gradient text
    st.markdown("""
    <h1 style="margin-bottom: 10px;">
        <span style="
            margin-right: 10px;
            background: none !important;
            -webkit-background-clip: initial !important;
            -webkit-text-fill-color: initial !important;
            color: inherit !important;
            filter: none !important;
        ">📊</span>
        <span style="
            background-image: linear-gradient(to right, #3b82f6, #06b6d4, #a855f7, #ec4899, #f97316);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
            -webkit-text-fill-color: transparent;
        ">Market Intelligence</span>
    </h1>
    """, unsafe_allow_html=True)
    st.markdown("Explora y analiza el mercado laboral en tiempo real")
    
    # Sub-navigation with tabs
    tab_search, tab_analytics = st.tabs(["🔍 Buscador", "📈 Analytics"])
    
    # --- SUB-TAB 1.1: BUSCADOR ---
    with tab_search:
        st.header("Listado de Empleos")
        
        # Sección de Análisis de Mercado IA
        if api_key and len(df) > 0:
            # AI Market Intelligence with emoji and gradient text
            st.markdown("""
            <div style="margin-top: 20px; margin-bottom: 20px;">
                <h3 style="margin: 0;">
                    <span style="margin-right: 10px;">🔮</span>
                    <span style="
                        background-image: linear-gradient(to right, #3b82f6, #06b6d4, #a855f7, #ec4899, #f97316);
                        -webkit-background-clip: text;
                        background-clip: text;
                        color: transparent;
                        -webkit-text-fill-color: transparent;
                    ">Inteligencia de Mercado con IA</span>
                </h3>
            </div>
            """, unsafe_allow_html=True)
            
            
            # ⚡ OPTIMIZACIÓN: Botón manual para insights (en lugar de generación automática)
            col_btn1, col_btn2 = st.columns([1, 3])
            with col_btn1:
                if st.button("🔮 Analizar Mercado", use_container_width=True, type="primary"):
                    with st.spinner("🧠 La IA está analizando señales del mercado..."):
                        from insights_engine import InsightsEngine
                        insights_engine = InsightsEngine(api_key)
                        # Analizar un sample de máximo 500 ofertas para velocidad
                        sample_size = min(500, len(df))
                        st.session_state.insights = insights_engine.generate_market_insights(df.head(sample_size))
                        st.rerun()
            
            with col_btn2:
                if "insights" in st.session_state:
                    st.caption("✅ Análisis de mercado disponible abajo")
                else:
                    st.caption("👆 Haz clic para generar insights con IA")
            
            if "insights" in st.session_state:
                # Parse insights to make them look better (assuming bullet points)
                insights_html = f"""
                <div style="
                    background: rgba(30, 41, 59, 0.6);
                    backdrop-filter: blur(12px);
                    border: 1px solid rgba(129, 140, 248, 0.3);
                    border-radius: 16px;
                    padding: 24px;
                    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
                    position: relative;
                    overflow: hidden;
                ">
                    <div style="
                        position: absolute;
                        top: 0;
                        left: 0;
                        width: 4px;
                        height: 100%;
                        background: linear-gradient(180deg, #06B6D4, #A855F7);
                    "></div>
                    <div style="font-family: 'Inter', sans-serif; color: #F8FAFC; line-height: 1.6;">
                        {st.session_state.insights.replace('•', '<br>•').replace('**', '<b>').replace('**', '</b>')}
                    </div>
                    <div style="margin-top: 16px; font-size: 0.8rem; color: #94A3B8; text-align: right;">
                        Generado por Llama 3.3 vía Groq
                    </div>
                </div>
                """
                st.markdown(insights_html, unsafe_allow_html=True)
        
        # Filtros
        with st.expander("🔍 Filtros Avanzados", expanded=True):
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                # Extract clean role names without location prefixes like (USA)
                clean_roles = df['title'].dropna().astype(str).str.replace(r'^\s*\([^)]*\)\s*', '', regex=True).unique()
                role_filter = st.multiselect("Rol", options=sorted(clean_roles), help="Selecciona uno o más roles")
            with col2:
                seniority_filter = st.multiselect("Seniority", options=sorted(df['seniority'].dropna().astype(str).unique()))
            with col3:
                location_filter = st.multiselect("Ubicación", options=sorted(df['location'].dropna().astype(str).unique()))
            with col4:
                company_filter = st.multiselect("Empresa", options=sorted(df['company'].dropna().astype(str).unique()))
            
            col5, col6 = st.columns([3, 1])
            with col5:
                # Obtener todas las habilidades únicas (filtradas)
                all_skills_raw = df['skills'].dropna().astype(str).str.split(', ').explode()
                all_skills = sorted(filter_valid_skills(all_skills_raw).unique())
                skills_filter = st.multiselect("Habilidades", options=all_skills)
            with col6:
                remote_filter = st.checkbox("Solo Remoto")
                
            # Advanced Date & Salary Filters
            col_adv1, col_adv2, col_adv3 = st.columns(3)

            with col_adv1:
                # Date range - handle mixed date formats and timezones
                # Convert to UTC first to handle all formats, then remove timezone for comparison
                dates_standardized = pd.to_datetime(df['date'], format='mixed', errors='coerce', utc=True).dt.tz_localize(None)
                
                min_date = dates_standardized.min()
                max_date = dates_standardized.max()
                
                # Handle empty data case
                if pd.isnull(min_date):
                    min_date = datetime.now()
                if pd.isnull(max_date):
                    max_date = datetime.now()
                
                date_range = st.date_input(
                    "📅 Posted Date Range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                    help="Filter by posting date"
                )

            with col_adv2:
                # Filtro de salarios
                salary_range = st.slider(
                    "💰 Rango Salarial (USD)",
                    min_value=0,
                    max_value=300000,
                    value=(50000, 200000),
                    step=10000,
                    format="$%d"
                )

            with col_adv3:
                # Búsqueda por palabras clave con lógica OR
                keyword_mode = st.selectbox(
                    "🎯 Modo de Coincidencia de Habilidades",
                    ["CUALQUIERA (OR)", "TODAS (AND)"],
                    help="Coincidir cualquiera o todas las habilidades seleccionadas"
                )
            
        # Búsqueda Inteligente
        clean_titles = df['title'].dropna().astype(str).str.replace(r'^\s*\([^)]*\)\s*', '', regex=True).unique()
        search_query = st.selectbox(
            "🔍 Búsqueda Inteligente",
            options=[""] + sorted(clean_titles),
            help="Buscar o seleccionar título de empleo",
            index=0
        )

        # Apply Filters
        filtered_df = df.copy()
        
        if role_filter:
            # Match roles by comparing cleaned versions (without location prefixes)
            filtered_df['_clean_title'] = filtered_df['title'].astype(str).str.replace(r'^\s*\([^)]*\)\s*', '', regex=True)
            filtered_df = filtered_df[filtered_df['_clean_title'].isin(role_filter)]
            filtered_df = filtered_df.drop('_clean_title', axis=1)
        if seniority_filter:
            filtered_df = filtered_df[filtered_df['seniority'].isin(seniority_filter)]
        if location_filter:
            filtered_df = filtered_df[filtered_df['location'].isin(location_filter)]
        if company_filter:
            filtered_df = filtered_df[filtered_df['company'].isin(company_filter)]
        
        # Filtro de Habilidades con lógica AND/OR
        if skills_filter:
            if keyword_mode == "TODAS (AND)":
                # Debe contener TODAS las habilidades seleccionadas
                filtered_df = filtered_df[filtered_df['skills'].apply(
                    lambda x: all(skill in x for skill in skills_filter)
                )]
            else:
                # Debe contener CUALQUIER habilidad seleccionada
                filtered_df = filtered_df[filtered_df['skills'].apply(
                    lambda x: any(skill in x for skill in skills_filter)
                )]
                
        if remote_filter:
            filtered_df = filtered_df[filtered_df['is_remote'] == True]
            
        # Filtro de Rango de Fechas
        if len(date_range) == 2:
            start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
            # Estandarizar fechas de empleos a datetime naive para comparación
            job_dates = pd.to_datetime(filtered_df['date'], format='mixed', errors='coerce', utc=True).dt.tz_localize(None)
            
            filtered_df = filtered_df[
                (job_dates >= start_date) & 
                (job_dates <= end_date)
            ]
            
        # Smart Search Filter
        if search_query:
            filtered_df = filtered_df[
                filtered_df['title'].str.contains(search_query, case=False, na=False) |
                filtered_df['description'].str.contains(search_query, case=False, na=False)
            ]
        
        # Display table with expandable details
        if len(filtered_df) > 0:
            for idx, row in filtered_df.iterrows():
                with st.expander(f"**{row['title']}** at {row['company']} - {row['location']}", expanded=False):
                    col_a, col_b = st.columns([2, 1])
                    with col_a:
                        st.markdown(f"**Descripción:**\n{row['description']}")
                    with col_b:
                        st.markdown(f"**Habilidades:** {row['skills']}")
                        st.markdown(f"**Seniority:** {row['seniority']}")
                        st.markdown(f"**Remoto:** {'✅ Sí' if row['is_remote'] else '❌ No'}")
                        st.markdown(f"**Publicado:** {row['date']}")
            
            # Sección de Exportación
            st.subheader("📥 Exportar Datos")
            
            col_exp1, col_exp2, col_exp3 = st.columns(3)
            
            with col_exp1:
                # Exportar CSV
                csv = filtered_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📄 Descargar CSV",
                    data=csv,
                    file_name=f"talentify_export_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with col_exp2:
                # Exportar JSON
                json_data = filtered_df.to_json(orient='records', indent=2)
                st.download_button(
                    label="📋 Descargar JSON",
                    data=json_data,
                    file_name=f"talentify_export_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                    mime="application/json",
                    use_container_width=True
                )
                
            with col_exp3:
                # Reporte PDF simulado
                st.button(
                    "📊 Generar Reporte (PDF)",
                    help="Función próximamente",
                    use_container_width=True,
                    disabled=True
                )
            
            # ⚡ OPTIMIZACIÓN: Botón "Cargar Más" para paginación
            if 'total_jobs_count' in st.session_state and 'db' in st.session_state and st.session_state.db:
                current_loaded = len(st.session_state.data)
                total_available = st.session_state.total_jobs_count
                
                if current_loaded < total_available:
                    st.markdown("---")
                    col_load1, col_load2, col_load3 = st.columns([1, 2, 1])
                    
                    with col_load2:
                        st.info(f"📊 Mostrando **{current_loaded:,}** de **{total_available:,}** ofertas totales")
                        
                        if st.button("⬇️ Cargar 500 Ofertas Más", use_container_width=True, type="primary"):
                            with st.spinner("Cargando más ofertas..."):
                                more_jobs = st.session_state.db.get_all_jobs(
                                    limit=500,
                                    skip=current_loaded
                                )
                                if not more_jobs.empty:
                                    st.session_state.data = pd.concat([st.session_state.data, more_jobs], ignore_index=True)
                                    st.toast(f"✅ Cargadas {len(more_jobs):,} ofertas adicionales", icon="📥")
                                    st.rerun()
                                else:
                                    st.warning("No hay más ofertas disponibles")
        else:
            st.info("No hay empleos que coincidan con tus filtros. Intenta ajustar los criterios.")
    
    # --- SUB-TAB 1.2: ANALYTICS ---
    with tab_analytics:
        # Analytics mega-tab combining Tendencias + Comparar Roles
        analytics_subtab1, analytics_subtab2 = st.tabs(["📈 Tendencias", "⚖️ Comparar Roles"])
        
        # ANALYTICS SUB-SUB-TAB: Tendencias
        with analytics_subtab1:
            st.header("Tendencias del Mercado")
            
            # Selector de Rol para Análisis Filtrado
            st.subheader("Análisis Específico por Rol")
            
            clean_role_options = df['title'].dropna().astype(str).str.replace(r'^\s*\([^)]*\)\s*', '', regex=True).unique()
            selected_role = st.selectbox("Selecciona un Rol para Analizar", options=["Todos los Roles"] + sorted(clean_role_options))
            
            if selected_role == "Todos los Roles":
                analysis_df = df
                st.caption("Mostrando tendencias de todas las ofertas")
            else:
                # Match using cleaned titles
                df_temp = df.copy()
                df_temp['_clean_title'] = df_temp['title'].astype(str).str.replace(r'^\s*\([^)]*\)\s*', '', regex=True)
                analysis_df = df_temp[df_temp['_clean_title'] == selected_role].drop('_clean_title', axis=1)
                st.caption(f"Mostrando tendencias para **{selected_role}** ({len(analysis_df)} ofertas)")
            
            # Métricas Generales del Mercado con datos filtrados
            filtered_jobs_count = len(analysis_df)
            remote_pct = (analysis_df['is_remote'].sum() / filtered_jobs_count * 100) if filtered_jobs_count > 0 else 0
            top_company = analysis_df['company'].value_counts().index[0] if len(analysis_df) > 0 else "N/A"
            top_company_count = analysis_df['company'].value_counts().values[0] if len(analysis_df) > 0 else 0
            
            col_ov1, col_ov2, col_ov3 = st.columns(3)
            with col_ov1:
                st.metric("Total de Empleos", filtered_jobs_count)
            with col_ov2:
                st.metric("Empleos Remotos", f"{remote_pct:.1f}%")
            with col_ov3:
                st.metric("Top Contratando", f"{top_company} ({top_company_count})")
            
            col_trend1, col_trend2 = st.columns(2)
            
            with col_trend1:
                # Gráfico de Top Habilidades
                st.subheader("🔥 Top 10 Habilidades en Demanda")
                
                # Explotar skills y filtrar valores inválidos usando helper
                skills_series = analysis_df['skills'].str.split(', ').explode()
                skills_series = filter_valid_skills(skills_series)
                
                top_skills = skills_series.value_counts().head(10).reset_index()
                top_skills.columns = ['Habilidad', 'Cantidad']
                
                chart = alt.Chart(top_skills).mark_bar().encode(
                    x=alt.X('Cantidad:Q', title='Ofertas de Trabajo'),
                    y=alt.Y('Habilidad:N', sort='-x', title='Tecnología'),
                    color=alt.Color('Cantidad:Q', scale=alt.Scale(range=['#06B6D4', '#A855F7']), legend=None),
                    tooltip=['Habilidad', 'Cantidad']
                ).properties(height=400)
                
                st.altair_chart(chart, use_container_width=True)
            
            with col_trend2:
                # Distribución de Seniority
                st.subheader("👔 Distribución de Seniority")
                
                seniority_counts = analysis_df['seniority'].value_counts().reset_index()
                seniority_counts.columns = ['Seniority', 'Cantidad']
                
                pie_chart = alt.Chart(seniority_counts).mark_arc(innerRadius=50).encode(
                    theta=alt.Theta('Cantidad:Q'),
                    color=alt.Color('Seniority:N', scale=alt.Scale(range=['#06B6D4', '#A855F7', '#F97316', '#94A3B8'])),
                    tooltip=['Seniority', 'Cantidad']
                ).properties(height=400)
                
                st.altair_chart(pie_chart, use_container_width=True)
            
            # Top Empresas Contratando
            st.subheader("🏢 Top 10 Empresas Contratando")
            top_companies = analysis_df['company'].value_counts().head(10).reset_index()
            top_companies.columns = ['Empresa', 'Ofertas de Trabajo']
            
            company_chart = alt.Chart(top_companies).mark_bar().encode(
                x=alt.X('Ofertas de Trabajo:Q'),
                y=alt.Y('Empresa:N', sort='-x'),
                color=alt.Color('Ofertas de Trabajo:Q', scale=alt.Scale(range=['#06B6D4', '#A855F7']), legend=None),
                tooltip=['Empresa', 'Ofertas de Trabajo']
            ).properties(height=300)
            
            st.altair_chart(company_chart, use_container_width=True)

            # Tendencias Temporales Adaptativas
            
            # Convert date to datetime for better aggregation
            df_time = analysis_df.copy()
            df_time['date_parsed'] = pd.to_datetime(df_time['date'], format='mixed', errors='coerce', utc=True)
            
            # Filter out null dates before processing
            df_time = df_time[df_time['date_parsed'].notna()]
            
            if len(df_time) > 0:
                df_time['date_naive'] = df_time['date_parsed'].dt.tz_localize(None)
                
                # Calcular rango de fechas para decidir granularidad
                min_date = df_time['date_naive'].min()
                max_date = df_time['date_naive'].max()
                date_range_days = (max_date - min_date).days
                
                # Lógica de Granularidad Adaptativa
                if date_range_days <= 31:
                    granularity = 'D'
                    granularity_label = 'Día'
                    title_text = "📅 Tendencias de Ofertas (Diario)"
                    tooltip_format = '%d %b'
                    df_time['period'] = df_time['date_naive'].dt.to_period('D').astype(str)
                elif date_range_days <= 120:  # ~4 meses
                    granularity = 'W'
                    granularity_label = 'Semana'
                    title_text = "📅 Tendencias de Ofertas (Semanal)"
                    tooltip_format = 'Semana %U'
                    df_time['period'] = df_time['date_naive'].dt.to_period('W').astype(str)
                elif date_range_days <= 730:  # ~2 años
                    granularity = 'M'
                    granularity_label = 'Mes'
                    title_text = "📅 Tendencias de Ofertas (Mensual)"
                    tooltip_format = '%B %Y'
                    df_time['period'] = df_time['date_naive'].dt.to_period('M').astype(str)
                else:
                    granularity = 'Q'
                    granularity_label = 'Trimestre'
                    title_text = "📅 Tendencias de Ofertas (Trimestral)"
                    tooltip_format = '%Y Q%q'
                    df_time['period'] = df_time['date_naive'].dt.to_period('Q').astype(str)
                
                st.subheader(title_text)
                
                # Filter out 'NaT' entries
                df_time = df_time[df_time['period'] != 'NaT']
                
                period_counts = df_time.groupby('period').size().reset_index(name='Ofertas')
                
                if len(period_counts) > 0:
                    # Sort periods chronologically
                    period_counts = period_counts.sort_values('period')
                    
                    # Gráfico de Área Adaptativo
                    chart = alt.Chart(period_counts).mark_area(
                        line={'color':'#06B6D4'},
                        color=alt.Gradient(
                            gradient='linear',
                            stops=[alt.GradientStop(color='#06B6D4', offset=0),
                                   alt.GradientStop(color='rgba(6, 182, 212, 0.1)', offset=1)],
                            x1=1, x2=1, y1=1, y2=0
                        ),
                        point={'color': '#A855F7', 'size': 100, 'filled': True}
                    ).encode(
                        x=alt.X('period:N', title=granularity_label, sort=list(period_counts['period'])),
                        y=alt.Y('Ofertas:Q', title='Ofertas de Trabajo'),
                        tooltip=[
                            alt.Tooltip('period', title='Periodo'), 
                            alt.Tooltip('Ofertas', title='Cantidad')
                        ]
                    ).properties(height=300)
                    
                    st.altair_chart(chart, use_container_width=True)
                    
                    # Mostrar info sobre el rango
                    st.caption(f"🗓️ Mostrando datos desde {min_date.strftime('%d/%m/%Y')} hasta {max_date.strftime('%d/%m/%Y')} ({date_range_days} días)")
                else:
                    st.info("📊 No hay datos suficientes para mostrar tendencias.")
            else:
                st.info("📊 No hay datos de fechas disponibles para generar la gráfica de tendencias.")
        
        # ANALYTICS SUB-SUB-TAB: Comparar Roles
        with analytics_subtab2:
            st.header("⚖️ Comparación Inteligente de Roles")
            
            st.markdown("🎯 **Descubre diferencias clave entre roles** y planifica tu trayectoria profesional con datos del mercado real.")
            
            col_comp1, col_comp2 = st.columns(2)
            
            # Clean role names for comparison dropdowns
            clean_compare_roles = sorted(df['title'].dropna().astype(str).str.replace(r'^\s*\([^)]*\)\s*', '', regex=True).unique())
            
            with col_comp1:
                role1 = st.selectbox("🎯 Seleccionar Rol 1", options=clean_compare_roles, key="compare_role1", index=0)
            
            with col_comp2:
                # Intentar seleccionar un rol diferente por defecto si es posible
                default_index = 1 if len(clean_compare_roles) > 1 else 0
                role2 = st.selectbox("🎯 Seleccionar Rol 2", options=clean_compare_roles, key="compare_role2", index=default_index)
            
            if role1 and role2:
                
                # Match roles using cleaned titles
                df_temp = df.copy()
                df_temp['_clean_title'] = df_temp['title'].astype(str).str.replace(r'^\s*\([^)]*\)\s*', '', regex=True)
                df_role1 = df_temp[df_temp['_clean_title'] == role1].drop('_clean_title', axis=1)
                df_role2 = df_temp[df_temp['_clean_title'] == role2].drop('_clean_title', axis=1)
                
                # Mostrar información de diagnóstico
                if len(df_role1) < 5 or len(df_role2) < 5:
                    st.info(f"📊 Ofertas encontradas: **{role1}** = {len(df_role1)} | **{role2}** = {len(df_role2)}. Si hay pocas ofertas, los datos pueden ser limitados.")
                
                # Calcular métricas
                remote1 = (df_role1['is_remote'].sum() / len(df_role1) * 100) if len(df_role1) > 0 else 0
                remote2 = (df_role2['is_remote'].sum() / len(df_role2) * 100) if len(df_role2) > 0 else 0
                companies1 = df_role1['company'].nunique()
                companies2 = df_role2['company'].nunique()
                
                # Extract unique skills from each role (filtered)
                skills1_raw = df_role1['skills'].str.split(', ').explode()
                skills2_raw = df_role2['skills'].str.split(', ').explode()
                
                skills1 = set(filter_valid_skills(skills1_raw).unique())
                skills2 = set(filter_valid_skills(skills2_raw).unique())
                common_skills = skills1.intersection(skills2)
                unique_role1 = skills1 - skills2
                unique_role2 = skills2 - skills1
                
                # Similarity score
                total_unique_skills = len(skills1.union(skills2))
                similarity_score = (len(common_skills) / total_unique_skills * 100) if total_unique_skills > 0 else 0
                
                # === SECCIÓN 1: RESUMEN EJECUTIVO ===
                st.markdown("### 📊 Resumen Ejecutivo")
                
                # Visual similarity indicator
                col_sim1, col_sim2, col_sim3 = st.columns([1, 2, 1])
                with col_sim2:
                    st.markdown(f"""
                    <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, rgba(6, 182, 212, 0.1), rgba(168, 85, 247, 0.1)); border-radius: 12px; border: 2px solid {'#06B6D4' if similarity_score > 60 else '#F97316' if similarity_score > 30 else '#EF4444'};">
                        <h2 style="margin: 0; color: #F8FAFC;">Similitud entre Roles</h2>
                        <h1 style="margin: 10px 0; font-size: 3rem; background: linear-gradient(135deg, #06B6D4, #A855F7); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{similarity_score:.0f}%</h1>
                        <p style="margin: 0; color: #94A3B8;">{'Alta similitud - Transición fácil' if similarity_score > 60 else 'Similitud media - Requiere upskilling' if similarity_score > 30 else 'Baja similitud - Cambio significativo'}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("")  # Spacing
                
                # === TABS PARA MEJOR ORGANIZACIÓN ===
                tab1, tab2, tab3, tab4 = st.tabs(["📈 Métricas Comparativas", "🎯 Habilidades", "🗺️ Ruta de Carrera", "💰 Salarios"])
                
                with tab1:
                    st.markdown("#### Comparación de Oportunidades del Mercado")
                    
                    # Crear DataFrame para comparación
                    comparison_df = pd.DataFrame({
                        'Métrica': ['Ofertas Disponibles', 'Trabajo Remoto (%)', 'Empresas Contratando'],
                        role1: [len(df_role1), remote1, companies1],
                        role2: [len(df_role2), remote2, companies2]
                    })
                    
                    # Gráfico de barras comparativo
                    comparison_melted = comparison_df.melt(id_vars='Métrica', var_name='Rol', value_name='Valor')
                    
                    # Base chart sin facetas
                    base = alt.Chart(comparison_melted)
                    
                    # Crear barras SIN column
                    bars = base.mark_bar().encode(
                        x=alt.X('Rol:N', title=''),
                        y=alt.Y('Valor:Q', title='Cantidad'),
                        color=alt.Color('Rol:N', scale=alt.Scale(range=['#06B6D4', '#A855F7']), legend=alt.Legend(title='Rol')),
                        tooltip=['Rol', 'Valor']
                    )
                    
                    # Crear etiquetas de texto SIN column
                    text = base.mark_text(
                        align='center',
                        baseline='bottom',
                        dy=-5,
                        fontSize=14,
                        fontWeight='bold',
                        color='#F8FAFC'
                    ).encode(
                        x=alt.X('Rol:N', title=''),
                        y=alt.Y('Valor:Q'),
                        text=alt.Text('Valor:Q', format='.1f')
                    )
                    
                    # PRIMERO combinar capas CON properties, DESPUÉS facetas
                    chart = (bars + text).properties(
                        width=200,
                        height=300
                    ).facet(
                        column=alt.Column('Métrica:N', title='', header=alt.Header(labelAngle=0, labelFontSize=14))
                    ).resolve_scale(y='independent')
                    
                    st.altair_chart(chart, use_container_width=True)
                    
                    # Cards visuales para métricas clave
                    st.markdown("#### 🔍 Análisis Detallado")
                    col_card1, col_card2, col_card3 = st.columns(3)
                    
                    with col_card1:
                        diff_jobs = len(df_role1) - len(df_role2)
                        st.markdown(f"""
                        <div style="padding: 15px; background: rgba(6, 182, 212, 0.1); border-radius: 8px; border-left: 4px solid #06B6D4;">
                            <h4 style="margin: 0; color: #F8FAFC;">📊 Demanda</h4>
                            <p style="margin: 5px 0; font-size: 0.9rem; color: #94A3B8;">
                                {role1 if diff_jobs > 0 else role2} tiene <strong>{abs(diff_jobs)}</strong> ofertas más
                            </p>
                            <p style="margin: 0; font-size: 0.8rem; color: #64748B;">
                                {'Mayor demanda del mercado' if abs(diff_jobs) > 50 else 'Demanda similar'}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_card2:
                        diff_remote = remote1 - remote2
                        st.markdown(f"""
                        <div style="padding: 15px; background: rgba(168, 85, 247, 0.1); border-radius: 8px; border-left: 4px solid #A855F7;">
                            <h4 style="margin: 0; color: #F8FAFC;">🌐 Flexibilidad</h4>
                            <p style="margin: 5px 0; font-size: 0.9rem; color: #94A3B8;">
                                {role1 if diff_remote > 0 else role2} tiene <strong>{abs(diff_remote):.1f}%</strong> más remoto
                            </p>
                            <p style="margin: 0; font-size: 0.8rem; color: #64748B;">
                                {'Más oportunidades remotas' if abs(diff_remote) > 10 else 'Opciones remotas similares'}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_card3:
                        diff_companies = companies1 - companies2
                        st.markdown(f"""
                        <div style="padding: 15px; background: rgba(249, 115, 22, 0.1); border-radius: 8px; border-left: 4px solid #F97316;">
                            <h4 style="margin: 0; color: #F8FAFC;">🏢 Variedad</h4>
                            <p style="margin: 5px 0; font-size: 0.9rem; color: #94A3B8;">
                                {role1 if diff_companies > 0 else role2} tiene <strong>{abs(diff_companies)}</strong> empresas más
                            </p>
                            <p style="margin: 0; font-size: 0.8rem; color: #64748B;">
                                {'Más variedad de empleadores' if abs(diff_companies) > 5 else 'Variedad similar'}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                
                with tab2:
                    st.markdown("#### Análisis de Habilidades Requeridas")
                    
                    # Gráfico de Venn visual
                    col_venn1, col_venn2 = st.columns([2, 1])
                    
                    with col_venn1:
                        # Obtener TODAS las ofertas de cada rol en la base de datos completa
                        df_temp_full = df.copy()
                        df_temp_full['_clean_title'] = df_temp_full['title'].astype(str).str.replace(r'^\s*\([^)]*\)\s*', '', regex=True)
                        
                        # Todas las ofertas de role1 y role2 en la BD completa
                        df_role1_all = df_temp_full[df_temp_full['_clean_title'] == role1]
                        df_role2_all = df_temp_full[df_temp_full['_clean_title'] == role2]
                        
                        # Contar frecuencia real de cada skill en TODAS las ofertas de cada rol
                        skills1_series = df_role1_all['skills'].str.split(', ').explode()
                        skills2_series = df_role2_all['skills'].str.split(', ').explode()
                        
                        # Filtrar skills inválidas (N/A, vacías, etc.)
                        skills1_series = filter_valid_skills(skills1_series)
                        skills2_series = filter_valid_skills(skills2_series)
                        
                        skills1_counts = skills1_series.value_counts()
                        skills2_counts = skills2_series.value_counts()
                        
                        # Top habilidades (máximo 15 combinadas para claridad)
                        all_top_skills = set(list(skills1_counts.head(10).index) + list(skills2_counts.head(10).index))
                        
                        # Dataset para gráfico comparativo con PORCENTAJES (usando todas las ofertas de BD)
                        chart_data = []
                        total_role1_all = len(df_role1_all)
                        total_role2_all = len(df_role2_all)
                        
                        for skill in all_top_skills:
                            count1 = skills1_counts.get(skill, 0)
                            count2 = skills2_counts.get(skill, 0)
                            
                            if count1 > 0:
                                pct1 = (count1 / total_role1_all * 100) if total_role1_all > 0 else 0
                                chart_data.append({
                                    'Habilidad': skill, 
                                    'Rol': role1, 
                                    'Porcentaje': round(pct1, 1),
                                    'Tooltip': f"{count1}/{total_role1_all} ofertas ({pct1:.1f}%)"
                                })
                            if count2 > 0:
                                pct2 = (count2 / total_role2_all * 100) if total_role2_all > 0 else 0
                                chart_data.append({
                                    'Habilidad': skill, 
                                    'Rol': role2, 
                                    'Porcentaje': round(pct2, 1),
                                    'Tooltip': f"{count2}/{total_role2_all} ofertas ({pct2:.1f}%)"
                                })
                        
                        if chart_data:
                            chart_df = pd.DataFrame(chart_data)
                            
                            # Barras agrupadas horizontales con PORCENTAJES
                            chart = alt.Chart(chart_df).mark_bar().encode(
                                y=alt.Y('Habilidad:N', sort='-x', title=''),
                                x=alt.X('Porcentaje:Q', 
                                       title='% de Ofertas que lo Requieren',
                                       scale=alt.Scale(domain=[0, 100])),
                                color=alt.Color('Rol:N',
                                              scale=alt.Scale(range=['#A855F7', '#F97316']),
                                              legend=alt.Legend(title='Rol', orient='top')),
                                yOffset='Rol:N',
                                tooltip=[alt.Tooltip('Habilidad:N'), 
                                        alt.Tooltip('Rol:N'), 
                                        alt.Tooltip('Tooltip:N', title='Detalle')]
                            ).properties(height=450)
                            
                            st.altair_chart(chart, use_container_width=True)
                            st.caption(f"💡 % de TODAS las ofertas en BD: **{role1}** ({total_role1_all} ofertas) vs **{role2}** ({total_role2_all} ofertas). Barras lado a lado = habilidad común.")
                        else:
                            st.info("No hay datos de habilidades para comparar")
                    
                    with col_venn2:
                        st.metric("🤝 Habilidades Comunes", len(common_skills), 
                                 delta=f"{len(common_skills)/len(skills1)*100:.0f}% de {role1}")
                        st.metric(f"🔵 Únicas de {role1}", len(unique_role1))
                        st.metric(f"🟠 Únicas de {role2}", len(unique_role2))
                        
                        st.markdown("---")
                        st.markdown(f"""
                        **💡 Insight:**  
                        {'Fácil transición - muchas skills transferibles' if len(common_skills) > 5 else 
                         'Transición media - requiere aprender nuevas skills' if len(common_skills) > 2 else
                         'Cambio significativo - campos muy diferentes'}
                        """)
                    
                    # Lista detallada de skills
                    st.markdown("#### 📋 Desglose Detallado de Habilidades")
                    col_s1, col_s2, col_s3 = st.columns(3)
                    
                    with col_s1:
                        st.markdown(f"**🤝 Comunes ({len(common_skills)})**")
                        for skill in sorted(list(common_skills))[:10]:
                            st.success(skill, icon="✅")
                        if len(common_skills) > 10:
                            st.caption(f"...y {len(common_skills)-10} más")
                    
                    with col_s2:
                        st.markdown(f"**🔵 Solo {role1} ({len(unique_role1)})**")
                        for skill in sorted(list(unique_role1))[:10]:
                            st.info(skill, icon="ℹ️")
                        if len(unique_role1) > 10:
                            st.caption(f"...y {len(unique_role1)-10} más")
                    
                    with col_s3:
                        st.markdown(f"**🟠 Solo {role2} ({len(unique_role2)})**")
                        for skill in sorted(list(unique_role2))[:10]:
                            st.warning(skill, icon="⚠️")
                        if len(unique_role2) > 10:
                            st.caption(f"...y {len(unique_role2)-10} más")
                
                with tab3:
                    st.markdown("#### 🗺️ Rutas de Carrera Comunes")
                    
                    # Definir rutas de carrera basadas en similitud
                    st.markdown(f"""
                    <div style="padding: 20px; background: rgba(30, 41, 59, 0.6); border-radius: 12px; border: 1px solid #334155;">
                        <h4 style="margin-top: 0;">📍 Tu Posición Actual vs Objetivo</h4>
                        <p style="color: #94A3B8;">Basado en el análisis de {len(df_role1) + len(df_role2)} ofertas del mercado</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("")
                    
                    # Diagrama de ruta
                    col_route1, col_route2, col_route3 = st.columns([1, 2, 1])
                    
                    with col_route1:
                        st.markdown(f"""
                        <div style="text-align: center; padding: 30px; background: linear-gradient(135deg, rgba(6, 182, 212, 0.2), rgba(6, 182, 212, 0.05)); border-radius: 12px; border: 2px solid #06B6D4;">
                            <h3 style="margin: 0;">🎯 {role1}</h3>
                            <p style="color: #94A3B8; margin: 10px 0;">Posición Actual</p>
                            <div style="font-size: 2rem; margin: 10px 0;">👤</div>
                            <p style="color: #64748B; font-size: 0.9rem;">{len(df_role1)} ofertas</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_route2:
                        # Calcular dificultad de transición (para display inicial)
                        skills_to_learn = len(unique_role2)
                        
                        st.markdown(f"""
                        <div style="text-align: center; padding: 20px;">
                            <div style="font-size: 3rem; margin: 20px 0;">→</div>
                            <h4 style="color: #06B6D4;">Generar Plan de Transición</h4>
                            <p style="color: #94A3B8;">{skills_to_learn} habilidades nuevas por aprender</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Generador de Plan IA
                        plan_key = f"plan_{role1}_{role2}"
                        
                        if api_key:
                            if st.button("✨ Generar Estrategia IA", key="btn_transition_plan", use_container_width=True, type="primary"):
                                with st.spinner("🧠 Diseñando tu hoja de ruta personalizada..."):
                                    from insights_engine import InsightsEngine
                                    engine = InsightsEngine(api_key)
                                    # Generar plan usando skills faltantes (unique_role2)
                                    plan = engine.generate_transition_plan(current_role=role1, target_role=role2, missing_skills=list(unique_role2))
                                    st.session_state[plan_key] = plan
                                    st.rerun()
                            
                            if plan_key in st.session_state:
                                st.markdown("---")
                                st.markdown(f"""
                                <div style="
                                    background: rgba(30, 41, 59, 0.6);
                                    border-radius: 12px;
                                    padding: 24px;
                                    border: 1px solid rgba(168, 85, 247, 0.3);
                                    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
                                ">
                                    <div style="color: #E2E8F0; font-family: 'Inter', sans-serif; line-height: 1.6;">
                                        {st.session_state[plan_key]}
                                    </div>
                                    <div style="margin-top: 15px; text-align: right; font-size: 0.8rem; color: #94A3B8;">
                                        Generado por Llama 3.3 • Market Intelligence
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                        else:
                            st.warning("⚠️ Configura tu API Key para generar el plan.")
                    
                    with col_route3:
                        st.markdown(f"""
                        <div style="text-align: center; padding: 30px; background: linear-gradient(135deg, rgba(168, 85, 247, 0.2), rgba(168, 85, 247, 0.05)); border-radius: 12px; border: 2px solid #A855F7;">
                            <h3 style="margin: 0;">🚀 {role2}</h3>
                            <p style="color: #94A3B8; margin: 10px 0;">Objetivo</p>
                            <div style="font-size: 2rem; margin: 10px 0;">🎯</div>
                            <p style="color: #64748B; font-size: 0.9rem;">{len(df_role2)} ofertas</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                with tab4:
                    st.markdown("#### 💰 Comparación Salarial Estimada")
                    
                    st.warning("⚠️ **Nota:** Los rangos salariales son estimaciones basadas en roles típicos del mercado, no datos reales de las ofertas.", icon="ℹ️")
                    
                    # Simulación de salarios basada en rol
                    salary_data = {
                        'Junior Developer': {'min': 30000, 'mid': 45000, 'max': 60000},
                        'Frontend Developer': {'min': 50000, 'mid': 75000, 'max': 100000},
                        'Backend Developer': {'min': 60000, 'mid': 85000, 'max': 110000},
                        'Full Stack Developer': {'min': 70000, 'mid': 95000, 'max': 130000},
                        'DevOps Engineer': {'min': 80000, 'mid': 110000, 'max': 150000},
                        'Data Engineer': {'min': 85000, 'mid': 115000, 'max': 155000},
                        'Machine Learning Engineer': {'min': 90000, 'mid': 130000, 'max': 180000},
                        'Senior Developer': {'min': 90000, 'mid': 120000, 'max': 160000},
                        'Tech Lead': {'min': 100000, 'mid': 140000, 'max': 190000},
                    }
                    
                    # Asignar salarios (con fallback genérico)
                    def get_salary(role):
                        if role in salary_data:
                            return salary_data[role]
                        # Fallback basado en keywords
                        role_lower = role.lower()
                        if 'senior' in role_lower or 'lead' in role_lower:
                            return {'min': 90000, 'mid': 120000, 'max': 160000}
                        elif 'junior' in role_lower:
                            return {'min': 30000, 'mid': 45000, 'max': 60000}
                        else:
                            return {'min': 50000, 'mid': 75000, 'max': 100000}
                    
                    salary1 = get_salary(role1)
                    salary2 = get_salary(role2)
                    
                    # Gráfico comparativo de salarios
                    salary_comparison = pd.DataFrame({
                        'Rol': [role1, role1, role1, role2, role2, role2],
                        'Nivel': ['Mínimo', 'Promedio', 'Máximo'] * 2,
                        'Salario': [salary1['min'], salary1['mid'], salary1['max'], 
                                   salary2['min'], salary2['mid'], salary2['max']]
                    })
                    
                    chart = alt.Chart(salary_comparison).mark_bar().encode(
                        x=alt.X('Nivel:N', title='Nivel de Experiencia'),
                        y=alt.Y('Salario:Q', title='Salario Anual (USD)', axis=alt.Axis(format='$,.0f')),
                        color=alt.Color('Rol:N', scale=alt.Scale(range=['#06B6D4', '#A855F7'])),
                        column=alt.Column('Rol:N', title=''),
                        tooltip=[alt.Tooltip('Rol'), alt.Tooltip('Nivel'), alt.Tooltip('Salario:Q', format='$,.0f')]
                    ).properties(width=250, height=350)
                    
                    st.altair_chart(chart, use_container_width=True)
                    
                    # Métricas de salario
                    col_sal1, col_sal2, col_sal3 = st.columns(3)
                    
                    with col_sal1:
                        avg_diff = salary2['mid'] - salary1['mid']
                        st.metric(
                            "Diferencia Salarial Promedio",
                            f"${abs(avg_diff):,.0f}",
                            delta=f"{role2 if avg_diff > 0 else role1} paga más",
                            delta_color="normal" if avg_diff > 0 else "inverse"
                        )
                    
                    with col_sal2:
                        st.metric(f"💼 Rango {role1}", f"${salary1['min']:,.0f} - ${salary1['max']:,.0f}")
                    
                    with col_sal3:
                        st.metric(f"💼 Rango {role2}", f"${salary2['min']:,.0f} - ${salary2['max']:,.0f}")
                    
                    st.markdown(f"""
                    **📊 Análisis:**
                    - **{role1}** promedio: ${salary1['mid']:,.0f}/año
                    - **{role2}** promedio: ${salary2['mid']:,.0f}/año
                    - Diferencia: {abs((avg_diff/salary1['mid'])*100):.1f}% {'más' if avg_diff > 0 else 'menos'} en {role2 if avg_diff > 0 else role1}
                    """)
                
                # Análisis Comparativo con IA (ahora fuera de tabs, al final)
                st.markdown("---")
                if api_key:
                    st.markdown("### 🤖 Análisis Comparativo con IA")
                    if st.button("🔮 Generar Insights Personalizados", type="primary", use_container_width=True):
                        with st.spinner(f"Analizando {role1} vs {role2} con IA..."):
                            from insights_engine import InsightsEngine
                            insights_engine = InsightsEngine(api_key)
                            
                            # Preparar datos para IA
                            role1_data = {
                                "role1_name": role1,
                                "role1_jobs": len(df_role1),
                                "role1_remote": f"{remote1:.1f}",
                                "role1_skills": ", ".join(list(skills1)[:5])
                            }
                            role2_data = {
                                "role2_name": role2,
                                "role2_jobs": len(df_role2),
                                "role2_remote": f"{remote2:.1f}",
                                "role2_skills": ", ".join(list(skills2)[:5])
                            }
                            
                            comparison = insights_engine.generate_role_comparison_insights(role1_data, role2_data)
                            
                            st.markdown(f"""
                            <div style="padding: 20px; background: rgba(30, 41, 59, 0.6); border-radius: 12px; border-left: 4px solid #06B6D4;">
                                {comparison}
                            </div>
                            """, unsafe_allow_html=True)

# ========================================================================
# PILLAR 2: 🚀 CAREER CENTER
# ========================================================================
elif st.session_state.active_tab == "🚀 Career Center":
    st.markdown("""
    <h1 style="margin: 0; background: linear-gradient(to right, #3b82f6, #06b6d4, #a855f7, #ec4899, #f97316); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">
        Career Center
    </h1>
    """, unsafe_allow_html=True)
    st.markdown("Herramientas para potenciar tu perfil profesional")
    
    # Sub-navigation
    tab_profile, tab_applications = st.tabs(["📝 Perfil & Brechas", "✍️ Solicitudes"])
    
    # --- SUB-TAB 2.1: PERFIL & BRECHAS (CV Analysis) ---
    with tab_profile:
        st.header("📝 Análisis de Brechas en CV")
        
        if not api_key:
            st.warning("⚠️ Por favor ingresa tu API Key de Groq en la barra lateral.")
        elif "rag" not in st.session_state:
            st.warning("⚠️ El motor RAG no está inicializado.")
        else:
            st.markdown("📈 Sube tu CV para analizar brechas de habilidades comparado con roles del mercado.")
            
            # Selection inputs (Full Width)
            st.markdown("Define tu objetivo profesional y obtén un roadmap personalizado")
            
            clean_career_roles = df['title'].dropna().astype(str).str.replace(r'^\s*\([^)]*\)\s*', '', regex=True).unique()
            role = st.selectbox("🎯 Seleccionar Rol Objetivo", options=sorted(clean_career_roles))
            
            # Resume Input
            uploaded_file = st.file_uploader("📄 Subir CV (PDF)", type="pdf")
            resume_text = ""
            
            if uploaded_file:
                try:
                    import pypdf
                    reader = pypdf.PdfReader(uploaded_file)
                    for page in reader.pages:
                        resume_text += page.extract_text()
                    st.success("✅ CV cargado exitosamente")
                except Exception as e:
                    st.error(f"Error al leer el PDF: {e}")
            else:
                resume_text = st.text_area("O pega el texto de tu CV aquí:", height=200)

            # Action Button (Centered)
            st.markdown("---")
            col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
            with col_btn2:
                analyze_btn = st.button("🚀 Analizar Brechas de Habilidades", type="primary", use_container_width=True)

            # LÓGICA DE PERSISTENCIA
            if analyze_btn and resume_text and role:
                st.session_state['analysis_done'] = True
                st.session_state['analysis_role'] = role
                # Forzar re-run para asegurar que todo se guarde si es necesario, 
                # aunque en este flujo lineal suele bastar con actualizar el estado.
            
            # Verificar si se debe reiniciar el análisis si cambia el rol o el texto sería más complejo,
            # por ahora mantenemos simple: Si se da click, se corre. Si ya se corrió, se muestra.
            
            # Analysis Section (Full Width below button)
            if analyze_btn or st.session_state.get('analysis_done', False):
                # Solo re-calculamos si se apretó el botón. Si es persistencia, usamos lo guardado (idealmente)
                # Pero como tu código calcula todo al vuelo, lo meteremos dentro de un bloque que verifique
                # si necesitamos calcular o si podemos re-usar variables.
                # Para simplificar y no re-estructurar todo el bloque gigante, vamos a permitir que se re-ejecute
                # la logica de extracción si tenemos los datos necesarios.
                
                # Sin embargo, para evitar re-calcular la llamada a la IA (que cuesta $$ y tiempo),
                # deberíamos guardar el texto del análisis en session_state.
                
                if analyze_btn: # Si se apretó el botón, calculamos todo de nuevo
                    if resume_text and role:
                        with st.spinner(f"⚡ Analizando tu perfil para el rol de {role}..."):
                            # ... (Lógica de extracción y llamada a IA)
                            # ... (Esta parte sigue igual, solo cambiaremos donde se guarda 'analysis')
                            pass 

                # RE-ESTRUCTURACIÓN:
                # Vamos a mover la lógica de cálculo para que se ejecute SOLO si analyze_btn es True
                # Y guardamos TODO en session_state.
                
                if analyze_btn and resume_text and role:
                     with st.spinner(f"⚡ Analizando tu perfil para el rol de {role}..."):
                        # Get context for the target role
                        role_jobs = df[df['title'] == role]
                        
                        # Filtrar y limpiar habilidades: eliminar n/a, vacíos, y nulos
                        all_role_skills_raw = role_jobs['skills'].str.split(', ').explode()
                        all_role_skills = filter_valid_skills(all_role_skills_raw)
                        
                        top_role_skills = all_role_skills.value_counts().head(20)
                        market_skills_list = top_role_skills.index.tolist()
                        
                        # LOGICA DE HABILIDADES SINTETICAS
                        is_synthetic = False
                        if not market_skills_list and api_key:
                            # Si no hay skills, generamos sintéticos
                            is_synthetic = True
                            st.toast("⚠️ Datos de habilidades no encontrados. Generando perfil sintético con IA...", icon="🤖")
                            synthetic_skills = st.session_state.rag.infer_skills_from_title(role)
                            market_skills_list = [s.strip() for s in synthetic_skills.split(',')]
                            # Actualizamos market_skills para el contexto del prompt
                            market_skills = synthetic_skills
                        else:
                            market_skills = ", ".join(market_skills_list)
                        
                        market_context = f"Rol Objetivo: {role}. Top Habilidades del Mercado (por frecuencia): {market_skills}. Total de ofertas de {role}: {len(role_jobs)}"
                        if is_synthetic:
                             market_context += " (NOTA: Las habilidades han sido inferidas por IA debido a falta de datos explícitos en las ofertas)."
                        
                        # Get AI analysis
                        if api_key:
                            analysis = st.session_state.rag.analyze_resume_gap(resume_text, market_context)
                        else:
                            analysis = "⚠️ Por favor configura tu API Key de Groq para obtener el análisis detallado."
                        
                        # Guardar en session state
                        st.session_state['last_analysis'] = analysis
                        st.session_state['last_role_jobs_count'] = len(role_jobs)
                        st.session_state['last_market_skills_list'] = market_skills_list
                        st.session_state['last_is_synthetic'] = is_synthetic
                
                # RECUPERAR DATOS (Ya sea recién calculados o guardados)
                if 'last_analysis' in st.session_state:
                    analysis = st.session_state['last_analysis']
                    market_skills_list = st.session_state['last_market_skills_list']
                    role_jobs_count = st.session_state['last_role_jobs_count'] # Usar nombre diferente para no confundir
                    is_synthetic = st.session_state['last_is_synthetic']
                    
                    # IMPROVED: Extract skills from resume text using regex and word matching
                    # Esta parte es rápida, se puede re-ejecutar sin problemas para mantener la interactividad
                    import re
                        
                    # Normalize resume text to lowercase for matching
                    resume_lower = resume_text.lower()
                    
                    # Extract skills from resume by looking for common tech keywords
                    resume_skills_lower = set()
                    
                    # Common tech skills patterns to search for
                    common_skills = [
                        'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'ruby', 'php', 'go', 'rust', 'swift', 'kotlin',
                        '.net', 'asp.net', 'dotnet', 'entity framework', 'blazor', 'xamarin',
                        'react', 'angular', 'vue', 'node', 'django', 'flask', 'spring', 'express',
                        'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch', 'sql server',
                        'docker', 'kubernetes', 'aws', 'azure', 'gcp', 'terraform',
                        'git', 'linux', 'bash', 'ci/cd', 'jenkins', 'github', 'gitlab',
                        'machine learning', 'deep learning', 'tensorflow', 'pytorch', 'scikit-learn',
                        'html', 'css', 'sass', 'bootstrap', 'tailwind',
                        'rest', 'api', 'graphql', 'websocket', 'microservices',
                        'agile', 'scrum', 'jira', 'confluence'
                    ]
                    
                    # Check for each skill in the resume text
                    for skill in common_skills:
                        if re.search(r'\b' + re.escape(skill) + r'\b', resume_lower):
                            resume_skills_lower.add(skill)
                    
                    # Also extract skills from market list that appear in resume
                    # Filtrar habilidades del mercado (ya deberían estar limpias, pero por seguridad)
                    market_skills_lower = set([
                        s.lower().strip() 
                        for s in market_skills_list 
                        if s and s.strip() and s.lower() not in ['n/a', 'na']
                    ])
                    
                    # Find what market skills are in the resume
                    for skill in market_skills_lower:
                        if re.search(r'\b' + re.escape(skill) + r'\b', resume_lower):
                            resume_skills_lower.add(skill)
                    
                    matching_skills = resume_skills_lower.intersection(market_skills_lower)
                    match_score = (len(matching_skills) / len(market_skills_lower) * 100) if len(market_skills_lower) > 0 else 0
                        
                    # === RESULTADOS DE ANÁLISIS ===
                    
                    # 1. Dashboard de Métricas (Top)
                    st.markdown("### 📊 Resultados del Análisis")
                    
                    # Mostrar advertencia si se usaron datos sintéticos
                    if len(market_skills_lower) == 0:
                         # Esto solo pasa si falló incluso la generación sintética
                         st.warning(f"⚠️ No se pudieron determinar las habilidades para **'{role}'**.", icon="⚠️")
                    elif is_synthetic:
                         st.info(f"💡 **Nota:** Las habilidades para **'{role}'** han sido inferidas por IA basándose en estándares de la industria, ya que las ofertas actuales no tenían datos suficientes.", icon="🤖")
                    
                    col_res1, col_res2, col_res3 = st.columns([1, 2, 1])
                    
                    with col_res1:
                        st.markdown(f"""
                        <div style="text-align: center; padding: 20px; background: rgba(30, 41, 59, 0.6); border-radius: 10px; border: 1px solid #334155;">
                            <h2 style="margin: 0; color: {'#06B6D4' if match_score > 70 else '#F97316' if match_score > 40 else '#EF4444'};">{match_score:.0f}%</h2>
                            <p style="margin: 0; color: #94A3B8; font-size: 0.9rem;">Match Score</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_res3:
                        st.markdown(f"""
                        <div style="text-align: center; padding: 20px; background: rgba(30, 41, 59, 0.6); border-radius: 10px; border: 1px solid #334155;">
                            <h2 style="margin: 0; color: #F8FAFC;">{len(matching_skills)}/{len(market_skills_lower)}</h2>
                            <p style="margin: 0; color: #94A3B8; font-size: 0.9rem;">Skills Encontradas</p>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("") # Spacing
                    
                    st.markdown("") # Spacing
                    
                    # 2. Análisis Detallado de IA (Visualmente Mejorado)
                    st.markdown("#### 🤖 Análisis Detallado de IA")
                    
                    if api_key:
                        import re
                            
                        # Helper para convertir MD básico a HTML
                        def md_to_html(text):
                            if not text: return ""
                            text = text.replace("<", "&lt;").replace(">", "&gt;")
                            text = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', text)
                            text = text.replace('\n', '<br>')
                            text = text.replace('<br>- ', '<br>• ')
                            return text

                        # NUEVA LÓGICA DE PARSING BASADA EN BLOQUES
                        # 1. Encontrar todos los encabezados y sus posiciones
                        # Pattern: Salto de linea + markup (## o ###) + texto + salto de linea
                        headers = list(re.finditer(r'(?:^|\n)(#{1,4})\s+(.*?)(?:\n|$)', analysis))
                        
                        sections = {
                            "fortalezas": [],
                            "brechas": [],
                            "recomendacion": []
                        }
                        
                        # Si no hay encabezados, todo es un solo bloque
                        if not headers:
                            sections["fortalezas"].append(analysis) # Fallback
                        else:
                            for i, match in enumerate(headers):
                                title = match.group(2).strip().lower() # El texto del título
                                start = match.end() # Donde termina el título
                                
                                # El final de este bloque es el inicio del siguiente encabezado, o el final del texto
                                end = headers[i+1].start() if i + 1 < len(headers) else len(analysis)
                                
                                content = analysis[start:end].strip()
                                
                                # Clasificar el bloque según palabras clave en el TITULO
                                if any(x in title for x in ['fortalezas', 'strength', 'puntos fuertes', 'coinciden']):
                                    sections["fortalezas"].append(content)
                                elif any(x in title for x in ['brechas', 'gap', 'missing', 'faltantes', 'mejora', 'debilidades']):
                                    sections["brechas"].append(content)
                                elif any(x in title for x in ['recomendaci', 'plan', 'action', 'consejo', 'sugerencia']):
                                    sections["recomendacion"].append(content)
                                # Ignoramos "Nivel de Match" u otros no clasificados para limpiar la vista
                        
                        # Unir contenidos si hubo múltiples bloques del mismo tipo
                        content_fort = "\n\n".join(sections["fortalezas"])
                        content_brech = "\n\n".join(sections["brechas"])
                        content_rec = "\n\n".join(sections["recomendacion"])
                        
                        # Renderizar Tarjetas
                        # 1. Fortalezas
                        if content_fort:
                            st.markdown(f"""
                            <div style="padding: 20px; background: rgba(20, 83, 45, 0.2); border-radius: 10px; border: 1px solid #22c55e; margin-bottom: 15px;">
                                <h4 style="color: #4ade80; margin-top: 0; display: flex; align-items: center; gap: 10px;">
                                    <span>✅</span> Fortalezas del Perfil
                                </h4>
                                <div style="color: #dcfce7; font-size: 0.95rem; line-height: 1.5;">
                                    {md_to_html(content_fort)}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # 2. Brechas
                        if content_brech:
                            st.markdown(f"""
                            <div style="padding: 20px; background: rgba(124, 45, 18, 0.2); border-radius: 10px; border: 1px solid #fb923c; margin-bottom: 15px;">
                                <h4 style="color: #fb923c; margin-top: 0; display: flex; align-items: center; gap: 10px;">
                                    <span>⚠️</span> Áreas de Mejora
                                </h4>
                                <div style="color: #ffedd5; font-size: 0.95rem; line-height: 1.5;">
                                    {md_to_html(content_brech)}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # 3. Recomendaciones
                        if content_rec:
                            st.markdown(f"""
                            <div style="padding: 20px; background: rgba(30, 58, 138, 0.2); border-radius: 10px; border: 1px solid #60a5fa; margin-bottom: 15px;">
                                <h4 style="color: #60a5fa; margin-top: 0; display: flex; align-items: center; gap: 10px;">
                                    <span>💡</span> Plan de Acción
                                </h4>
                                <div style="color: #dbeafe; font-size: 0.95rem; line-height: 1.5;">
                                    {md_to_html(content_rec)}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Fallback si todo falló (ej. sin headers claros) y no se extrajo nada pero hay texto
                        if not content_fort and not content_brech and not content_rec and analysis:
                            st.markdown(f"""
                            <div style="padding: 25px; background: rgba(30, 41, 59, 0.6); border-radius: 12px; border-left: 5px solid #A855F7; margin-bottom: 20px;">
                                <div style="font-family: 'Source Sans Pro', sans-serif; font-size: 1.05rem; line-height: 1.6; color: #E2E8F0;">
                                    {md_to_html(analysis)}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                    else:
                        st.warning("Configura tu API Key para ver el análisis detallado de IA.")
                    
                    st.markdown("") # Spacing

                    # 3. Desglose Visual de Habilidades
                    col_match, col_missing = st.columns(2)
                    
                    with col_match:
                        st.markdown("#### ✅ Habilidades Coincidentes")
                        if matching_skills:
                            for skill in sorted(matching_skills):
                                st.success(skill.title(), icon="✅")
                        else:
                            st.info("No se encontraron coincidencias directas")
                    
                    with col_missing:
                        st.markdown("#### ❌ Habilidades Faltantes")
                        missing_skills = market_skills_lower - resume_skills_lower
                        if len(market_skills_lower) == 0:
                            st.warning("No se pudieron extraer habilidades del rol seleccionado. Verifica que existan ofertas con habilidades válidas.")
                        elif missing_skills:
                            for skill in sorted(list(missing_skills)[:10]):  # Top 10 faltantes
                                st.error(skill.title(), icon="❌")
                        else:
                            st.success("¡Tienes todas las habilidades clave!")
                    
                    # 4. Recomendaciones de Ruta de Aprendizaje
                    st.markdown("---")
                    st.markdown("### 🎓 Ruta de Aprendizaje Recomendada")
                    
                    if missing_skills:
                        st.markdown(f"Para ser competitivo en el rol de **{role}**, enfócate en estas habilidades:")
                        
                        col_learn1, col_learn2 = st.columns(2)
                        
                        # Mostrar top habilidades faltantes con recursos
                        for i, skill in enumerate(sorted(list(missing_skills))[:6]):
                            with (col_learn1 if i % 2 == 0 else col_learn2):
                                st.markdown(f"""
                                <div style="padding: 10px; margin-bottom: 10px; background: rgba(30, 41, 59, 0.4); border-radius: 6px; border-left: 3px solid #F97316;">
                                    <strong>{i+1}. {skill.title()}</strong><br>
                                    <span style="font-size: 0.85rem; color: #94A3B8;">⏱️ 2-4 semanas | 📚 <a href="https://coursera.org/search?query={skill}" target="_blank" style="color: #A855F7;">Recursos</a></span>
                                </div>
                                """, unsafe_allow_html=True)
                        
                        if api_key and st.button(f"✨ Generar Plan Personalizado para {role}"):
                            with st.spinner("La IA está creando tu ruta de aprendizaje personalizada..."):
                                # Prompt simple para ruta de aprendizaje
                                from langchain_core.prompts import PromptTemplate
                                from langchain_groq import ChatGroq
                                
                                llm = ChatGroq(api_key=api_key, model="llama-3.3-70b-versatile")
                                path_prompt = PromptTemplate.from_template("""
                                Crea una ruta de aprendizaje de 4 pasos para un desarrollador que conoce {resume_skills} pero necesita aprender {missing_skills} para un rol de {role}.
                                Para cada paso, proporciona una breve descripción y tiempo estimado.
                                """)
                                
                                chain = path_prompt | llm
                                path_response = chain.invoke({
                                    "resume_skills": ", ".join(list(resume_skills_lower)[:10]),
                                    "missing_skills": ", ".join(list(missing_skills)[:5]),
                                    "role": role
                                })
                                
                                st.info(path_response.content)
                else:
                    st.error("⚠️ Por favor proporciona el texto del CV y selecciona al menos un rol.")
    
    # --- SUB-TAB 2.2: SOLICITUDES (Career Coach) ---
    with tab_applications:
        st.header("Asistente de Aplicaciones")
        
        if not api_key:
            st.warning("⚠️ Configura tu GOOGLE_API_KEY en el sidebar para usar el Asistente.")
        else:
            col_coach1, col_coach2 = st.columns([1, 1])
            
            with col_coach1:
                st.subheader("1. Tu Perfil")
                
                # File Uploader
                uploaded_cv = st.file_uploader("📂 Subir CV (PDF)", type="pdf", key="coach_cv_upload")
                cv_text_coach = ""
                
                if uploaded_cv:
                    try:
                        import pypdf
                        reader = pypdf.PdfReader(uploaded_cv)
                        for page in reader.pages:
                            cv_text_coach += page.extract_text()
                        st.success("✅ CV cargado exitosamente")
                        with st.expander("Ver texto extraído"):
                            st.text(cv_text_coach[:500] + "...")
                    except Exception as e:
                        st.error(f"Error al leer PDF: {e}")
                
                # Manual fallback
                if not cv_text_coach:
                    cv_text_coach = st.text_area("O pega el texto de tu CV aquí:", height=150, help="Copia y pega el contenido si no subes un PDF.")
                
            with col_coach2:
                st.subheader("2. El Trabajo")
                company_name = st.text_input("🏢 Empresa", placeholder="Ej: Google, Spotify...")
                job_title = st.text_input("💼 Puesto", placeholder="Ej: Senior Python Engineer")
                job_desc = st.text_area("📋 Descripción de la Oferta", height=130, placeholder="Pega aquí los requisitos...")
            st.markdown("---")
            
            tab_cover, tab_interview = st.tabs(["📝 Carta de Presentación", "🎤 Preparación Entrevista"])
            
            # Tab 1: Cover Letter
            with tab_cover:
                st.markdown("##### ✍️ Generador de Carta")
                if st.button("✨ Redactar Carta de Presentación", type="primary", use_container_width=True):
                    if cv_text_coach and job_desc and company_name and job_title:
                        with st.spinner("🤖 La IA está redactando tu carta en español..."):
                            try:
                                from agents.career_coach import CareerCoach
                                coach = CareerCoach(api_key)
                                letter = coach.generate_cover_letter(cv_text_coach, job_desc, company_name, job_title)
                                
                                st.subheader("Carta Generada:")
                                st.markdown(f"""
                                <div style="background: white; color: black; padding: 40px; border-radius: 8px; font-family: 'Georgia', serif; line-height: 1.6; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                                    {letter.replace(chr(10), '<br>')}
                                </div>
                                """, unsafe_allow_html=True)
                                
                                st.download_button(
                                    label="📥 Descargar Carta (.txt)",
                                    data=letter,
                                    file_name=f"Carta_Presentacion_{company_name}.txt",
                                    mime="text/plain"
                                )
                            except Exception as e:
                                st.error(f"Error: {e}")
                    else:
                        st.warning("⚠️ Por favor completa todos los campos (CV, Empresa, Puesto, Descripción)")

            # Tab 2: Interview Prep
            with tab_interview:
                if st.button("🎤 Simular Entrevista", type="primary", use_container_width=True):
                    if job_desc and job_title:
                        with st.spinner("🤔 Analizando puesto para generar preguntas..."):
                            try:
                                from agents.career_coach import CareerCoach
                                coach = CareerCoach(api_key)
                                questions = coach.generate_interview_questions(job_desc, job_title)
                                
                                st.markdown(questions)
                            except Exception as e:
                                st.error(f"Error: {e}")
                    else:
                        st.warning("⚠️ Necesitamos al menos el Título del Puesto y la Descripción.")

# ========================================================================
# PILLAR 3: 🤖 AI LAB
# ========================================================================
elif st.session_state.active_tab == "🤖 AI Lab":
    st.markdown("""
    <h1 style="margin: 0; background: linear-gradient(to right, #3b82f6, #06b6d4, #a855f7, #ec4899, #f97316); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">
        AI Lab
    </h1>
    """, unsafe_allow_html=True)
    st.markdown("Tus asistentes inteligentes para búsqueda proactiva")
    
    # Sub-navigation
    tab_hunter, tab_chat = st.tabs(["🕵️ Investigador", "💬 Chat RAG"])
    
    # --- SUB-TAB 3.1: INVESTIGADOR (The Hunter) ---
    with tab_hunter:
        st.header("🕵️ Agente Investigador (The Hunter)")
        st.markdown("Agente autónomo que navega la web en busca de oportunidades fuera del radar.")
        
        if not api_key:
            st.warning("⚠️ Configura tu GOOGLE_API_KEY en el sidebar para usar el Investigador.")
        else:
            st.info("💡 Este agente usa DuckDuckGo para buscar en tiempo real empresas y ofertas recientes.")
            
            research_task = st.text_area(
                "Misión de Investigación", 
                value="Encuentra 3 startups en España que estén contratando Python Developers y ofrezcan trabajo remoto.",
                height=100
            )
            
            if st.button("🚀 Lanzar Agente", type="primary"):
                with st.status("🕵️ Investigando...", expanded=True) as status:
                    try:
                        from agents.researcher import ResearcherAgent
                        
                        st.write("🧠 Planificando estrategia de búsqueda...")
                        agent = ResearcherAgent(api_key)
                        
                        st.write("🌐 Navegando por la web...")
                        report = agent.run(research_task)
                        
                        status.update(label="✅ Investigación Completada", state="complete", expanded=False)
                        
                        # Guardar reporte en session_state
                        st.session_state['last_research_report'] = report
                        
                    except ImportError as e:
                        st.error(f"❌ Faltan dependencias o error de importación: {e}")
                        st.info("Intenta instalar con: `pip install -r requirements.txt`")
                    except Exception as e:
                        st.error(f"Error durante la investigación: {e}")
            
            # Mostrar último reporte si existe (siempre visible)
            if 'last_research_report' in st.session_state and st.session_state['last_research_report']:
                st.markdown("---")
                st.subheader("📋 Última Investigación")
                st.markdown(f"""
                <div style="background: rgba(15, 23, 42, 0.6); padding: 20px; border-radius: 10px; border: 1px solid #334155;">
                    {st.session_state['last_research_report']}
                </div>
                """, unsafe_allow_html=True)
    
    # --- SUB-TAB 3.2: CHAT RAG ---
    with tab_chat:
        st.header("💬 Chat con los Datos del Mercado")
        
        if not api_key:
            st.warning("⚠️ Por favor ingresa tu clave API de Groq en la barra lateral para usar el Chat.")
        elif "rag" not in st.session_state:
            st.warning("⚠️ Motor RAG no inicializado.")
        else:
            # === INFORMACIÓN DE SINCRONIZACIÓN AUTOMÁTICA ===
            if "rag_last_sync" in st.session_state:
                sync_time = st.session_state.rag_last_sync.strftime('%Y-%m-%d %H:%M:%S')
                st.info(f"ℹ️ **Sincronización Automática Activa**: El RAG se actualiza automáticamente cuando hay nuevos datos. Última sincronización: {sync_time}")
            
            # CSS para hacer el input sticky (fijo en la parte inferior)
            st.markdown("""
            <style>
            /* Hacer que el chat input se mantenga fijo en la parte inferior */
            .stChatInput {
                position: sticky !important;
                bottom: 0 !important;
                background: var(--background-color) !important;
                z-index: 999 !important;
                padding: 1rem 0 !important;
            }
            </style>
            """, unsafe_allow_html=True)
            
            # Preguntas Sugeridas
            st.subheader("💡 Preguntas Sugeridas")
            col_q1, col_q2, col_q3 = st.columns(3)
            
            suggested_questions = [
                "¿Cuáles son las skills más demandadas para Backend Engineer?",
                "¿Qué empresas buscan desarrolladores Senior?",
                "¿Cuál es la tendencia de vacantes de Python en las últimas semanas?"
            ]
            
            with col_q1:
                if st.button(suggested_questions[0], use_container_width=True, key="q1"):
                    if "messages" not in st.session_state:
                        st.session_state.messages = []
                    st.session_state.pending_question = suggested_questions[0]
            with col_q2:
                if st.button(suggested_questions[1], use_container_width=True, key="q2"):
                    if "messages" not in st.session_state:
                        st.session_state.messages = []
                    st.session_state.pending_question = suggested_questions[1]
            with col_q3:
                if st.button(suggested_questions[2], use_container_width=True, key="q3"):
                    if "messages" not in st.session_state:
                        st.session_state.messages = []
                    st.session_state.pending_question = suggested_questions[2]
            
            # Botón de Limpiar Historial
            if st.button("🗑️ Limpiar Historial de Chat", key="clear_chat"):
                st.session_state.messages = []
                st.rerun()
            
            # Chat History - Mostrar TODOS los mensajes
            if "messages" not in st.session_state:
                st.session_state.messages = []

            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            # Chat Input - SIEMPRE AL FINAL (se procesa primero para que quede abajo)
            # Procesar pregunta pendiente de botones sugeridos
            if "pending_question" in st.session_state and st.session_state.pending_question:
                pending_prompt = st.session_state.pending_question
                st.session_state.pending_question = None  # Clear immediately
                
                # Añadir mensaje del usuario
                st.session_state.messages.append({"role": "user", "content": pending_prompt})
                
                # Procesar respuesta
                try:
                    chain = st.session_state.rag.get_qa_chain()
                    response = chain.invoke({"input": pending_prompt})
                    answer = response['answer']
                    
                    # Count sources
                    context_docs = response.get('context', [])
                    source_count = len(context_docs)
                    
                    # Format and save response
                    formatted_answer = f"{answer}\n\n---\n*Basado en {source_count} vacantes relevantes*"
                    st.session_state.messages.append({"role": "assistant", "content": formatted_answer})
                except Exception as e:
                    error_msg = f"Error: {e}"
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
                
                # Rerun para mostrar todo el historial actualizado
                st.rerun()
            
            if prompt := st.chat_input("Pregunta sobre habilidades, empresas, tendencias..."):
                # Añadir mensaje del usuario
                st.session_state.messages.append({"role": "user", "content": prompt})
                
                # Procesar respuesta en background
                try:
                    chain = st.session_state.rag.get_qa_chain()
                    response = chain.invoke({"input": prompt})
                    answer = response['answer']
                    
                    # Count sources
                    context_docs = response.get('context', [])
                    source_count = len(context_docs)
                    
                    # Format and save response
                    formatted_answer = f"{answer}\n\n---\n*Basado en {source_count} vacantes relevantes*"
                    st.session_state.messages.append({"role": "assistant", "content": formatted_answer})
                except Exception as e:
                    error_msg = f"Error: {e}"
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
                
                # Rerun para mostrar todo el historial actualizado
                st.rerun()
    


# ========================================================================
# PILLAR 4: 📖 INFO
# ========================================================================
elif st.session_state.active_tab == "📖 Info":
    st.header("📖 Acerca de Talentify")
    
    st.markdown("""
    ### 🎯 Resumen del Proyecto
    **Talentify** es una plataforma de inteligencia de mercado laboral potenciada por IA que ayuda a desarrolladores
    a entender tendencias de contratación en tecnología a través de análisis de datos en tiempo real y búsqueda semántica.
    """)
    
    col_about1, col_about2 = st.columns(2)
    
    with col_about1:
        st.subheader("✨ Características Principales")
        st.markdown("""
        - **Scraping en Tiempo Real**: 4 APIs de empleos (RemoteOK, Arbeitnow, etc.)
        - **Búsqueda Semántica**: RAG con ChromaDB + embeddings de HuggingFace
        - **Insights de IA**: Análisis de mercado potenciado por LLM (Groq)
        - **Coincidencia de CV**: Análisis de brechas para planificación de carrera
        - **Visualizaciones Interactivas**: Gráficos dinámicos con Altair
        """)
    
    with col_about2:
        st.subheader("🏗️ Arquitectura")
        st.markdown("""
        **Backend:**
        - Python 3.12
        - Streamlit (Framework UI)
        - MongoDB Atlas (Almacenamiento Persistente)
        - ChromaDB (Base de Datos Vectorial)
        
        **IA/ML:**
        - LangChain (Orquestación)
        - Groq API (LLM - Llama 3.3 70B)
        - HuggingFace (Embeddings)
        
        **Datos:**
        - BeautifulSoup (Scraping)
        - Pandas (Procesamiento)
        - Altair (Visualización)
        """)
    
    st.subheader("📊 Diagrama del Sistema")
    st.code("""
    ┌─────────────┐
    │  APIs de Empleos   │  (RemoteOK, Arbeitnow, Findwork, The Muse)
    └──────┬──────┘
           │ Scrape
           ▼
    ┌─────────────┐
    │   Scraper   │  (scraper.py)
    └──────┬──────┘
           │
           ├──────────────────┐
           ▼                  ▼
    ┌─────────────┐    ┌─────────────┐
    │  MongoDB    │    │  ChromaDB   │  (Embeddings Vectoriales)
    │  (BD Empleos)  │    │   (RAG)     │
    └──────┬──────┘    └──────┬──────┘
           │                  │
           └────────┬─────────┘
                    ▼
             ┌─────────────┐
             │  Streamlit  │  (Dashboard UI)
             │   + Groq    │  (Análisis IA)
             └─────────────┘
    """, language="text")
    
    st.subheader("🚀 Características Implementadas")
    
    features_df = pd.DataFrame({
        "Característica": [
            "Scraping de Empleos en Tiempo Real",
            "Persistencia MongoDB",
            "Búsqueda Vectorial (RAG)",
            "Interfaz de Chat IA",
            "Análisis de Brechas de CV",
            "Notificaciones Dinámicas de Mercado",
            "Comparación de Roles con Gráficos",
            "Filtros Avanzados",
            "UI Tema Oscuro Glassmorphism",
            "Diseño Responsivo"
        ],
        "Estado": ["✅"] * 10,
        "Tecnología": [
            "BeautifulSoup, Requests, 6 APIs",
            "PyMongo, MongoDB Atlas",
            "ChromaDB, HuggingFace (optimizado)",
            "LangChain, Groq (Llama 3.1 8B)",
            "LLM + Búsqueda Vectorial",
            "Análisis en tiempo real, rotación",
            "Altair, Porcentajes DB-wide",
            "Componentes Streamlit",
            "CSS Personalizado + Animaciones",
            "Columnas Streamlit, Sticky Chat"
        ]
    })
    
    st.dataframe(features_df, use_container_width=True, hide_index=True)
    

    # Registro de Cambios y Hoja de Ruta
    col_log1, col_log2 = st.columns(2)
    
    with col_log1:
        st.subheader("📋 Registro de Cambios")
        with st.expander("v1.2.0 - Optimizaciones y UX (Dic 2024)", expanded=True):
            st.markdown("""
            - ✨ **Nuevo**: Banner de notificaciones dinámicas de mercado
            - 📈 **Mejora**: Gráficos de skills con porcentajes DB-wide
            - ⚡ **Optimización**: RAG con 60% menos tokens (k=20 docs)
            - 🧹 **Limpieza**: Eliminado tab Monitor, filtros más limpios
            - 💬 **UX**: Chat input sticky, investigador siempre visible
            """)
        with st.expander("v1.0.0 - Lanzamiento Inicial"):
            st.markdown("""
            - ✅ **Core**: Scraping en tiempo real de 6 APIs
            - ✅ **IA**: Motor RAG con ChromaDB y Groq
            - ✅ **UI**: Tema Oscuro con Glassmorphism
            - ✅ **Viz**: Gráficos Interactivos Altair
            - ✅ **Nuevo**: Comparación de Roles y Rutas de Aprendizaje
            """)
            
    with col_log2:
        st.subheader("🗺️ Hoja de Ruta")
        with st.expander("Actualizaciones Futuras", expanded=True):
            st.markdown("""
            - 🔄 **Q1 2025**: Alertas automáticas de correo diarias
            - 🌐 **Q1 2025**: Soporte multi-idioma (ES/EN)
            - 📱 **Q2 2025**: Versión PWA responsiva para móviles
            - 🤝 **Q2 2025**: Integración directa con LinkedIn
            """)

# ========================================================================
# FOOTER
# ========================================================================
st.markdown("---")

st.markdown("""
<div style="text-align: center; padding: 20px; color: #64748b; font-size: 0.85rem;">
    <strong>Talentify v1.0</strong><br>
    Powered by Llama 3.3 (Groq) · Built with Streamlit · Open Source
</div>
""", unsafe_allow_html=True)

# Footer with social links
col_f1, col_f2, col_f3, col_f4 = st.columns(4)

with col_f1:
    st.markdown("**🔗 Enlaces**")
    st.caption("[GitHub Repo](https://github.com/yourusername/talentify)")

with col_f2:
    st.markdown("**🛠️ Tecnología**")
    st.caption("LangChain · ChromaDB")
    st.caption("Groq API · HuggingFace")

with col_f3:
    st.markdown("**📊 Fuentes de Datos**")
    st.caption("RemoteOK · Arbeitnow")
    st.caption("Findwork · The Muse")

with col_f4:
    st.markdown("**👨‍💻 Desarrollador**")
    st.caption("Diego Borges Salces")
    st.caption("[GitHub](https://github.com/Atlaros) | [LinkedIn](https://www.linkedin.com/in/diego-silvestre-borges-salces/)")

st.markdown('</div>', unsafe_allow_html=True)


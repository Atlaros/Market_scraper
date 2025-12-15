#!/usr/bin/env python3
"""
Script de scraping automático para Market Scraper.
Ejecuta scraping de APIs y guarda en MongoDB.
Diseñado para ser ejecutado por cron cada 12 horas.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

# Añadir directorio del proyecto al path
project_dir = Path(__file__).parent
sys.path.insert(0, str(project_dir))

from database import DatabaseManager
from scraper import MarketScraper
from rag_engine import RAGProvider
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

def log(message):
    """Log con timestamp"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{timestamp}] {message}")

def main():
    log("=" * 60)
    log("🚀 Iniciando scraping automático")
    log("=" * 60)
    
    # 1. Conectar a MongoDB
    mongo_uri = os.getenv("MONGO_URI")
    if not mongo_uri:
        log("❌ ERROR: MONGO_URI no configurado en .env")
        sys.exit(1)
    
    try:
        db = DatabaseManager(mongo_uri)
        log(f"✅ Conectado a MongoDB ({db.get_job_count()} ofertas actuales)")
    except Exception as e:
        log(f"❌ ERROR conectando a MongoDB: {e}")
        sys.exit(1)
    
    # 2. Inicializar RAG Provider (para inferencia de skills)
    groq_api_key = os.getenv("GROQ_API_KEY")
    llm_provider = None
    
    if groq_api_key:
        try:
            llm_provider = RAGProvider(groq_api_key)
            log("✅ RAG Provider inicializado (inferencia de skills habilitada)")
        except Exception as e:
            log(f"⚠️  RAG Provider falló: {e} (continuando sin inferencia)")
    else:
        log("ℹ️  GROQ_API_KEY no configurado (sin inferencia de skills)")
    
    # 3. Configurar scraper
    jobs_per_source = 800  # Ajustable según necesidad
    log(f"📊 Configuración: {jobs_per_source} jobs por fuente API")
    
    scraper = MarketScraper(
        db_manager=db,
        use_real_data=True,
        llm_provider=llm_provider
    )
    
    # 4. Ejecutar scraping
    log("🌐 Iniciando scraping de APIs reales...")
    
    try:
        df = scraper.scrape_jobs(jobs_per_source)
        
        if df.empty:
            log("⚠️  No se obtuvieron ofertas (revisar APIs)")
            sys.exit(1)
        
        log(f"✅ Scraping completado: {len(df)} ofertas únicas")
        
        # Verificar skills inferidas
        if 'skills_inferred' in df.columns:
            inferidas = (df['skills_inferred'] == True).sum()
            if inferidas > 0:
                log(f"🤖 Skills inferidas con IA: {inferidas} ofertas ({inferidas/len(df)*100:.1f}%)")
        
        # Estadísticas
        total_db = db.get_job_count()
        log(f"📈 Total en base de datos: {total_db} ofertas")
        
    except Exception as e:
        log(f"❌ ERROR durante scraping: {e}")
        import traceback
        log(traceback.format_exc())
        sys.exit(1)
    
    # 5. Cerrar conexión
    db.close()
    
    log("=" * 60)
    log("✅ Scraping automático completado exitosamente")
    log("=" * 60)

if __name__ == "__main__":
    main()

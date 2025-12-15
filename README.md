# 🤖 Talentify - Market Scraper & RAG Agent

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=for-the-badge&logo=mongodb&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-AI-orange?style=for-the-badge)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)

**Plataforma de inteligencia de mercado laboral que agrega datos en tiempo real, proporciona análisis con IA y ayuda a desarrolladores a cerrar brechas de habilidades.**

---

## 📋 Información del Proyecto

| Campo | Descripción |
|-------|-------------|
| **Nombre** | Talentify - Market Scraper & RAG Agent |
| **Versión** | 1.0.0 |
| **Autor** | Jorge Borges |
| **Fecha** | Diciembre 2024 |
| **Licencia** | MIT |
| **Estado** | ✅ Producción |

---

## 🎯 Descripción General

Talentify es una plataforma de inteligencia de mercado laboral que:

1. **Agrega** ofertas de empleo en tiempo real desde 6 APIs públicas
2. **Analiza** tendencias del mercado, demanda de skills y distribución salarial con IA
3. **Almacena** datos persistentemente en MongoDB Atlas para análisis histórico
4. **Empodera** a usuarios con chat RAG para consultar datos del mercado en lenguaje natural
5. **Compara** roles y genera rutas de carrera personalizadas

---

## ✨ Características Principales

### 🔍 Búsqueda Inteligente de Empleos

- Agregación en tiempo real de múltiples APIs
- Filtros avanzados: salario, fecha, remoto, stack tecnológico
- Búsqueda semántica más allá de coincidencias exactas

### 📊 Dashboard de Analytics

- Visualizaciones interactivas con Altair
- Análisis de mercado generado por IA (Llama 3.3)
- Comparación lado a lado de roles
- **Granularidad Adaptativa**: Tendencias diarias, semanales, mensuales o trimestrales automáticas

### 🧠 Asistente RAG

- Chat con datos del mercado en lenguaje natural
- Respuestas contextuales basadas en embeddings vectoriales (ChromaDB)
- Citación de fuentes en cada respuesta

### 📝 Career Center

- Análisis de brechas de CV vs ofertas del mercado
- Rutas de aprendizaje personalizadas generadas por IA
- Generador de cartas de presentación
- Simulador de entrevistas

---

## 🏗️ Arquitectura del Sistema

![Diagrama de Arquitectura](assets/architecture_diagram.jpg)

### Diagrama Técnico

```mermaid
graph TD
    User[Usuario] --> UI[Streamlit Dashboard]
    
    subgraph "Adquisición de Datos"
        Scraper[Scraper Engine] --> API1[JSearch API]
        Scraper --> API2[Adzuna API]
        Scraper --> API3[RemoteOK API]
        Scraper --> API4[Arbeitnow API]
        Scraper --> API5[Findwork API]
        Scraper --> API6[The Muse API]
    end
    
    subgraph "Capa de Almacenamiento"
        UI --> Mongo[(MongoDB Atlas)]
        Scraper --> Mongo
        Scraper --> Chroma[(ChromaDB Vector Store)]
    end
    
    subgraph "Inteligencia Artificial"
        UI --> LangChain[LangChain Orchestrator]
        LangChain --> Groq[Groq API - Llama 3.3]
        LangChain --> Chroma
    end
    
    UI --> Scraper
```

---

## 🛠️ Stack Tecnológico

| Categoría | Tecnología |
|-----------|------------|
| **Frontend** | Streamlit (CSS personalizado, Glassmorphism UI) |
| **Backend** | Python 3.12+ |
| **Base de Datos** | MongoDB Atlas (NoSQL), ChromaDB (Vectorial) |
| **IA/LLM** | Groq API (Llama 3.3 70B), LangChain, HuggingFace Embeddings |
| **Procesamiento** | Pandas, BeautifulSoup4, Requests |
| **Visualización** | Altair |

---

## 📂 Estructura del Proyecto

```text
Market_scraper/
├── app.py                 # Aplicación principal Streamlit
├── scraper.py             # Lógica de scraping de empleos
├── database.py            # Manager de MongoDB
├── rag_engine.py          # Motor RAG y lógica LLM
├── insights_engine.py     # Análisis de mercado con IA
├── auto_scraper.py        # Script para cron jobs
│
├── agents/                # Agentes de IA especializados
│   ├── career_coach.py    # Generador de cartas y entrevistas
│   ├── researcher.py      # Investigador web con LangGraph
│   ├── etl_agent.py       # Estandarización de datos
│   └── watchman.py        # Alertas de mercado
│
├── components/            # Componentes UI reutilizables
├── utils/                 # Funciones helper
├── schema/                # Modelos Pydantic
├── assets/                # CSS y recursos estáticos
│
├── requirements.txt       # Dependencias
├── .env.example           # Template de configuración
└── README.md              # Documentación
```

---

## 🚀 Instalación Rápida

```bash
# 1. Clonar repositorio
git clone https://github.com/borges/market-scraper.git
cd market-scraper

# 2. Crear entorno virtual
python3 -m venv venv
source venv/bin/activate  # Linux/Mac

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar variables de entorno
cp .env.example .env
# Editar .env con tus API keys

# 5. Ejecutar aplicación
streamlit run app.py
```

---

## 🔗 Enlaces Relevantes

| Recurso | URL |
|---------|-----|
| **Repositorio GitHub** | `https://github.com/borges/market-scraper` |
| **Demo en Vivo** | *(Próximamente en Streamlit Cloud)* |
| **MongoDB Atlas** | <https://cloud.mongodb.com> |
| **Groq Console** | <https://console.groq.com> |
| **RapidAPI (JSearch)** | <https://rapidapi.com/letscrape-6bRBa3QguO5/api/jsearch> |
| **Adzuna API** | <https://developer.adzuna.com> |

---

## 📊 APIs de Datos Utilizadas

| API | Tipo | Cobertura | Límite Free |
|-----|------|-----------|-------------|
| **JSearch** (RapidAPI) | Agregador | Global | 100 req/mes |
| **Adzuna** | Oficial | US, UK, CA, AU | 1000 req/mes |
| **RemoteOK** | Pública | Remote only | Ilimitado |
| **Arbeitnow** | Pública | Europa | Ilimitado |
| **The Muse** | Pública | US Focus | Ilimitado |
| **Findwork** | RSS | Global | Ilimitado |

---

## 🗺️ Roadmap

- [x] **Fase 1**: Scraping Core & Integración MongoDB
- [x] **Fase 2**: Chat RAG & Resume Matcher
- [x] **Fase 3**: UI Avanzada & Insights con IA
- [x] **Fase 4**: Comparación de Roles & Rutas de Carrera IA
- [ ] **Fase 5**: Alertas Automatizadas por Email (Q1 2025)
- [ ] **Fase 6**: Integración LinkedIn (Q2 2025)

---

## 👨‍💻 Autor

**Diego Borges**

- 🔗 [LinkedIn](https://linkedin.com/in/jorgeborges)
- 💻 [GitHub](https://github.com/borges)
- 📧 <salces.borges.atlaros@gmail.com>

---

*Desarrollado con ❤️ como Proyecto de Portafolio demostrando habilidades de Full Stack AI Engineering.*

import os
from dotenv import load_dotenv  # ← AGREGAR ESTO
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import pandas as pd

# Cargar variables de entorno
load_dotenv()  # ← AGREGAR ESTO

class InsightsEngine:
    """Generate AI-powered market insights from job data."""
    
    def __init__(self, api_key: str):
        # ... resto del código ...
        self.llm = ChatGroq(
            api_key=api_key, 
            model="llama-3.3-70b-versatile",
            temperature=0.3
        )
    
    def generate_market_insights(self, df: pd.DataFrame) -> str:
        """
        Analyze job market data and generate actionable insights.
        
        Args:
            df: DataFrame containing job postings
            
        Returns:
            str: Formatted insights as bullet points
        """
        # Analyze data
        top_skills = df['skills'].str.split(', ').explode().value_counts().head(5)
        top_companies = df['company'].value_counts().head(5)
        remote_pct = (df['is_remote'].sum() / len(df) * 100)
        seniority_dist = df['seniority'].value_counts()
        
        # Create prompt
        prompt = PromptTemplate.from_template("""
Eres un analista senior de inteligencia de mercado tecnológico. Analiza estos datos del mercado laboral y proporciona 3-4 insights clave y accionables para desarrolladores de software.

**Resumen de Datos:**
- Total de Empleos Analizados: {total}
- Top 5 Skills: {skills}
- Top 5 Empresas Contratando: {companies}
- Trabajo Remoto: {remote_pct}% de las posiciones
- Seniority: {seniority}

**Instrucciones:**
- Enfócate en tendencias, oportunidades y brechas de habilidades
- Sé específico y basado en datos
- Formato en puntos concisos
- Incluye porcentajes cuando sea relevante
- Termina con una recomendación estratégica

Formato ejemplo:
• **Python domina** → 45% de roles Backend lo requieren, haciéndolo esencial para crecimiento profesional
• **Cambio hacia remoto** → 73% de posiciones son remotas, expandiendo opciones geográficas
• ...
        """)
        
        try:
            chain = prompt | self.llm
            response = chain.invoke({
                "total": len(df),
                "skills": ", ".join(top_skills.index.tolist()),
                "companies": ", ".join(top_companies.index.tolist()),
                "remote_pct": f"{remote_pct:.1f}",
                "seniority": ", ".join([f"{k}: {v}" for k, v in seniority_dist.head(3).items()])
            })
            
            return response.content
            
        except Exception as e:
            return f"⚠️ Unable to generate insights: {str(e)}"
    
    def generate_role_comparison_insights(self, role1_data: dict, role2_data: dict) -> str:
        """
        Generate comparative insights between two roles.
        
        Args:
            role1_data: Dictionary with role 1 metrics
            role2_data: Dictionary with role 2 metrics
            
        Returns:
            str: Comparative analysis
        """
        prompt = PromptTemplate.from_template("""
Compara estos dos roles tecnológicos y destaca las diferencias clave para planificación de carrera:

**Rol 1: {role1_name}**
- Empleos Disponibles: {role1_jobs}
- Remoto: {role1_remote}%
- Top Skills: {role1_skills}

**Rol 2: {role2_name}**
- Empleos Disponibles: {role2_jobs}
- Remoto: {role2_remote}%
- Top Skills: {role2_skills}

Proporciona 2-3 insights clave comparando demanda, skills y trayectoria profesional.
        """)
        
        try:
            chain = prompt | self.llm
            response = chain.invoke(role1_data | role2_data)
            return response.content
        except Exception as e:
            return f"⚠️ Unable to generate comparison: {str(e)}"

    def generate_transition_plan(self, current_role: str, target_role: str, missing_skills: list) -> str:
        """
        Generates a personalized transition plan from current_role to target_role.
        
        Args:
            current_role: The user's current or starting role
            target_role: The desired target role
            missing_skills: List of skills the user needs to learn
            
        Returns:
            str: A Markdown formatted transition plan
        """
        prompt = PromptTemplate.from_template("""
        Actúa como un Coach de Carrera experto en tecnología.
        Crea un **Plan de Transición Estratégico** para pasar de **{current_role}** a **{target_role}**.
        
        **Contexto:**
        - Rol Actual: {current_role}
        - Rol Objetivo: {target_role}
        - Habilidades Faltantes Clave: {missing_skills}
        
        **Genera un plan de 4 fases:**
        1. **Fundamentos (Mes 1):** Qué conceptos básicos aprender primero.
        2. **Profundización (Mes 2-3):** Proyectos prácticos para aplicar las habilidades faltantes.
        3. **Consolidación (Mes 4-5):** Cómo demostrar experiencia (portfolio, contribuciones).
        4. **Lanzamiento (Mes 6):** Estrategia de búsqueda de empleo y posicionamiento.
        
        Para cada fase, sugiere recursos específicos (tipo de curso, proyecto ejemplo) y enfócate en cubrir las habilidades faltantes mencionadas.
        Sé inspirador pero realista. Usa formato Markdown con emojis.
        """)
        
        try:
            chain = prompt | self.llm
            skills_str = ", ".join(missing_skills[:10]) if missing_skills else "Habilidades generales del rol"
            response = chain.invoke({
                "current_role": current_role,
                "target_role": target_role,
                "missing_skills": skills_str
            })
            return response.content
        except Exception as e:
            return f"⚠️ No se pudo generar el plan de transición: {str(e)}"

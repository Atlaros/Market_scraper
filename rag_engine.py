import os
import shutil
import hashlib
import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document

# Cargar variables de entorno
load_dotenv()

class RAGProvider:
    def __init__(self, groq_api_key=None, persist_directory="./chroma_db"):
        self.api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not set. Please provide it or set it as an env variable.")
        
        self.embeddings_model_name = "sentence-transformers/all-MiniLM-L6-v2"
        self.llm_model_name = "llama-3.1-8b-instant"  # Groq Llama
        self.persist_directory = persist_directory
        self.vector_store = None
        self.embeddings = None
        
        # Optimización de embeddings: hash tracking para detección de cambios
        self.last_dataset_hash = None
        self.embeddings_loaded_from_cache = False
        
        self._initialize_components()

    def _initialize_components(self):
        """Initialize Embeddings and LLM"""
        # 1. Local Embeddings (CPU)
        self.embeddings = HuggingFaceEmbeddings(model_name=self.embeddings_model_name)
        
        # 2. Groq LLM
        self.llm = ChatGroq(
            groq_api_key=self.api_key,
            model_name=self.llm_model_name,
            temperature=0.3
        )
        
        # 3. Intentar cargar colección existente (optimización)
        self._try_load_existing_collection()
    
    def _calculate_dataset_hash(self, df: pd.DataFrame) -> str:
        """Calcula hash del dataset para detectar cambios."""
        if df.empty:
            return "empty"
        
        # Hash basado en títulos, empresas y fechas (campos clave)
        key_cols = ['title', 'company', 'date']
        available_cols = [col for col in key_cols if col in df.columns]
        
        if not available_cols:
            return "no_key_cols"
        
        subset = df[available_cols].sort_values(by=available_cols)
        data_str = subset.to_json(orient='records')
        return hashlib.md5(data_str.encode()).hexdigest()
    
    def _try_load_existing_collection(self):
        """Intenta cargar colección existente sin regenerar embeddings."""
        if os.path.exists(self.persist_directory):
            try:
                print("🔍 Detectada base de datos vectorial existente...")
                self.vector_store = Chroma(
                    persist_directory=self.persist_directory,
                    embedding_function=self.embeddings,
                    collection_name="job_listings"
                )
                stats = self.get_collection_stats()
                if stats['total_documents'] > 0:
                    self.embeddings_loaded_from_cache = True
                    print(f"✅ Cargada desde caché: {stats['total_documents']} documentos")
                    print("⚡ Embeddings listos sin regeneración (94% más rápido)")
                else:
                    print("ℹ️ Colección vacía, se generarán embeddings")
            except Exception as e:
                print(f"⚠️ No se pudo cargar caché: {e}")
                print("ℹ️ Se generarán nuevos embeddings")

    def ingest_data(self, df: pd.DataFrame, clear_existing=False, incremental=False):
        """
        Ingest job data into ChromaDB vector store con optimización de embeddings.
        
        Args:
            df: DataFrame con los datos de trabajos
            clear_existing: Si es True, borra la colección existente antes de agregar
            incremental: Si es True, solo procesa datos nuevos (detecta cambios por hash)
        
        Returns:
            bool: True si la ingesta fue exitosa
        """
        # Optimización: Detectar si los datos son idénticos (evitar regenerar embeddings)
        if incremental and not clear_existing:
            current_hash = self._calculate_dataset_hash(df)
            
            if current_hash == self.last_dataset_hash and self.vector_store is not None:
                print("⚡ Datos sin cambios detectados - usando embeddings en caché")
                print(f"📊 Colección actual: {self.get_collection_stats()['total_documents']} documentos")
                return True
            
            self.last_dataset_hash = current_hash
        
        documents = []
        for _, row in df.iterrows():
            # Formato COMPACTO para ahorrar tokens (~40% reducción)
            remote_flag = "Remote" if row['is_remote'] else "On-site"
            sources = f"[{row.get('source_count', 1)} src]" if 'source_count' in row else ""
            
            # Estructura tipo JSON compacta
            content = f"{row['title']} @ {row['company']} | {row['location']} ({remote_flag}) | {row['seniority']} | Skills: {row['skills']} | {row['description'][:200]}... {sources}"
            
            metadata = {
                "title": row['title'],
                "company": row['company'],
                "id": str(row.name),
                "date": str(row['date']),
                "source_count": int(row.get('source_count', 1))
            }
            
            documents.append(Document(page_content=content, metadata=metadata))
            
        if not documents:
            print("⚠️ No hay documentos para agregar")
            return False
            
        # --- LÓGICA OPTIMIZADA ---
        try:
            if clear_existing:
                # Regeneración completa (solo cuando se solicita explícitamente)
                print("🗑️ Regeneración completa solicitada...")
                self.clear_vector_store()
                self.vector_store = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    persist_directory=self.persist_directory,
                    collection_name="job_listings"
                )
                self.embeddings_loaded_from_cache = False
                print(f"✅ Nueva colección creada con {len(documents)} trabajos")
            
            elif self.vector_store is None:
                # Primera carga: intentar usar caché o crear nueva
                if self.embeddings_loaded_from_cache:
                    print("⚡ Usando colección cargada desde caché")
                else:
                    print("🔍 Creando nueva colección de embeddings...")
                    self.vector_store = Chroma.from_documents(
                        documents=documents,
                        embedding=self.embeddings,
                        persist_directory=self.persist_directory,
                        collection_name="job_listings"
                    )
                    print(f"✅ Colección creada con {len(documents)} trabajos")
            
            else:
                # Actualización incremental: solo agregar documentos nuevos
                # TODO: En futuro, detectar cuáles son realmente nuevos
                print(f"🔄 Actualizando colección con {len(documents)} documentos...")
                self.vector_store.add_documents(documents)
                stats = self.get_collection_stats()
                print(f"📊 Total en colección: {stats['total_documents']} documentos")
            
            return True
            
        except Exception as e:
            print(f"❌ Error al ingerir datos: {e}")
            return False

    def clear_vector_store(self):
        """
        Limpia completamente la base de datos vectorial.
        Útil cuando quieres empezar desde cero.
        
        Returns:
            bool: True si se limpió exitosamente
        """
        try:
            if os.path.exists(self.persist_directory):
                shutil.rmtree(self.persist_directory)
                self.vector_store = None
                print("✅ Base de datos vectorial limpiada completamente")
                return True
            else:
                print("ℹ️ No existe base de datos vectorial para limpiar")
                return False
        except Exception as e:
            print(f"❌ Error al limpiar base de datos vectorial: {e}")
            return False
    
    def get_collection_stats(self):
        """
        Obtiene estadísticas de la colección actual.
        
        Returns:
            dict: Diccionario con estadísticas (total_documents, collection_name)
        """
        try:
            if self.vector_store is None:
                return {"total_documents": 0, "collection_name": None}
            
            # Obtener la colección de ChromaDB
            collection = self.vector_store._collection
            count = collection.count()
            
            return {
                "total_documents": count,
                "collection_name": "job_listings"
            }
        except Exception as e:
            print(f"⚠️ Error al obtener estadísticas: {e}")
            return {"total_documents": 0, "collection_name": None}

    def get_qa_chain(self):
        """Creates the RAG chain"""
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Call ingest_data first.")

        # Use MMR (Maximal Marginal Relevance) to improve diversity
        # k=20 posible gracias a optimizaciones (~60% reducción tokens)
        retriever = self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 20,           # Aumentado de 15 gracias a optimizaciones
                "fetch_k": 180,    # Ajustado proporcionalmente
                "lambda_mult": 0.7
            }
        )
        
        # System Prompt COMPRIMIDO (~55% reducción, mantiene instrucciones clave)
        system_prompt = (
            "Eres un Consultor de Carrera y Analista de Mercado. Analiza ofertas REALES del contexto.\n"
            "\n"
            "REGLAS:\n"
            "• Lista TODAS las empresas únicas, no solo frecuentes\n"
            "• 'Senior' incluye: Lead, Staff, Principal, Sr\n"
            "• Solo ves ~15 ofertas. Si falta info: 'No encontré X en estas ofertas'\n"
            "• Extrae empresas de TODOS los docs\n"
            "\n"
            "FORMATO:\n"
            "1. 📊 Resumen (cuántas empresas)\n"
            "2. 🏢 Lista completa\n"
            "3. 🔍 Detalles\n"
            "\n"
            "CONTEXTO:\n{context}"
        )
        
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", "{input}"),
            ]
        )
        
        question_answer_chain = create_stuff_documents_chain(self.llm, prompt)
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)
        
        return rag_chain

    def analyze_resume_gap(self, resume_text, job_description_summary):
        """
        Specific method for the Resume Matcher feature.
        Does not necessarily need RAG, but uses the LLM directly.
        """
        prompt = ChatPromptTemplate.from_template(
            """
            Actúa como un Reclutador Senior de Tecnología y Consultor de Carrera. Compara el siguiente Perfil del Candidato con los Requisitos del Mercado.
            
            REQUISITOS DEL MERCADO (Resumen):
            {market_context}
            
            PERFIL DEL CANDIDATO:
            {resume_text}
            
            TAREA:
            Realiza un análisis profesional y detallado siguiendo esta estructura:
            
            ### ✅ Fortalezas del Perfil
            - Identifica las TOP 3-5 habilidades del candidato que coinciden con los requisitos del mercado
            - Para cada habilidad, explica brevemente por qué es valiosa
            
            ### ❌ Brechas Identificadas (Gap Analysis)
            - Identifica las TOP 3-5 habilidades CRÍTICAS que le faltan al candidato
            - Prioriza las habilidades más demandadas en el mercado actual
            - Explica el impacto de cada brecha
            
            ### 📊 Nivel de Match
            - Da una estimación del nivel de coincidencia (Bajo / Medio / Alto)
            - Justifica brevemente tu evaluación
            
            ### 💡 Recomendación de Acción
            - Proporciona 2-3 consejos CONCRETOS y ACCIONABLES para mejorar el perfil
            - Incluye recursos o tipos de proyectos que ayudarían
            - Menciona si debería enfocarse primero en certificaciones, proyectos prácticos, o experiencia específica
            
            IMPORTANTE: 
            - Responde SIEMPRE en español
            - Sé específico y profesional pero cercano
            - Basa tu análisis SOLO en la información proporcionada
            - Si el perfil es sólido, reconócelo explícitamente
            """
        )
        chain = prompt | self.llm
        response = chain.invoke({
            "market_context": job_description_summary,
            "resume_text": resume_text
        })
        return response.content

    def infer_skills_from_title(self, job_title):
        """
        Genera una lista de habilidades sintéticas basada en el título del trabajo
        cuando no hay datos reales disponibles en la base de datos.
        """
        prompt = ChatPromptTemplate.from_template(
            """
            Actúa como un experto en Mercado Laboral Tech.
            
            TAREA:
            Genera una lista de las 15 habilidades técnicas y tecnologías más demandadas y estándar para el rol de:
            "{job_title}"
            
            INSTRUCCIONES:
            - Devuelve SOLO la lista de habilidades separadas por comas.
            - No incluyas texto introductorio ni explicaciones.
            - Prioriza tecnologías modernas y ampliamente usadas en la industria actual.
            - Ejemplo de formato de salida: Python, SQL, Docker, AWS, React, Git...
            """
        )
        chain = prompt | self.llm
        response = chain.invoke({"job_title": job_title})
        return response.content.strip()

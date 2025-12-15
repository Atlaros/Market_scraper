import random
import pandas as pd
import requests
import time
from datetime import datetime, timedelta
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
from dotenv import load_dotenv  # ← AGREGAR ESTO

# Cargar variables de entorno
load_dotenv()  # ← AGREGAR ESTO

class MarketScraper:
    """
    Unified job scraper supporting both synthetic and real data sources.
    
    Synthetic mode: Generates random job data for testing/development
    Real mode: Scrapes from RemoteOK, Arbeitnow, Findwork, and The Muse APIs
    """
    
    def __init__(self, db_manager=None, use_real_data=False, llm_provider=None):
        self.db_manager = db_manager
        self.use_real_data = use_real_data
        self.llm_provider = llm_provider  # Opcional para inferencia de skills
        
        # Cache para inferencias de skills (evitar llamadas repetidas a IA)
        self.skills_cache = {}  # {job_title: inferred_skills}
        
        # Configuration for synthetic data
        self.tech_stack_pool = [
            "Python", "React", "AWS", "Docker", "Kubernetes", "Java", "Go", 
            "TypeScript", "Node.js", "SQL", "NoSQL", "Azure", "GCP", "Terraform",
            "FastAPI", "Django", "Flask", "Spring Boot", "GraphQL"
        ]
        self.roles = [
            "Backend Engineer", "Frontend Developer", "Full Stack Engineer", 
            "DevOps Engineer", "Data Scientist", "Machine Learning Engineer"
        ]
        self.seniority_levels = ["Junior", "Mid-Level", "Senior", "Lead", "Principal"]
        self.companies = ["TechCorp", "InnovateX", "DataSystems", "CloudNine", "WebWizards", "AI Solutions"]
        self.locations = ["Madrid", "Barcelona", "Remote", "Valencia", "Berlin", "London"]
        
        # Configuration for real API scraping
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        # API Key validation (graceful degradation if missing)
        import os
        self.rapidapi_key = os.getenv("RAPIDAPI_KEY")
        self.adzuna_app_id = os.getenv("ADZUNA_APP_ID")
        self.adzuna_app_key = os.getenv("ADZUNA_APP_KEY")
        
        if use_real_data:
            if not self.rapidapi_key:
                print("⚠️ RAPIDAPI_KEY not found. JSearch scraper will be skipped.")
            if not self.adzuna_app_id or not self.adzuna_app_key:
                print("⚠️ ADZUNA_APP_ID/KEY not found. Adzuna scraper will be skipped.")

    def scrape_jobs(self, num_records=500):
        """
        Main scraping method. Routes to synthetic or real scraping based on configuration.
        
        Args:
            num_records: Number of jobs to fetch (for synthetic mode) or jobs per source (for real mode)
            
        Returns:
            DataFrame with job listings
        """
        if self.use_real_data:
            return self._scrape_real_apis(jobs_per_source=num_records)
        else:
            return self._scrape_synthetic(num_records)
    
    # ============================================================================
    # SYNTHETIC DATA GENERATION
    # ============================================================================
    
    def enrich_jobs_with_ai(self, df: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
        """
        Standardize and enrich job data using the ETL Agent.
        
        Args:
            df: DataFrame containing raw job listings
            limit: Max number of jobs to process (to avoid API rate limits/costs)
            
        Returns:
            Enriched DataFrame
        """
        if df.empty:
            return df
            
        try:
            # Lazy import to avoid circular dependencies or import errors if not set up
            from agents.etl_agent import ETLAgent
            agent = ETLAgent()
            print(f"🤖 AI ETL Agent Initialized. Processing top {limit} jobs...")
        except Exception as e:
            print(f"⚠️ Failed to load ETL Agent: {e}")
            return df
            
        enriched_jobs = []
        
        # Process only the first 'limit' rows for now
        # We start with the dataframe converted to dict records
        all_records = df.to_dict('records')
        to_process = all_records[:limit]
        remaining = all_records[limit:]
        
        for row in to_process:
            title = row.get('title', 'Unknown')
            company = row.get('company', 'Unknown')
            print(f"   ✨ Standardizing: {title} at {company}...")
            
            # Construct raw text context from available fields
            description = row.get('description', '')
            raw_text = f"Title: {title}\nCompany: {company}\nLocation: {row.get('location')}\nDescription: {description}"
            
            try:
                # Use AI to standardize
                standardized = agent.standardize_job(raw_text, source=row.get('source', 'Unknown'))
                
                # Merge standardized data back into row
                # We prioritize standardized fields but keep original IDs/urls
                row['title'] = standardized['title']
                row['seniority'] = standardized['seniority']
                row['is_remote'] = standardized['is_remote']
                
                # Standardize skills to string for consistency with existing app
                if isinstance(standardized.get('skills'), list):
                    # If skills column is string in DB, join them. If list, keep list.
                    # Current app likely uses string "Python, React" based on scraper.py
                    row['skills'] = ", ".join(standardized['skills'])
                
                # Add new fields not previously in scraper
                row['salary_min'] = standardized.get('salary_min')
                row['salary_max'] = standardized.get('salary_max')
                row['currency'] = standardized.get('currency')
                
            except Exception as e:
                print(f"   ❌ Error processing job: {e}")
                
            enriched_jobs.append(row)
            
        # Combine enriched top rows with the rest of the unprocessed rows
        enriched_jobs.extend(remaining)
        
        return pd.DataFrame(enriched_jobs)


    def _scrape_synthetic(self, num_records=500):
        """
        Generate synthetic job data for testing.
        Fast and reliable, but not real market data.
        """
        print(f"🕷️ Generating {num_records} synthetic jobs...")
        
        data = []
        start_date = datetime.now() - timedelta(days=60)

        for _ in range(num_records):
            role = random.choice(self.roles)
            seniority = random.choice(self.seniority_levels)
            skills = random.sample(self.tech_stack_pool, k=random.randint(3, 6))
            is_remote = random.choice([True, False])
            location = "Remote" if is_remote else random.choice(self.locations)
            
            # Generate a realistic description
            desc = f"""
            We are looking for a {seniority} {role} to join our team at {random.choice(self.companies)}.
            You will be working with cutting-edge technologies like {', '.join(skills)}.
            
            Responsibilities:
            - Develop scalable applications.
            - Collaborate with cross-functional teams.
            - Write clean, maintainable code.
            
            Requirements:
            - Experience with {skills[0]} and {skills[1]}.
            - Strong problem-solving skills.
            """

            job = {
                "title": f"{seniority} {role}",
                "company": random.choice(self.companies),
                "description": desc.strip(),
                "skills": ", ".join(skills),
                "seniority": seniority,
                "location": location,
                "is_remote": is_remote,
                "date": (start_date + timedelta(days=random.randint(0, 60))).strftime("%Y-%m-%d"),
                "source": "Synthetic"
            }
            data.append(job)

        df = pd.DataFrame(data)
        print(f"✅ Generated {len(df)} synthetic jobs successfully.")
        
        self._save_to_db(df)
        return df
    
    # ============================================================================
    # DATA MERGING & ENRICHMENT
    # ============================================================================
    
    def _merge_descriptions(self, descriptions):
        """
        Combina descripciones únicas sin duplicar información.
        Preserva el contexto más rico de múltiples fuentes.
        """
        unique_descs = []
        seen = set()
        
        for desc in descriptions:
            if pd.notna(desc):
                # Normalizar y recortar a tamaño manejable
                normalized = str(desc).strip()[:500]
                if normalized and normalized not in seen:
                    unique_descs.append(normalized)
                    seen.add(normalized)
        
        # Unir con separador para diferenciar fuentes
        return ' | '.join(unique_descs) if unique_descs else ''
    
    def _merge_skills(self, skills_list):
        """
        Unifica skills de múltiples fuentes eliminando duplicados.
        Case-insensitive para evitar "Python" vs "python".
        """
        all_skills = set()
        
        for skills_str in skills_list:
            if pd.notna(skills_str):
                skills_str_clean = str(skills_str).strip()
                # Ignorar valores inválidos explícitamente
                if skills_str_clean and skills_str_clean.lower() not in ['n/a', 'na', '']:
                    # Split por comas y limpiar cada skill
                    skills = [s.strip() for s in skills_str_clean.split(',') if s.strip()]
                    # Filtrar N/A individuales que pudieran estar en la lista
                    skills = [s for s in skills if s.lower() not in ['n/a', 'na']]
                    all_skills.update(skills)
        
        # Solo retornar N/A si NO hay ninguna skill válida
        if not all_skills:
            return 'N/A'
        
        # Ordenar alfabéticamente para consistencia
        return ', '.join(sorted(all_skills, key=str.lower))
    
    def merge_duplicate_jobs(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fusiona ofertas duplicadas combinando información complementaria.
        
        Criterio de duplicado: Mismo título + empresa
        Estrategia: Agregar información de todas las fuentes
        
        Args:
            df: DataFrame con posibles duplicados
            
        Returns:
            DataFrame con ofertas fusionadas enriquecidas
        """
        if df.empty:
            return df
        
        print(f"📊 Fusionando duplicados de {len(df)} ofertas...")
        
        # Agrupar por título y empresa
        grouped = df.groupby(['title', 'company'], as_index=False).agg({
            'description': lambda x: self._merge_descriptions(x),
            'skills': lambda x: self._merge_skills(x),
            'location': 'first',  # Tomar el primero
            'is_remote': 'max',   # Si cualquier fuente dice remote, es remote
            'date': 'max',        # Fecha más reciente
            'seniority': 'first', # Tomar el primero
            'source': lambda x: ' + '.join(sorted(set(x)))  # Combinar fuentes
        })
        
        # Añadir conteo de fuentes como indicador de confiabilidad
        grouped['source_count'] = df.groupby(['title', 'company']).size().values
        
        duplicates_removed = len(df) - len(grouped)
        print(f"✅ {duplicates_removed} duplicados fusionados → {len(grouped)} ofertas únicas enriquecidas")
        
        # Mostrar ejemplos de fusiones exitosas
        multi_source = grouped[grouped['source_count'] > 1].head(3)
        if not multi_source.empty:
            print(f"📈 Ejemplos de ofertas enriquecidas:")
            for _, row in multi_source.iterrows():
                print(f"   • {row['title']} @ {row['company']} ({row['source_count']} fuentes: {row['source']})")
        
        return grouped
    
    def _enrich_missing_skills(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enriquece ofertas con skills faltantes usando inferencia IA.
        PRESERVA todos los datos en lugar de eliminarlos.
        
        Args:
            df: DataFrame con ofertas (algunas pueden tener N/A en skills)
            
        Returns:
            DataFrame con skills enriquecidas (100% de datos preservados)
        """
        if self.llm_provider is None:
            print("ℹ️  LLM no disponible, manteniendo skills originales")
            return df
        
        # Identificar ofertas con skills inválidas
        mask_na = (
            df['skills'].isna() |
            (df['skills'].astype(str).str.strip() == '') |
            (df['skills'].astype(str).str.lower().isin(['n/a', 'na']))
        )
        
        ofertas_sin_skills = mask_na.sum()
        
        if ofertas_sin_skills == 0:
            print("✅ Todas las ofertas tienen skills válidas")
            return df
        
        print(f"🤖 Enriqueciendo {ofertas_sin_skills} ofertas con IA...")
        
        # Obtener títulos únicos que necesitan inferencia
        unique_titles = df[mask_na]['title'].unique()
        print(f"   📋 {len(unique_titles)} títulos únicos a procesar")
        
        # Inferir skills para cada título único (usa caché para velocidad)
        for title in unique_titles:
            if title not in self.skills_cache:
                try:
                    # Llamar al método existente en RAGProvider
                    inferred_skills = self.llm_provider.infer_skills_from_title(title)
                    self.skills_cache[title] = inferred_skills
                    print(f"   ✨ '{title}' → {inferred_skills[:60]}...")
                except Exception as e:
                    print(f"   ⚠️  Error infiriendo '{title}': {e}")
                    self.skills_cache[title] = None
        
        # Aplicar skills desde caché
        inferidas = 0
        for idx in df[mask_na].index:
            job_title = df.loc[idx, 'title']
            
            if job_title in self.skills_cache and self.skills_cache[job_title]:
                df.loc[idx, 'skills'] = self.skills_cache[job_title]
                df.loc[idx, 'skills_inferred'] = True  # Flag para tracking
                inferidas += 1
        
        print(f"✅ {inferidas} ofertas enriquecidas con skills inferidas por IA")
        print(f"📊 Dataset completo: {len(df)} ofertas (0% pérdida de datos)")
        
        return df
    
    # ============================================================================
    # REAL API SCRAPING
    # ============================================================================
    
    def _scrape_real_apis(self, jobs_per_source=100):
        """
        Scrape real job data from multiple public APIs.
        Slower but provides actual market data.
        """
        all_jobs = []
        
        # Scrape each source with delay to be respectful
        sources = [
            ('RemoteOK', self._scrape_remoteok),
            ('Arbeitnow', self._scrape_arbeitnow),
            ('TheMuse', self._scrape_themuse),
        ]
        
        # Add new API sources if keys are available
        if self.rapidapi_key:
            sources.append(('JSearch', self._scrape_jsearch))
        if self.adzuna_app_id and self.adzuna_app_key:
            sources.append(('Adzuna', self._scrape_adzuna))
        
        for source_name, scrape_func in sources:
            try:
                jobs = scrape_func(limit=jobs_per_source)
                all_jobs.extend(jobs)
                time.sleep(1)  # Be polite, wait between requests
            except Exception as e:
                print(f"❌ Failed to scrape {source_name}: {e}")
        
        if not all_jobs:
            print("⚠️ No jobs scraped from any source! Falling back to synthetic data.")
            return self._scrape_synthetic(num_records=500)
        
        df = pd.DataFrame(all_jobs)
        
        # Intelligent merge: Combine duplicates while preserving all valuable information
        df = self.merge_duplicate_jobs(df)
        
        # NEW: Enrich missing skills with AI (preserves 100% of data)
        df = self._enrich_missing_skills(df)
        
        print(f"\n✅ Total: {len(df)} unique jobs scraped from {len(sources)} sources")
        
        self._save_to_db(df)
        return df
    
    def _scrape_remoteok(self, limit: int = 1000) -> List[Dict]:
        """Scrape RemoteOK API - https://remoteok.com/api"""
        print("🌐 Scraping RemoteOK...")
        jobs = []
        
        try:
            url = "https://remoteok.com/api"
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            # First item is metadata, skip it
            for job in data[1:limit+1]:
                try:
                    tags = job.get('tags', [])
                    skills = ', '.join(tags[:6]) if tags else 'N/A'
                    
                    title = job.get('position', 'Unknown Position')
                    seniority = self._extract_seniority(title)
                    
                    jobs.append({
                        'title': title,
                        'company': job.get('company', 'Unknown Company'),
                        'description': job.get('description', '')[:500],
                        'skills': skills,
                        'seniority': seniority,
                        'location': 'Remote',
                        'is_remote': True,
                        'date': job.get('date', datetime.now().strftime('%Y-%m-%d')),
                        'source': 'RemoteOK'
                    })
                except Exception as e:
                    continue
            
            print(f"✅ RemoteOK: {len(jobs)} jobs scraped")
            
        except Exception as e:
            print(f"❌ RemoteOK scraping failed: {e}")
        
        return jobs
    
    def _scrape_arbeitnow(self, limit: int = 1000) -> List[Dict]:
        """Scrape Arbeitnow API - https://www.arbeitnow.com/api/job-board-api"""
        print("🌐 Scraping Arbeitnow...")
        jobs = []
        
        try:
            url = "https://www.arbeitnow.com/api/job-board-api"
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            job_list = data.get('data', [])[:limit]
            
            for job in job_list:
                try:
                    tags = job.get('tags', [])
                    skills = ', '.join(tags[:6]) if tags else 'N/A'
                    
                    title = job.get('title', 'Unknown Position')
                    seniority = self._extract_seniority(title)
                    
                    is_remote = job.get('remote', False)
                    location = 'Remote' if is_remote else job.get('location', 'Europe')
                    
                    jobs.append({
                        'title': title,
                        'company': job.get('company_name', 'Unknown Company'),
                        'description': job.get('description', '')[:500],
                        'skills': skills,
                        'seniority': seniority,
                        'location': location,
                        'is_remote': is_remote,
                        'is_remote': is_remote,
                        'date': datetime.fromtimestamp(job.get('created_at', time.time())).strftime('%Y-%m-%d'),
                        'source': 'Arbeitnow'
                    })
                except Exception as e:
                    print(f"⚠️ Arbeitnow job parse error: {e}")
                    continue
            
            print(f"✅ Arbeitnow: {len(jobs)} jobs scraped")
            
        except Exception as e:
            print(f"❌ Arbeitnow scraping failed: {e}")
        
        return jobs
    
    def _scrape_findwork(self, limit: int = 500) -> List[Dict]:
        """Scrape Findwork RSS feed - https://findwork.dev/jobs.rss"""
        print("🌐 Scraping Findwork...")
        jobs = []
        
        try:
            url = "https://findwork.dev/jobs.rss"
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'xml')
            items = soup.find_all('item')[:limit]
            
            for item in items:
                try:
                    title = item.find('title').text if item.find('title') else 'Unknown'
                    description = item.find('description').text if item.find('description') else ''
                    
                    location_tag = item.find('location')
                    location = location_tag.text if location_tag else 'Unknown'
                    is_remote = 'remote' in location.lower()
                    
                    seniority = self._extract_seniority(title)
                    skills = self._extract_skills_from_description(description)
                    
                    jobs.append({
                        'title': title,
                        'company': 'Various',
                        'description': description[:500],
                        'skills': skills,
                        'seniority': seniority,
                        'location': location,
                        'is_remote': is_remote,
                        'date': datetime.now().strftime('%Y-%m-%d'),
                        'source': 'Findwork'
                    })
                except Exception as e:
                    continue
            
            print(f"✅ Findwork: {len(jobs)} jobs scraped")
            
        except Exception as e:
            print(f"❌ Findwork scraping failed: {e}")
        
        return jobs
    
    def _scrape_themuse(self, limit: int = 500) -> List[Dict]:
        """Scrape The Muse API - https://www.themuse.com/api/public/jobs"""
        print("🌐 Scraping The Muse...")
        jobs = []
        
        try:
            url = "https://www.themuse.com/api/public/jobs"
            
            # The Muse API returns ~20 jobs per page, so calculate pages needed
            jobs_per_page = 20
            pages_needed = min((limit // jobs_per_page) + 1, 25)  # Max 25 pages (500 jobs)
            
            for page in range(pages_needed):
                if len(jobs) >= limit:
                    break
                    
                try:
                    params = {
                        'page': page,
                        'descending': 'true'
                    }
                    
                    response = requests.get(url, params=params, headers=self.headers, timeout=10)
                    response.raise_for_status()
                    
                    data = response.json()
                    job_list = data.get('results', [])
                    
                    if not job_list:  # No more jobs available
                        break
                    
                    for job in job_list:
                        if len(jobs) >= limit:
                            break
                            
                        try:
                            title = job.get('name', 'Unknown Position')
                            company_data = job.get('company', {})
                            company = company_data.get('name', 'Unknown Company')
                            
                            locations = job.get('locations', [])
                            location = locations[0].get('name', 'Unknown') if locations else 'Unknown'
                            is_remote = any('remote' in loc.get('name', '').lower() for loc in locations)
                            
                            categories = job.get('categories', [])
                            skills = ', '.join([cat.get('name', '') for cat in categories[:5]])
                            
                            seniority = self._extract_seniority(title)
                            
                            jobs.append({
                                'title': title,
                                'company': company,
                                'description': job.get('contents', '')[:500],
                                'skills': skills or 'N/A',
                                'seniority': seniority,
                                'location': location,
                                'is_remote': is_remote,
                                'date': job.get('publication_date', datetime.now().strftime('%Y-%m-%d'))[:10],
                                'source': 'TheMuse'
                            })
                        except Exception as e:
                            continue
                    
                    time.sleep(0.3)  # Be polite between page requests
                    
                except Exception as e:
                    print(f"⚠️ The Muse page {page} failed: {e}")
                    continue
            
            print(f"✅ The Muse: {len(jobs)} jobs scraped")
            
        except Exception as e:
            print(f"❌ The Muse scraping failed: {e}")
        
        return jobs
    
    def _scrape_jsearch(self, limit: int = 1000) -> List[Dict]:
        """Scrape JSearch API via RapidAPI - Aggregates from Google Jobs, LinkedIn, Indeed, etc."""
        print("🌐 Scraping JSearch (RapidAPI)...")
        jobs = []
        
        if not self.rapidapi_key:
            print("⚠️ RAPIDAPI_KEY not set, skipping JSearch")
            return jobs
        
        try:
            url = "https://jsearch.p.rapidapi.com/search"
            headers = {
                "X-RapidAPI-Key": self.rapidapi_key,
                "X-RapidAPI-Host": "jsearch.p.rapidapi.com"
            }
            
            # Query parameters to maximize diversity
            queries = [
                "software engineer remote",
                "python developer",
                "full stack developer",
                "backend engineer"
            ]
            
            jobs_per_query = min(limit // len(queries), 50)  # Respect free tier limits
            
            for query in queries:
                if len(jobs) >= limit:
                    break
                
                params = {
                    "query": query,
                    "page": "1",
                    "num_pages": "2",  # Get 2 pages per query
                    "date_posted": "week"  # Fresh jobs only
                }
                
                response = requests.get(url, headers=headers, params=params, timeout=30)
                response.raise_for_status()
                
                data = response.json()
                job_list = data.get('data', [])[:jobs_per_query]
                
                for job in job_list:
                    try:
                        # Extract job details (JSearch provides 40+ fields)
                        title = job.get('job_title', 'Unknown Position')
                        employer = job.get('employer_name', 'Unknown Company')
                        description = job.get('job_description', '')[:500]
                        
                        # Skills extraction
                        skills_raw = job.get('job_required_skills', [])
                        if isinstance(skills_raw, list):
                            skills = ', '.join(skills_raw[:6])
                        else:
                            skills = self._extract_skills_from_description(description)
                        
                        # Location & remote status
                        location = job.get('job_city', job.get('job_country', 'Remote'))
                        is_remote = job.get('job_is_remote', False)
                        if not is_remote:
                            is_remote = 'remote' in title.lower() or 'remote' in description.lower()
                        
                        # Seniority
                        seniority = self._extract_seniority(title)
                        
                        jobs.append({
                            'title': title,
                            'company': employer,
                            'description': description,
                            'skills': skills or 'N/A',
                            'seniority': seniority,
                            'location': location,
                            'is_remote': is_remote,
                            'date': job.get('job_posted_at_datetime_utc', datetime.now().strftime('%Y-%m-%d'))[:10],
                            'source': 'JSearch'
                        })
                    except Exception as e:
                        continue
                
                time.sleep(0.5)  # Small delay between queries
            
            print(f"✅ JSearch: {len(jobs)} jobs scraped")
            
        except Exception as e:
            print(f"❌ JSearch scraping failed: {e}")
        
        return jobs
    
    def _scrape_adzuna(self, limit: int = 1500) -> List[Dict]:
        """Scrape Adzuna API - Global job board with salary data"""
        print("🌐 Scraping Adzuna...")
        jobs = []
        
        if not self.adzuna_app_id or not self.adzuna_app_key:
            print("⚠️ ADZUNA API keys not set, skipping Adzuna")
            return jobs
        
        try:
            # Multiple countries for diversity - US, UK, Canada, Australia
            countries = ['us', 'gb', 'ca', 'au']
            
            # Multiple search queries for better coverage
            search_queries = [
                'python developer',
                'javascript developer', 
                'software engineer',
                'remote developer'
            ]
            
            results_per_page = 50
            jobs_per_query = limit // (len(countries) * len(search_queries))
            pages_per_query = max(1, min(jobs_per_query // results_per_page, 3))  # Max 3 pages per query
            
            for country in countries:
                if len(jobs) >= limit:
                    break
                
                for query in search_queries:
                    if len(jobs) >= limit:
                        break
                    
                    for page in range(1, pages_per_query + 1):
                        try:
                            url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
                            params = {
                                'app_id': self.adzuna_app_id,
                                'app_key': self.adzuna_app_key,
                                'results_per_page': results_per_page,
                                'what': query,
                                'content-type': 'application/json'
                            }
                            
                            response = requests.get(url, params=params, timeout=10)
                            response.raise_for_status()
                            
                            data = response.json()
                            job_list = data.get('results', [])
                            
                            for job in job_list:
                                if len(jobs) >= limit:
                                    break
                                    
                                try:
                                    title = job.get('title', 'Unknown Position')
                                    company = job.get('company', {}).get('display_name', 'Unknown Company')
                                    description = job.get('description', '')[:500]
                                    
                                    # Extract location
                                    location_data = job.get('location', {})
                                    location = location_data.get('display_name', 'Remote')
                                    
                                    # Skills extraction from description or category
                                    category = job.get('category', {}).get('label', '')
                                    skills = self._extract_skills_from_description(description + ' ' + category)
                                    
                                    # Seniority
                                    seniority = self._extract_seniority(title)
                                    
                                    # Remote check
                                    is_remote = 'remote' in title.lower() or 'remote' in description.lower()
                                    
                                    # Salary data (Adzuna provides this!)
                                    salary_min = job.get('salary_min')
                                    salary_max = job.get('salary_max')
                                    
                                    jobs.append({
                                        'title': title,
                                        'company': company,
                                        'description': description,
                                        'skills': skills or 'N/A',
                                        'seniority': seniority,
                                        'location': location,
                                        'is_remote': is_remote,
                                        'date': job.get('created', datetime.now().strftime('%Y-%m-%d'))[:10],
                                        'source': 'Adzuna'
                                    })
                                except Exception as e:
                                    continue
                            
                            time.sleep(0.3)  # Respect rate limits (slightly longer delay)
                            
                        except Exception as e:
                            print(f"⚠️ Adzuna page {page} ({country}, '{query}') failed: {e}")
                            continue
            
            print(f"✅ Adzuna: {len(jobs)} jobs scraped")
            
        except Exception as e:
            print(f"❌ Adzuna scraping failed: {e}")
        
        return jobs
    
    # ============================================================================
    # HELPER METHODS
    # ============================================================================
    
    def _extract_seniority(self, title: str) -> str:
        """Extract seniority level from job title."""
        title_lower = title.lower()
        
        if any(word in title_lower for word in ['senior', 'sr.', 'sr ', 'lead', 'principal', 'staff']):
            return 'Senior'
        elif any(word in title_lower for word in ['junior', 'jr.', 'jr ', 'entry', 'graduate']):
            return 'Junior'
        elif any(word in title_lower for word in ['mid', 'intermediate']):
            return 'Mid-Level'
        else:
            return 'Mid-Level'
    
    def _extract_skills_from_description(self, description: str) -> str:
        """Extract common tech skills from description."""
        common_skills = [
            'Python', 'JavaScript', 'Java', 'React', 'Node.js', 'AWS', 
            'Docker', 'Kubernetes', 'SQL', 'NoSQL', 'TypeScript', 'Go',
            'Angular', 'Vue', 'Django', 'Flask', 'FastAPI'
        ]
        
        found_skills = [skill for skill in common_skills if skill.lower() in description.lower()]
        return ', '.join(found_skills[:6]) if found_skills else 'N/A'
    
    def _save_to_db(self, df: pd.DataFrame):
        """Save DataFrame to database if db_manager is available."""
        if self.db_manager and not df.empty:
            try:
                inserted = self.db_manager.insert_jobs(df)
                print(f"💾 Saved {inserted} jobs to MongoDB Atlas.")
            except Exception as e:
                print(f"⚠️ Failed to save to database: {e}")

if __name__ == "__main__":
    # Test both modes
    print("=" * 60)
    print("Testing SYNTHETIC mode:")
    print("=" * 60)
    scraper_synthetic = MarketScraper(use_real_data=False)
    df_synthetic = scraper_synthetic.scrape_jobs(10)
    print(df_synthetic[['title', 'company', 'source']].head())
    
    print("\n" + "=" * 60)
    print("Testing REAL API mode:")
    print("=" * 60)
    scraper_real = MarketScraper(use_real_data=True)
    df_real = scraper_real.scrape_jobs(50)
    if not df_real.empty:
        print(df_real[['title', 'company', 'source']].head(10))
        print(f"\n📈 Jobs by source:")
        print(df_real['source'].value_counts())

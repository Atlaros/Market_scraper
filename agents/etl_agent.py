from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from schema.job_schema import JobPosting
import os
from dotenv import load_dotenv

load_dotenv()

class ETLAgent:
    """
    Agent responsible for extracting, transforming, and centralizing job data.
    Standardizes raw text into structured JobPosting objects.
    """
    
    def __init__(self, api_key: str = None):
        if not api_key:
            api_key = os.getenv("GROQ_API_KEY")
            
        self.llm = ChatGroq(
            api_key=api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0
        )
        
        self.parser = PydanticOutputParser(pydantic_object=JobPosting)
        
        self.prompt = PromptTemplate(
            template="""
            You are an expert Data Engineer specializing in HR data standardization.
            Your task is to extract structured information from a raw job listing text and format it into a valid JSON object.
            
            Scan the text carefully for:
            - Job Title (standardize it, e.g. "React Dev" -> "Frontend Developer")
            - Seniority (infer from text if not explicit)
            - Tech Stack (extract main technologies)
            - Salary (if available, extract min/max)
            
            {format_instructions}
            
            RAW JOB DATA:
            {raw_data}
            """,
            input_variables=["raw_data"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()}
        )
        
        self.chain = self.prompt | self.llm | self.parser

    def standardize_job(self, raw_text: str, source: str = "Unknown") -> dict:
        """
        Extract structured data from raw job text.
        
        Args:
            raw_text: Unstructured text dump of the job
            source: Source name (e.g. "RemoteOK")
            
        Returns:
            dict: Standardized job data dict
        """
        try:
            # Clean up text slightly to save tokens
            cleaned_text = raw_text[:6000] # Truncate if too long
            
            result = self.chain.invoke({"raw_data": cleaned_text})
            
            # Inject source if not present or override
            data = result.model_dump()
            data['source'] = source
            
            return data
            
        except Exception as e:
            print(f"⚠️ ETL Agent Error: {e}")
            # Fallback structure on error
            return {
                "title": "Unprocessed Job",
                "company": "Unknown", 
                "source": source,
                "description": raw_text[:200],
                "error": str(e)
            }

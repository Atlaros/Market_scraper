from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

class CareerCoach:
    """
    Agent responsible for assisting the user in the job application process.
    capabilities:
    - Generate personalized Cover Letters
    - Simulate Interview Questions
    """
    
    def __init__(self, api_key: str = None):
        if not api_key:
            api_key = os.getenv("GROQ_API_KEY")
            
        self.llm = ChatGroq(
            api_key=api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0.7 
        )

    def generate_cover_letter(self, cv_text: str, job_description: str, company_name: str, job_title: str) -> str:
        """
        Generate a personalized cover letter based on CV and Job Description.
        """
        prompt = PromptTemplate(
            template="""
            Role: Expert Career Coach and HR Strategist.
            Task: Write a compelling, personalized Cover Letter for a candidate applying for the role of {job_title} at {company}.
            
            CANDIDATE PROFILE (from CV):
            {cv_text}
            
            JOB DESCRIPTION:
            {job_desc}
            
            INSTRUCTIONS:
            1. LANGUAGE: SPANISH (Español). MUST WRITE IN SPANISH.
            2. Tone: Professional, confident, and enthusiastic (but not cheesy).
            3. Match: Explicitly connect the candidate's skills to the job requirements.
            4. Structure:
               - Opening: Why I am writing and why I admire {company}.
               - Body: Specific achievements that prove I can solve their problems.
               - Closing: Call to action for an interview.
            5. Length: Concise (approx 300 words).
            6. Output: Return ONLY the markdown formatted letter text.
            
            COVER LETTER (IN SPANISH):
            """,
            input_variables=["cv_text", "job_desc", "company", "job_title"]
        )
        
        chain = prompt | self.llm | StrOutputParser()
        
        try:
            return chain.invoke({
                "cv_text": cv_text[:3000],  # Limit context
                "job_desc": job_description[:2000],
                "company": company_name,
                "job_title": job_title
            })
        except Exception as e:
            return f"Error generating cover letter: {e}"

    def generate_interview_questions(self, job_description: str, job_title: str) -> str:
        """
        Generate potential interview questions and tips based on the job description.
        """
        prompt = PromptTemplate(
            template="""
            Role: Senior Technical Recruiter.
            Task: Prepare a list of likely interview questions for a candidate applying for {job_title}.
            
            JOB DESCRIPTION:
            {job_desc}
            
            INSTRUCTIONS:
            1. LANGUAGE: SPANISH (Español).
            2. Generate 5-7 challenging, role-specific questions.
            3. For each question provide:
               - The Question.
               - "Qué buscan" (Brief tip on how to answer).
            
            Format: Markdown.
            
            INTERVIEW PREP GUIDE (IN SPANISH):
            """,
            input_variables=["job_desc", "job_title"]
        )
        
        chain = prompt | self.llm | StrOutputParser()
        
        try:
            return chain.invoke({
                "job_desc": job_description[:3000],
                "job_title": job_title
            })
        except Exception as e:
            return f"Error generating interview questions: {e}"

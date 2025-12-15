from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class JobPosting(BaseModel):
    """Normalized schema for a job posting."""
    
    title: str = Field(..., description="Standardized job title (e.g., 'Senior Backend Engineer')")
    company: str = Field(..., description="Name of the hiring company")
    location: str = Field(..., description="Physical location or 'Remote'")
    is_remote: bool = Field(False, description="True if the role is fully remote")
    
    seniority: str = Field(
        "Unknown", 
        description="Seniority level: Junior, Mid-Level, Senior, Lead, Principal, or Unknown"
    )
    
    salary_min: Optional[float] = Field(None, description="Minimum annual salary")
    salary_max: Optional[float] = Field(None, description="Maximum annual salary")
    currency: Optional[str] = Field("USD", description="Currency code (USD, EUR, etc.)")
    
    skills: List[str] = Field(
        default_factory=list, 
        description="List of technical skills and technologies required (e.g., ['Python', 'AWS'])"
    )
    
    description: str = Field(..., description="Full job description text")
    source: str = Field(..., description="Source of the job listing (e.g., 'LinkedIn', 'RemoteOK')")
    url: Optional[str] = Field(None, description="URL to the original job posting")
    date_posted: Optional[str] = Field(None, description="Date posted in ISO format (YYYY-MM-DD)")

    class Config:
        json_schema_extra = {
            "example": {
                "title": "Senior Python Developer",
                "company": "TechCorp",
                "location": "New York, NY",
                "is_remote": True,
                "seniority": "Senior",
                "salary_min": 120000,
                "salary_max": 160000,
                "currency": "USD",
                "skills": ["Python", "Django", "AWS", "PostgreSQL"],
                "description": "We are seeking a Python expert...",
                "source": "RemoteOK",
                "url": "https://remoteok.com/...",
                "date_posted": "2023-10-25"
            }
        }

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
from pymongo import MongoClient
from pymongo.server_api import ServerApi
from datetime import datetime
import pandas as pd
from typing import List, Dict, Optional

class DatabaseManager:
    """Manages MongoDB Atlas connection and operations for job data."""
    
    def __init__(self, connection_string: Optional[str] = None):
        """
        Initialize database connection.
        
        Args:
            connection_string: MongoDB Atlas connection string. 
                             If not provided, will use MONGO_URI env variable.
        """
        self.connection_string = connection_string or os.getenv("MONGO_URI")
        
        if not self.connection_string:
            raise ValueError(
                "MongoDB connection string not provided. "
                "Set MONGO_URI environment variable or pass connection_string parameter."
            )
        
        self.client = None
        self.db = None
        self.jobs_collection = None
        self._connect()
    
    def _connect(self):
        """Establish connection to MongoDB Atlas."""
        try:
            self.client = MongoClient(
                self.connection_string,
                server_api=ServerApi('1'),
                serverSelectionTimeoutMS=5000
            )
            # Test connection
            self.client.admin.command('ping')
            
            # Select database and collection
            self.db = self.client['market_scraper']
            self.jobs_collection = self.db['jobs']
            
            # Create indexes for better performance
            self.jobs_collection.create_index("title")
            self.jobs_collection.create_index("company")
            self.jobs_collection.create_index("date")
            self.jobs_collection.create_index("seniority")
            
            print("✅ Connected to MongoDB Atlas successfully!")
            
        except Exception as e:
            raise ConnectionError(f"Failed to connect to MongoDB Atlas: {e}")
    
    def insert_jobs(self, jobs_df: pd.DataFrame) -> int:
        """
        Insert job listings into MongoDB.
        
        Args:
            jobs_df: DataFrame containing job data
            
        Returns:
            Number of jobs inserted
        """
        if jobs_df.empty:
            return 0
        
        # Convert DataFrame to list of dictionaries
        jobs_data = jobs_df.to_dict('records')
        
        # Add metadata
        for job in jobs_data:
            job['created_at'] = datetime.utcnow()
            job['updated_at'] = datetime.utcnow()
        
        try:
            result = self.jobs_collection.insert_many(jobs_data, ordered=False)
            return len(result.inserted_ids)
        except Exception as e:
            print(f"⚠️ Error inserting jobs: {e}")
            return 0
    
    def get_all_jobs(self, limit: Optional[int] = None, skip: int = 0, recent_only: bool = False) -> pd.DataFrame:
        """
        Retrieve job listings from MongoDB with pagination support.

        Args:
            limit: Maximum number of jobs to retrieve (None for all)
            skip: Number of documents to skip (for pagination)
            recent_only: If True, only get jobs from last 30 days

        Returns:
            DataFrame containing jobs
        """
        try:
            query = {}

            # Filter for recent jobs only if requested
            if recent_only:
                from datetime import datetime, timedelta
                thirty_days_ago = datetime.utcnow() - timedelta(days=30)
                query['created_at'] = {'$gte': thirty_days_ago}

            # Only select necessary fields, exclude metadata
            projection = {
                '_id': 0,
                'created_at': 0,
                'updated_at': 0
            }

            # Build query with sorting (most recent first)
            cursor = self.jobs_collection.find(query, projection).sort("date", -1)
            
            # Apply pagination
            if skip > 0:
                cursor = cursor.skip(skip)
            if limit:
                cursor = cursor.limit(limit)
            
            jobs = list(cursor)

            if not jobs:
                return pd.DataFrame()

            df = pd.DataFrame(jobs)
            return df

        except Exception as e:
            print(f"⚠️ Error retrieving jobs: {e}")
            return pd.DataFrame()

    def get_job_count(self) -> int:
        """Get total number of jobs in database efficiently."""
        try:
            return self.jobs_collection.count_documents({})
        except Exception as e:
            print(f"⚠️ Error counting jobs: {e}")
            return 0
    
    def clear_jobs(self) -> int:
        """
        Clear all job listings from the database.
        
        Returns:
            Number of jobs deleted
        """
        try:
            result = self.jobs_collection.delete_many({})
            return result.deleted_count
        except Exception as e:
            print(f"⚠️ Error clearing jobs: {e}")
            return 0
    
    def update_job(self, filter_dict: Dict, update_dict: Dict) -> bool:
        """
        Update a job listing.
        
        Args:
            filter_dict: Filter criteria to find the job
            update_dict: Fields to update
            
        Returns:
            True if update was successful
        """
        try:
            update_dict['updated_at'] = datetime.utcnow()
            result = self.jobs_collection.update_one(
                filter_dict,
                {'$set': update_dict}
            )
            return result.modified_count > 0
        except Exception as e:
            print(f"⚠️ Error updating job: {e}")
            return False
    
    def search_jobs(self, query: Dict) -> pd.DataFrame:
        """
        Search jobs with custom MongoDB query.
        
        Args:
            query: MongoDB query dictionary
            
        Returns:
            DataFrame of matching jobs
        """
        try:
            jobs = list(self.jobs_collection.find(query, {'_id': 0}))
            return pd.DataFrame(jobs)
        except Exception as e:
            print(f"⚠️ Error searching jobs: {e}")
            return pd.DataFrame()
    
    def close(self):
        """Close database connection."""
        if self.client:
            self.client.close()
            print("✅ MongoDB connection closed.")

if __name__ == "__main__":
    # Test connection
    try:
        db = DatabaseManager()
        print(f"Database has {db.get_job_count()} jobs")
        db.close()
    except Exception as e:
        print(f"❌ Database test failed: {e}")

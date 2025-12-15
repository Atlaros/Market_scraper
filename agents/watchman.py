import pandas as pd
from datetime import datetime
from typing import List, Dict
import json
import os
from dotenv import load_dotenv

load_dotenv()

class WatchmanAgent:
    """
    Agent responsible for monitoring job market changes and alerting users.
    """
    
    def __init__(self, db_manager=None):
        self.db_manager = db_manager

    def check_alerts(self, preferences: Dict, new_jobs: pd.DataFrame) -> List[str]:
        """
        Compare new jobs against user preferences and generate alerts.
        
        Args:
            preferences: Dict with user filters (e.g., {'role': 'Python', 'remote': True})
            new_jobs: DataFrame of recently added jobs
            
        Returns:
            List of alert strings
        """
        if new_jobs.empty:
            return []
            
        alerts = []
        
        # Filter based on preferences
        filtered = new_jobs.copy()
        
        if preferences.get('role'):
            # Simple keyword match
            filtered = filtered[filtered['title'].str.contains(preferences['role'], case=False, na=False)]
            
        if preferences.get('remote'):
            filtered = filtered[filtered['is_remote'] == True]
            
        if preferences.get('min_salary'):
            # Assuming salary_min column exists and is numeric
            if 'salary_min' in filtered.columns:
                filtered = filtered[filtered['salary_min'] >= preferences['min_salary']]
        
        # Generate alerts for matches
        for _, job in filtered.iterrows():
            title = job.get('title', 'Unknown Role')
            company = job.get('company', 'Unknown Company')
            link = job.get('url', '#')
            
            alert_msg = f"🔔 NEW MATCH: **{title}** at {company}"
            alerts.append(alert_msg)
            
        return alerts

    def save_preferences(self, preferences: Dict, filepath="user_prefs.json"):
        """Save user preferences to a local file (simple persistence)."""
        with open(filepath, 'w') as f:
            json.dump(preferences, f)
            
    def load_preferences(self, filepath="user_prefs.json") -> Dict:
        """Load user preferences."""
        if not os.path.exists(filepath):
            return {}
        try:
            with open(filepath, 'r') as f:
                return json.load(f)
        except:
            return {}

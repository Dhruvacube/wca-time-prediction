import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging

logger = logging.getLogger(__name__)

class ProfileAnalyzer:
    """
    Analyzes competitor profiles and generates insights.
    """
    def __init__(self, ensemble, db_connection):
        self.ensemble = ensemble
        self.db = db_connection
        
    def analyze(self, person_id: str) -> dict:
        """
        Full profile analysis for a person.
        """
        query = f"SELECT * FROM model_sequences WHERE person_id = '{person_id}' ORDER BY competition_date"
        df = self.db.execute(query).df()
        
        if df.empty:
            return {}
            
        person_name = df.iloc[0]['person_name']
        country_id = df.iloc[0]['country_id']
        
        profile = {
            'person': {'id': person_id, 'name': person_name, 'country': country_id},
            'events': {}
        }
        
        from .features import FeatureEngineer
        fe = FeatureEngineer()
        
        for event_id, event_df in df.groupby('event_id'):
            features_df = fe.build_features(event_df)
            
            recent_bests = event_df['best'].tail(5).values
            slope = 0.0
            trajectory = 'plateauing'
            if len(recent_bests) >= 5:
                x = np.arange(len(recent_bests))
                slope = np.polyfit(x, recent_bests, 1)[0]
                if slope < -0.1:
                    trajectory = 'improving'
                elif slope > 0.1:
                    trajectory = 'declining'
                    
            seq = []
            prev_date = None
            for _, r in event_df.iterrows():
                d = pd.to_datetime(r['competition_date'])
                gap = (d - prev_date).days if prev_date else 0
                seq.append((r['best'], gap))
                prev_date = d
                
            pred = self.ensemble.predict(person_id, event_id, event_df, features_df, seq)
            
            history = []
            for _, r in event_df.iterrows():
                history.append({
                    'date': str(r['competition_date']),
                    'best': float(r['best']),
                    'average': float(r['average'])
                })
                
            event_profile = {
                'history': history,
                'prediction': pred if pred else {},
                'trajectory': trajectory,
                'trajectory_slope': float(slope),
                'current_rank': {'world': 0, 'country': 0},
                'milestones': []
            }
            
            if trajectory == 'improving' and slope < 0:
                current_pb = event_df['best'].min()
                if pred and pred.get('predicted_best', current_pb) < current_pb:
                    event_profile['milestones'].append({
                        'description': 'Expected to break PB at next competition',
                        'estimated_date': 'Next competition'
                    })
                    
            profile['events'][event_id] = event_profile
            
        return profile

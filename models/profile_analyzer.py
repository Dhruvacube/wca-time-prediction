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
    def __init__(self, ensemble, data_loader):
        self.ensemble = ensemble
        self.data_loader = data_loader
        
    def analyze(self, person_id: str) -> dict:
        """
        Full profile analysis for a person.
        """
        query = f"SELECT * FROM model_sequences WHERE person_id = '{person_id}' ORDER BY competition_date"
        db = self.data_loader.get_db_connection()
        try:
            df = db.execute(query).df()
            ranks_query = f"SELECT event_id, world_rank, country_rank FROM ranks_single WHERE person_id = '{person_id}'"
            try:
                ranks_df = db.execute(ranks_query).df()
            except Exception:
                ranks_df = pd.DataFrame()
        finally:
            db.close()
        
        if df.empty:
            return {}
            
        person_name = df.iloc[0]['person_name']
        country_id = df.iloc[0]['country_id']
        
        profile = {
            'person': {'id': person_id, 'name': person_name, 'country': country_id},
            'events': []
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
                # Format date nicely
                date_str = str(r['competition_date']).split(' ')[0]
                history.append({
                    'date': date_str,
                    'competition': r.get('competition_id', 'Unknown'),
                    'best': float(r['best']),
                    'average': float(r['average'])
                })
                
            pred_dict = {'best': None, 'lower': None, 'upper': None}
            if pred and 'predicted_best' in pred:
                pred_dict = {
                    'best': pred['predicted_best'],
                    'lower': pred.get('confidence_lower'),
                    'upper': pred.get('confidence_upper')
                }
                
            world_rank = 0
            country_rank = 0
            if not ranks_df.empty:
                event_ranks = ranks_df[ranks_df['event_id'] == event_id]
                if not event_ranks.empty:
                    world_rank = int(event_ranks.iloc[0]['world_rank'])
                    country_rank = int(event_ranks.iloc[0]['country_rank'])

            event_profile = {
                'name': event_id, # Can be enhanced to full name later
                'history': history,
                'prediction': pred_dict,
                'trajectory': trajectory,
                'trajectory_symbol': '📈' if trajectory == 'improving' else '📉' if trajectory == 'declining' else '➖',
                'trajectory_text': trajectory.capitalize(),
                'trajectory_slope': float(slope),
                'current_rank': {'world': world_rank, 'country': country_rank},
                'milestones': []
            }
            
            if trajectory == 'improving' and slope < 0:
                current_pb = event_df['best'].min()
                if pred and pred.get('predicted_best', current_pb) < current_pb:
                    event_profile['milestones'].append({
                        'description': 'Expected to break PB at next competition',
                        'estimated_date': 'Next competition'
                    })
                    
            profile['events'].append(event_profile)
            
        return profile

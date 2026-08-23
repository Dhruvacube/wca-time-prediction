import pandas as pd
from datetime import date, timedelta
from pathlib import Path
import yaml
import logging

logger = logging.getLogger(__name__)

def load_config() -> dict:
    """Load the project configuration from config.yaml."""
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class RankingPredictor:
    """
    Predicts future rankings using the ensemble model.
    """
    def __init__(self, ensemble, db_connection):
        self.ensemble = ensemble
        self.db = db_connection
        self.config = load_config()
        self.window_days = self.config.get('model', {}).get('ranking', {}).get('active_competitor_window_days', 365)
        
    def predict_rankings(self, event_id: str, horizon_date: date) -> pd.DataFrame:
        """
        Predict rankings for a specific event at horizon_date.
        """
        cutoff_date = horizon_date - timedelta(days=self.window_days)
        
        query = f"""
            SELECT DISTINCT person_id, person_name, country_id
            FROM model_sequences
            WHERE event_id = '{event_id}'
            AND competition_date >= '{cutoff_date.isoformat()}'
        """
        active_comps = self.db.execute(query).df()
        
        predictions = []
        from .features import FeatureEngineer
        fe = FeatureEngineer()
        
        for _, row in active_comps.iterrows():
            person_id = row['person_id']
            
            hist_query = f"""
                SELECT * FROM model_sequences
                WHERE person_id = '{person_id}' AND event_id = '{event_id}'
                ORDER BY competition_date
            """
            hist_df = self.db.execute(hist_query).df()
            
            if hist_df.empty:
                continue
                
            features_df = fe.build_features(hist_df)
            
            seq = []
            prev_date = None
            for idx, r in hist_df.iterrows():
                d = pd.to_datetime(r['competition_date'])
                gap = (d - prev_date).days if prev_date else 0
                seq.append((r['best'], gap))
                prev_date = d
                
            pred = self.ensemble.predict(person_id, event_id, hist_df, features_df, seq)
            if pred:
                predictions.append({
                    'person_id': person_id,
                    'person_name': row['person_name'],
                    'country_id': row['country_id'],
                    'predicted_best': pred['predicted_best'],
                    'confidence_lower': pred['confidence_lower'],
                    'confidence_upper': pred['confidence_upper'],
                    'current_rank': 0 
                })
                
        res_df = pd.DataFrame(predictions)
        if not res_df.empty:
            res_df = res_df.sort_values('predicted_best').reset_index(drop=True)
            res_df['predicted_rank'] = res_df.index + 1
            
        return res_df

    def predict_top_per_event(self, horizon_date: date) -> dict:
        """
        Predicts top competitors for each event.
        """
        events_query = "SELECT DISTINCT event_id FROM model_sequences"
        events = self.db.execute(events_query).df()['event_id'].tolist()
        
        results = {}
        for event_id in events:
            df = self.predict_rankings(event_id, horizon_date)
            if not df.empty:
                top_10 = df.head(10).to_dict('records')
                results[event_id] = top_10
                
        return results

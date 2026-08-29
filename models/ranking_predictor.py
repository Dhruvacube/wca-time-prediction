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
    def __init__(self, ensemble, data_loader):
        self.ensemble = ensemble
        self.data_loader = data_loader
        self.config = load_config()
        self.window_days = self.config.get('model', {}).get('ranking', {}).get('active_competitor_window_days', 365)
        
    def predict_rankings(self, event_id: str, horizon_date: date) -> pd.DataFrame:
        """
        Predict rankings for a specific event at horizon_date in bulk.
        """
        cutoff_date = horizon_date - timedelta(days=self.window_days)
        
        # 1. Fetch active competitors
        query_active = f"""
            SELECT DISTINCT person_id, person_name, country_id
            FROM model_sequences
            WHERE event_id = '{event_id}'
            AND competition_date >= '{cutoff_date.isoformat()}'
        """
        db = self.data_loader.get_db_connection()
        try:
            active_comps = db.execute(query_active).df()
            
            if active_comps.empty:
                return pd.DataFrame()
                
            active_person_ids = active_comps['person_id'].tolist()
            
            # 2. Fetch all history for active competitors
            person_ids_str = "', '".join(active_person_ids)
            hist_query = f"""
                SELECT * FROM model_sequences
                WHERE event_id = '{event_id}'
                AND person_id IN ('{person_ids_str}')
                ORDER BY person_id, competition_date
            """
            hist_df = db.execute(hist_query).df()
        finally:
            db.close()
            
        if hist_df.empty:
            return pd.DataFrame()
            
        # Also fetch current world ranks for this event
        try:
            db = self.data_loader.get_db_connection()
            ranks_df = db.execute(f"SELECT person_id, world_rank FROM ranks_single WHERE event_id = '{event_id}'").df()
            rank_map = dict(zip(ranks_df['person_id'], ranks_df['world_rank']))
            db.close()
        except Exception:
            rank_map = {}
            
        # 3. Build features in bulk
        import logging
        from .features import FeatureEngineer
        
        # Temporarily suppress feature engineer logging to avoid spam
        fe_logger = logging.getLogger('models.features')
        old_level = fe_logger.level
        fe_logger.setLevel(logging.WARNING)
        fe = FeatureEngineer()
        features_df = fe.build_features(hist_df)
        fe_logger.setLevel(old_level)
        
        # Get only the last feature row for each person
        if not features_df.empty:
            last_features_df = features_df.groupby('person_id').tail(1).copy()
        else:
            last_features_df = pd.DataFrame()
            
        # 4. Classical Predictions (Batch)
        # Instead of fitting ARIMA per person which is incredibly slow, 
        # we will use the fallback EMA for ranking predictions.
        # It's fast and reasonable for bulk web requests.
        from .classical import ClassicalForecaster
        classical = ClassicalForecaster()
        
        c_preds = {}
        # We can just do EMA fallback for speed on rankings
        for person_id, group in hist_df.groupby('person_id'):
            pred_best = classical._ema_fallback(group['best'])
            c_preds[person_id] = pred_best
            
        # 5. LGBM Predictions (Batch)
        l_preds = {}
        if self.ensemble.lgbm and not last_features_df.empty:
            # Drop person_id for predict if it's there
            lgbm_res = self.ensemble.lgbm.predict(last_features_df)
            last_features_df['lgbm_predicted'] = lgbm_res['lgbm_predicted_best'].values
            l_preds = last_features_df.set_index('person_id')['lgbm_predicted'].to_dict()
            
        # 6. GRU Predictions (Batch)
        g_preds = {}
        if self.ensemble.gru and event_id in self.ensemble.gru.models:
            # Build sequence for each person
            seqs = []
            pids = []
            
            for person_id, group in hist_df.groupby('person_id'):
                group = group.sort_values('competition_date')
                seq = []
                prev_date = None
                for idx, r in group.iterrows():
                    d = pd.to_datetime(r['competition_date'])
                    gap = (d - prev_date).days if prev_date else 0
                    seq.append((float(r['best']), float(gap)))
                    prev_date = d
                if seq:
                    seqs.append(seq)
                    pids.append(person_id)
            
            if seqs:
                # Batch predict in deep_sequence
                batch_g_preds = self.ensemble.gru.predict_batch(seqs, event_id)
                if batch_g_preds:
                    g_preds = dict(zip(pids, batch_g_preds))
                    
        # 7. Ensemble the predictions
        predictions = []
        weights = self.ensemble.weights
        
        for _, row in active_comps.iterrows():
            pid = row['person_id']
            preds = {}
            
            if pid in c_preds: preds['classical'] = c_preds[pid]
            if pid in l_preds: preds['lgbm'] = l_preds[pid]
            if pid in g_preds: preds['gru'] = g_preds[pid]
            
            if not preds: continue
                
            total_w = sum(weights.get(k, 0) for k in preds.keys())
            if total_w == 0:
                adj_weights = {k: 1.0/len(preds) for k in preds.keys()}
            else:
                adj_weights = {k: weights.get(k, 0)/total_w for k in preds.keys()}
                
            final_best = sum(adj_weights[k] * preds[k] for k in preds.keys())
            
            predictions.append({
                'person_id': pid,
                'person_name': row['person_name'],
                'country_id': row['country_id'],
                'predicted_best': float(final_best),
                'confidence_lower': float(final_best * 0.95),
                'confidence_upper': float(final_best * 1.05),
                'current_rank': int(rank_map.get(pid, 0)) if rank_map.get(pid, 0) else 'N/A'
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
        db = self.data_loader.get_db_connection()
        try:
            events_query = "SELECT DISTINCT event_id FROM model_sequences"
            events = db.execute(events_query).df()['event_id'].tolist()
        finally:
            db.close()
            
        results = {}
        for event_id in events:
            df = self.predict_rankings(event_id, horizon_date)
            if not df.empty:
                top_10 = df.head(10).to_dict('records')
                results[event_id] = top_10
                
        return results

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging

try:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, AutoETS
except ImportError:
    StatsForecast = None
    AutoARIMA = None
    AutoETS = None

logger = logging.getLogger(__name__)

def load_config() -> dict:
    """Load the project configuration from config.yaml."""
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class ClassicalForecaster:
    """
    Classical forecasting using ARIMA/ETS for time series data.
    """
    def __init__(self):
        self.config = load_config()
        self.min_results = self.config.get('model', {}).get('classical', {}).get('min_results_for_arima', 5)
        
    def _ema_fallback(self, series: pd.Series) -> float:
        """Fallback EMA calculation using last 3 weights."""
        weights = np.array([0.2, 0.3, 0.5])
        vals = series.values[-3:]
        if len(vals) < 3:
            return float(np.mean(vals))
        return float(np.sum(vals * weights))
        
    def fit_predict(self, person_event_series: pd.DataFrame) -> dict:
        """
        Fits AutoARIMA and AutoETS on a chronological dataframe for one person in one event.
        Returns a dictionary with predictions.
        """
        person_event_series = person_event_series.copy()
        
        if len(person_event_series) < self.min_results or StatsForecast is None:
            # Fallback to EMA
            pred_best = self._ema_fallback(person_event_series['best'])
            pred_avg = 0.0
            if 'average' in person_event_series and (person_event_series['average'] > 0).any():
                pred_avg = self._ema_fallback(person_event_series['average'])
            return {
                'predicted_best': pred_best,
                'predicted_avg': pred_avg,
                'model_used': 'ema',
                'confidence_lower': pred_best * 0.9,
                'confidence_upper': pred_best * 1.1
            }
            
        df_best = pd.DataFrame({
            'unique_id': '1',
            'ds': pd.to_datetime(person_event_series['competition_date']),
            'y': person_event_series['best']
        })
        
        try:
            models = [AutoARIMA(), AutoETS()]
            sf = StatsForecast(models=models, freq='D', n_jobs=1)
            sf.fit(df_best)
            preds = sf.predict(h=1, level=[90])
            
            pred_arima = preds['AutoARIMA'].iloc[0]
            pred_ets = preds['AutoETS'].iloc[0]
            final_pred_best = (pred_arima + pred_ets) / 2
            
            lower = (preds['AutoARIMA-lo-90'].iloc[0] + preds['AutoETS-lo-90'].iloc[0]) / 2
            upper = (preds['AutoARIMA-hi-90'].iloc[0] + preds['AutoETS-hi-90'].iloc[0]) / 2
            
            pred_avg = 0.0
            if 'average' in person_event_series and (person_event_series['average'] > 0).any():
                pred_avg = self._ema_fallback(person_event_series['average'])
                
            return {
                'predicted_best': float(final_pred_best),
                'predicted_avg': float(pred_avg),
                'model_used': 'arima_ets',
                'confidence_lower': float(lower),
                'confidence_upper': float(upper)
            }
        except Exception as e:
            logger.warning(f"StatsForecast failed, falling back to EMA: {e}")
            pred_best = self._ema_fallback(person_event_series['best'])
            pred_avg = 0.0
            if 'average' in person_event_series and (person_event_series['average'] > 0).any():
                pred_avg = self._ema_fallback(person_event_series['average'])
            return {
                'predicted_best': pred_best,
                'predicted_avg': pred_avg,
                'model_used': 'ema_fallback',
                'confidence_lower': pred_best * 0.9,
                'confidence_upper': pred_best * 1.1
            }

    def batch_predict(self, model_sequences_df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs StatsForecast in bulk for all person/event groups.
        """
        if model_sequences_df.empty or StatsForecast is None:
            return pd.DataFrame()
            
        # Filter groups with enough data for ARIMA
        grouped = model_sequences_df.groupby(['person_id', 'event_id'])
        counts = grouped.size()
        valid_groups = counts[counts >= self.min_results].index
        
        # Those with not enough data will get EMA
        results = []
        for (pid, eid), group in grouped:
            if (pid, eid) not in valid_groups:
                pred_best = self._ema_fallback(group['best'])
                pred_avg = 0.0
                if 'average' in group.columns and (group['average'] > 0).any():
                    pred_avg = self._ema_fallback(group['average'])
                results.append({
                    'person_id': pid,
                    'event_id': eid,
                    'predicted_best': float(pred_best),
                    'predicted_avg': float(pred_avg)
                })
                
        # Build bulk dataframe for StatsForecast
        valid_df = model_sequences_df.set_index(['person_id', 'event_id']).loc[valid_groups].reset_index()
        if not valid_df.empty:
            sf_df = pd.DataFrame({
                'unique_id': valid_df['person_id'] + '_' + valid_df['event_id'],
                'ds': pd.to_datetime(valid_df['competition_date']),
                'y': valid_df['best']
            })
            
            try:
                models = [AutoARIMA(), AutoETS()]
                sf = StatsForecast(models=models, freq='D', n_jobs=-1)
                sf.fit(sf_df)
                preds = sf.predict(h=1)
                
                for _, row in preds.reset_index().iterrows():
                    pid, eid = row['unique_id'].split('_')
                    pred_arima = row['AutoARIMA']
                    pred_ets = row['AutoETS']
                    final_pred_best = (pred_arima + pred_ets) / 2
                    
                    # Avg fallback for valid groups
                    group = grouped.get_group((pid, eid))
                    pred_avg = 0.0
                    if 'average' in group.columns and (group['average'] > 0).any():
                        pred_avg = self._ema_fallback(group['average'])
                        
                    results.append({
                        'person_id': pid,
                        'event_id': eid,
                        'predicted_best': float(final_pred_best),
                        'predicted_avg': float(pred_avg)
                    })
            except Exception as e:
                logger.warning(f"Bulk StatsForecast failed, falling back to EMA: {e}")
                for (pid, eid), group in valid_df.groupby(['person_id', 'event_id']):
                    pred_best = self._ema_fallback(group['best'])
                    pred_avg = 0.0
                    if 'average' in group.columns and (group['average'] > 0).any():
                        pred_avg = self._ema_fallback(group['average'])
                    results.append({
                        'person_id': pid,
                        'event_id': eid,
                        'predicted_best': float(pred_best),
                        'predicted_avg': float(pred_avg)
                    })
                    
        return pd.DataFrame(results)

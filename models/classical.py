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
        Runs fit_predict for each person/event group.
        """
        results = []
        for (person_id, event_id), group in model_sequences_df.groupby(['person_id', 'event_id']):
            group = group.sort_values('competition_date')
            preds = self.fit_predict(group)
            preds['person_id'] = person_id
            preds['event_id'] = event_id
            results.append(preds)
            
        return pd.DataFrame(results)

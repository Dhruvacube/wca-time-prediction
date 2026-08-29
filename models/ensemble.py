import numpy as np
import pandas as pd
from pathlib import Path
import yaml
import json
import logging
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)

def load_config() -> dict:
    """Load the project configuration from config.yaml."""
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class EnsemblePredictor:
    """
    Combines predictions from Classical, LGBM, and GRU models.
    """
    def __init__(self, config: dict = None):
        self.config = config or load_config()
        self.classical = None
        self.lgbm = None
        self.gru = None
        self.weights = {'classical': 0.33, 'lgbm': 0.34, 'gru': 0.33}
        
    def set_models(self, classical, lgbm, gru) -> None:
        """Set trained model instances."""
        self.classical = classical
        self.lgbm = lgbm
        self.gru = gru
        
    def learn_weights(self, val_predictions: pd.DataFrame) -> None:
        """
        Learns optimal weights using constrained LinearRegression on validation set.
        """
        val_predictions = val_predictions.dropna(subset=['actual_best', 'classical_predicted', 'lgbm_predicted', 'gru_predicted'])
        if len(val_predictions) == 0:
            return
            
        X = val_predictions[['classical_predicted', 'lgbm_predicted', 'gru_predicted']].values
        y = val_predictions['actual_best'].values
        
        lr = LinearRegression(positive=True, fit_intercept=False)
        lr.fit(X, y)
        
        w = lr.coef_
        if w.sum() > 0:
            w = w / w.sum()
            self.weights = {
                'classical': float(w[0]),
                'lgbm': float(w[1]),
                'gru': float(w[2])
            }
            
    def predict(self, person_id: str, event_id: str, df_history: pd.DataFrame, features_df: pd.DataFrame, person_sequence: list) -> dict | None:
        """
        Collects and ensembles predictions.
        """
        preds = {}
        
        # Classical
        if self.classical:
            c_res = self.classical.fit_predict(df_history)
            preds['classical'] = c_res.get('predicted_best')
            
        # LGBM
        if self.lgbm and not features_df.empty:
            l_res = self.lgbm.predict(features_df.tail(1))
            preds['lgbm'] = l_res['lgbm_predicted_best'].iloc[0]
            
        # GRU
        if self.gru:
            g_res = self.gru.predict(person_sequence, event_id)
            if g_res:
                preds['gru'] = g_res.get('gru_predicted_best')
                
        active_models = {k: v for k, v in preds.items() if v is not None and not np.isnan(v)}
        
        if not active_models:
            return None
            
        # Redistribute weights
        total_w = sum(self.weights[k] for k in active_models.keys())
        if total_w == 0:
            adj_weights = {k: 1.0/len(active_models) for k in active_models.keys()}
        else:
            adj_weights = {k: self.weights[k]/total_w for k in active_models.keys()}
            
        final_best = sum(adj_weights[k] * active_models[k] for k in active_models.keys())
        
        # Calculate confidence intervals (heuristic spread)
        vals = list(active_models.values())
        spread = max(vals) - min(vals) if len(vals) > 1 else final_best * 0.1
        margin = min(max(spread, final_best * 0.05), final_best * 0.25)
        
        lower_bound = max(float(final_best - margin), 1.0)
        upper_bound = float(final_best + margin)
        
        return {
            'predicted_best': float(final_best),
            'predicted_average': 0.0, 
            'confidence_lower': lower_bound,
            'confidence_upper': upper_bound,
            'model_contributions': {k: float(adj_weights[k]) for k in active_models.keys()}
        }
        
    def save(self, path: Path) -> None:
        """Save ensemble weights."""
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "ensemble_weights.json", "w") as f:
            json.dump(self.weights, f)
            
    def load(self, path: Path) -> None:
        """Load ensemble weights."""
        weight_file = path / "ensemble_weights.json"
        if weight_file.exists():
            with open(weight_file, "r") as f:
                self.weights = json.load(f)

import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import logging
import lightgbm as lgb
import os

logger = logging.getLogger(__name__)

def load_config() -> dict:
    """Load the project configuration from config.yaml."""
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class GradientBoostPredictor:
    """
    LightGBM model for predicting WCA times.
    """
    def __init__(self, config: dict = None):
        self.config = config or load_config()
        self.lgbm_config = self.config.get('model', {}).get('lgbm', {})
        self.model_best = None
        self.model_average = None
        
        self.device = self.lgbm_config.get('device', 'cpu')
        if self.device == 'auto':
            try:
                ds = lgb.Dataset(np.array([[1, 2], [3, 4]]), label=np.array([1, 2]))
                p = {'device_type': 'gpu', 'verbose': -1}
                lgb.train(p, ds, num_boost_round=1)
                self.device = 'gpu'
            except Exception:
                self.device = 'cpu'
                
    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
        """
        Trains LightGBM models for 'best' and 'average'.
        """
        exclude_cols = ['person_id', 'person_name', 'event_id', 'competition_id', 
                        'competition_date', 'best', 'average', 'country_id', 
                        'round_type_id', 'pos', 'format_id']
        feature_cols = [c for c in train_df.columns if c not in exclude_cols]
        
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'device_type': self.device,
            'verbose': 1
        }
        params.update(self.lgbm_config.get('params', {}))
        
        # Train BEST model
        logger.info("Starting LightGBM training for 'best' times...")
        train_data_best = lgb.Dataset(train_df[feature_cols], label=train_df['best'])
        val_data_best = lgb.Dataset(val_df[feature_cols], label=val_df['best'], reference=train_data_best)
        
        self.model_best = lgb.train(
            params,
            train_data_best,
            valid_sets=[val_data_best],
            callbacks=[
                lgb.early_stopping(stopping_rounds=10),
                lgb.log_evaluation(period=5)
            ]
        )
        
        # Train AVERAGE model
        if 'average' in train_df.columns:
            train_avg = train_df[train_df['average'] > 0]
            val_avg = val_df[val_df['average'] > 0]
            if not train_avg.empty and not val_avg.empty:
                logger.info("Starting LightGBM training for 'average' times...")
                train_data_avg = lgb.Dataset(train_avg[feature_cols], label=train_avg['average'])
                val_data_avg = lgb.Dataset(val_avg[feature_cols], label=val_avg['average'], reference=train_data_avg)
                
                self.model_average = lgb.train(
                    params,
                    train_data_avg,
                    valid_sets=[val_data_avg],
                    callbacks=[
                        lgb.early_stopping(stopping_rounds=10),
                        lgb.log_evaluation(period=5)
                    ]
                )
            
    def predict(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Predicts best and average times.
        """
        exclude_cols = ['person_id', 'person_name', 'event_id', 'competition_id', 
                        'competition_date', 'best', 'average', 'country_id', 
                        'round_type_id', 'pos', 'format_id']
        feature_cols = [c for c in features_df.columns if c not in exclude_cols]
        
        preds = pd.DataFrame(index=features_df.index)
        
        if self.model_best:
            preds['lgbm_predicted_best'] = self.model_best.predict(features_df[feature_cols])
        else:
            preds['lgbm_predicted_best'] = np.nan
            
        if self.model_average:
            preds['lgbm_predicted_average'] = self.model_average.predict(features_df[feature_cols])
        else:
            preds['lgbm_predicted_average'] = np.nan
            
        return preds
        
    def save(self, path: Path) -> None:
        """Save LightGBM models."""
        path.mkdir(parents=True, exist_ok=True)
        if self.model_best:
            self.model_best.save_model(path / "lgbm_best.txt")
        if self.model_average:
            self.model_average.save_model(path / "lgbm_average.txt")
            
    def load(self, path: Path) -> None:
        """Load LightGBM models."""
        best_path = path / "lgbm_best.txt"
        if best_path.exists():
            self.model_best = lgb.Booster(model_file=str(best_path))
        avg_path = path / "lgbm_average.txt"
        if avg_path.exists():
            self.model_average = lgb.Booster(model_file=str(avg_path))

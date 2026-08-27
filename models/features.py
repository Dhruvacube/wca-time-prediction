import pandas as pd
import numpy as np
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

class FeatureEngineer:
    """
    Feature engineering for WCA time-series prediction.
    """
    def __init__(self):
        self.config = load_config()

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Builds temporal and rolling features for a DataFrame of chronologically ordered results.
        Expected columns: person_id, event_id, competition_date, best, average
        """
        if df.empty:
            return df
            
        df = df.copy()
        df['competition_date'] = pd.to_datetime(df['competition_date'])
        df = df.sort_values(by=['person_id', 'event_id', 'competition_date'])
        
        # Calculate rolling features per person and event
        grouped = df.groupby(['person_id', 'event_id'])
        
        logger.info("    -> Calculating rolling means & standard deviations...")
        df['rolling_mean_3'] = grouped['best'].transform(lambda x: x.rolling(3, min_periods=1).mean())
        df['rolling_mean_5'] = grouped['best'].transform(lambda x: x.rolling(5, min_periods=1).mean())
        df['rolling_mean_10'] = grouped['best'].transform(lambda x: x.rolling(10, min_periods=1).mean())
        
        df['rolling_std_3'] = grouped['best'].transform(lambda x: x.rolling(3, min_periods=1).std())
        df['rolling_std_5'] = grouped['best'].transform(lambda x: x.rolling(5, min_periods=1).std())
        
        logger.info("    -> Calculating improvement trajectory (linear regression)...")
        def calculate_slope(series: pd.Series) -> float:
            if len(series) < 2:
                return np.nan
            x = np.arange(len(series))
            return float(np.polyfit(x, series, 1)[0])
            
        df['improvement_rate'] = grouped['best'].transform(lambda x: x.rolling(5, min_periods=2).apply(calculate_slope, raw=False))
        
        logger.info("    -> Calculating competition frequency (90-day window)...")
        def comp_freq(dates: pd.Series) -> list:
            freqs = []
            for i, d in enumerate(dates):
                past_90 = dates.iloc[:i+1][(d - dates.iloc[:i+1]).dt.days <= 90]
                freqs.append(len(past_90))
            return freqs
            
        df['comp_frequency'] = grouped['competition_date'].transform(comp_freq)
        df['total_comps'] = grouped.cumcount() + 1
        
        logger.info("    -> Calculating personal best deltas...")
        df['days_since_last'] = grouped['competition_date'].diff().dt.days
        df['days_since_last'] = df['days_since_last'].fillna(0)
        
        df['personal_best_so_far'] = grouped['best'].transform(lambda x: x.cummin())
        
        df['pct_from_pb'] = (df['best'] - df['personal_best_so_far']) / df['personal_best_so_far']
        df['pct_from_pb'] = df['pct_from_pb'].replace([np.inf, -np.inf], 0).fillna(0)
        
        if 'average' in df.columns:
            df['avg_best_ratio'] = np.where(df['average'] > 0, df['average'] / df['best'], np.nan)
        
        logger.info("    -> Cleaning up missing values...")
        # Drop rows with NaN features (due to rolling windows requiring history)
        df = df.dropna(subset=['rolling_std_3', 'improvement_rate'])
        
        return df

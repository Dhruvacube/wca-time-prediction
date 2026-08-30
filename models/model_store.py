import os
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

class ModelStore:
    """
    Manages saving and loading of all model artifacts.
    """
    def __init__(self, config: dict = None):
        self.config = config or load_config()
        base_dir = self.config.get('paths', {}).get('models_dir', 'training/models')
        self.models_dir = Path(__file__).resolve().parent.parent / base_dir
        
    def get_model_dir(self, snapshot_date: str) -> Path:
        """Returns path to a snapshot dir, creating it if needed."""
        path = self.models_dir / snapshot_date
        path.mkdir(parents=True, exist_ok=True)
        return path
        
    def save_all(self, snapshot_date: str, classical, lgbm, gru, ensemble) -> None:
        """Save all model components."""
        snap_dir = self.get_model_dir(snapshot_date)
        
        if lgbm:
            lgbm.save(snap_dir / "lgbm")
            
        if gru:
            gru.save(snap_dir / "gru")
            
        if ensemble:
            ensemble.save(snap_dir)
            
        logger.info(f"Saved all models to {snap_dir}")
        
    def load_all(self, snapshot_date: str = None) -> dict | None:
        """Loads all model components."""
        if not snapshot_date:
            snapshot_date = self.get_latest_snapshot()
            
        if not snapshot_date:
            logger.warning("No model snapshots found.")
            return None
            
        snap_dir = self.models_dir / snapshot_date
        if not snap_dir.exists():
            return None
            
        from .classical import ClassicalForecaster
        from .gradient_boost import GradientBoostPredictor
        from .deep_sequence import SequencePredictor
        from .ensemble import EnsemblePredictor
        
        classical = ClassicalForecaster()
        
        lgbm = GradientBoostPredictor(self.config)
        lgbm.load(snap_dir / "lgbm")
        
        gru = SequencePredictor()
        gru.load(snap_dir / "gru")
        
        ensemble = EnsemblePredictor(self.config)
        ensemble.load(snap_dir)
        ensemble.set_models(classical, lgbm, gru)
        
        return {
            'classical': classical,
            'lgbm': lgbm,
            'gru': gru,
            'ensemble': ensemble
        }
        
    def list_snapshots(self) -> list[str]:
        """List available snapshot dates."""
        if not self.models_dir.exists():
            return []
        dirs = [d.name for d in self.models_dir.iterdir() if d.is_dir()]
        return sorted(dirs)
        
    def get_latest_snapshot(self) -> str | None:
        """Get the most recent snapshot."""
        snapshots = self.list_snapshots()
        if not snapshots:
            return None
        return snapshots[-1]

    def download_from_huggingface(self, repo_id: str = "dhruvashaw/wca-predictions", snapshot_name: str = "hf_download"):
        """Downloads the pretrained model from Hugging Face hub."""
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            logger.error("huggingface_hub is not installed. Please install it with 'pip install huggingface_hub'.")
            return None
            
        logger.info(f"Downloading models from Hugging Face Hub: {repo_id}...")
        snap_dir = self.get_model_dir(snapshot_name)
        
        try:
            snapshot_download(repo_id=repo_id, local_dir=snap_dir, local_dir_use_symlinks=False)
            logger.info(f"Successfully downloaded models to {snap_dir}")
            return snapshot_name
        except Exception as e:
            logger.error(f"Failed to download from Hugging Face: {e}")
            return None

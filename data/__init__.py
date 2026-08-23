"""WCA data ingestion, freshness management, and person lookup."""

import logging
from pathlib import Path
import yaml
from typing import Any, Dict

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_project_config() -> Dict[str, Any]:
    """Load the project configuration from config.yaml at project root."""
    config_path = PROJECT_ROOT / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}

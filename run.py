"""
Main entry point — launches the Flask web app with data freshness checking.

Usage:
    python run.py
"""

import sys
import logging
from pathlib import Path
import argparse

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-24s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger("wca-app")

PROJECT_ROOT = Path(__file__).resolve().parent


def load_config() -> dict:
    """Loads configuration from config.yaml at project root."""
    path = PROJECT_ROOT / "config.yaml"
    if not path.exists():
        logger.error("Config file not found at %s", path)
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Launch WCA Time Prediction App")
    parser.add_argument("--download-model", action="store_true", help="Download the pre-trained model from Hugging Face before starting")
    args = parser.parse_args()

    config = load_config()

    # ── 1. Initialize data layer ─────────────────────────────────────────
    from data.loader import WCADataLoader
    from data.freshness import DataFreshnessManager

    logger.info("Initializing data layer …")
    loader = WCADataLoader(config)
    freshness = DataFreshnessManager(config)

    # Ensure the DuckDB database exists and is populated
    loader.ensure_database()

    data_date = freshness.get_data_date() or "Unknown"
    logger.info("Data snapshot date: %s", data_date)

    # ── 2. Load trained models (if available) ────────────────────────────
    from models.model_store import ModelStore

    store = ModelStore(config)
    
    if args.download_model:
        store.download_from_huggingface()
        
    models = store.load_all()

    if models:
        logger.info(
            "Loaded trained models from snapshot: %s",
            store.get_latest_snapshot(),
        )
    else:
        logger.warning(
            "No trained models found. The app will run but predictions "
            "will be unavailable. Run `python train.py` to train models."
        )

    # ── 3. Create and launch Flask app ───────────────────────────────────
    from interface.app import create_app

    app = create_app(
        config=config,
        data_loader=loader,
        freshness_manager=freshness,
        model_store=store,
        models=models,
    )

    host = config.get("interface", {}).get("host", "127.0.0.1")
    port = config.get("interface", {}).get("port", 5000)
    debug = config.get("interface", {}).get("debug", False)

    if debug:
        logger.info("Starting development server at http://%s:%d", host, port)
        app.run(host=host, port=port, debug=True)
    else:
        try:
            from waitress import serve
            logger.info("Starting Waitress production server at http://%s:%d (handles async/concurrent requests)", host, port)
            serve(app, host=host, port=port, threads=8)
        except ImportError:
            logger.warning("Waitress not installed. Falling back to Flask dev server at http://%s:%d", host, port)
            app.run(host=host, port=port, debug=False)

if __name__ == "__main__":
    main()

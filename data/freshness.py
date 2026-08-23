import json
import logging
import threading
from pathlib import Path
from datetime import date
from typing import Optional, Callable, Dict, Any

import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class DataFreshnessManager:
    """
    Manages state related to WCA data freshness, tracking download dates,
    prompts, and handling asynchronous data refreshes.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """
        Initializes the manager and loads state from file.

        Args:
            config: Configuration dictionary. If None, loads from config.yaml.
        """
        if config is None:
            config_path = PROJECT_ROOT / "config.yaml"
            if config_path.exists():
                with open(config_path, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}
            else:
                config = {}

        self.config = config
        self.state_file = PROJECT_ROOT / self.config.get("paths", {}).get(
            "state_file", "training/wcadata/state.json"
        )

        self.state: Dict[str, Any] = {
            "last_download_date": None,
            "last_check_date": None,
            "last_declined_date": None,
            "current_snapshot": None,
            "data_export_date": None,
        }

        self._refresh_thread: Optional[threading.Thread] = None
        self._load_state()

    def _load_state(self) -> None:
        """Loads state from the JSON state file if it exists."""
        if self.state_file.exists():
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    loaded_state = json.load(f)
                    self.state.update(loaded_state)
            except Exception as e:
                logger.error(f"Error loading state from {self.state_file}: {e}")

    def _save_state(self) -> None:
        """Saves current state to the JSON state file."""
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving state to {self.state_file}: {e}")

    def should_prompt(self) -> bool:
        """
        Checks if the user should be prompted for an update based on last check date.
        
        Returns:
            bool: True if last_check_date is before today, or if it's missing.
        """
        last_check = self.state.get("last_check_date")
        if not last_check:
            return True
            
        today_str = date.today().isoformat()
        return last_check < today_str

    def record_declined(self) -> None:
        """Records that the user declined to download new data today."""
        today_str = date.today().isoformat()
        self.state["last_declined_date"] = today_str
        self.state["last_check_date"] = today_str
        self._save_state()

    def record_downloaded(self, snapshot_name: str, export_date: str) -> None:
        """
        Records a successful download.
        
        Args:
            snapshot_name (str): The filename of the snapshot.
            export_date (str): The date the data was exported.
        """
        today_str = date.today().isoformat()
        self.state["last_download_date"] = today_str
        self.state["last_check_date"] = today_str
        self.state["current_snapshot"] = snapshot_name
        self.state["data_export_date"] = export_date
        self._save_state()

    def get_current_snapshot(self) -> Optional[str]:
        """
        Gets the current snapshot filename.
        
        Returns:
            Optional[str]: Filename of current snapshot, or None.
        """
        return self.state.get("current_snapshot")

    def get_data_date(self) -> Optional[str]:
        """
        Gets the data export date for display.
        
        Returns:
            Optional[str]: Export date, or None.
        """
        return self.state.get("data_export_date")

    def async_refresh(self, loader: Any, callback: Optional[Callable] = None) -> None:
        """
        Runs loader.download_latest() in a background thread.
        
        Args:
            loader (WCADataLoader): The loader instance to use.
            callback (Optional[Callable]): Optional callback to call when done.
        """
        if self.is_refreshing():
            logger.warning("A refresh is already in progress.")
            return

        def _refresh_task():
            try:
                loader.download_latest()
                
                # Update state based on what loader produced (this would ideally require 
                # loader to return details, but we can do a simplified update here).
                # To be completely accurate, loader would need to return the snapshot name and export date.
                # Assuming loader manages it correctly, we just update the dates here.
                
                today_str = date.today().isoformat()
                self.state["last_check_date"] = today_str
                self.state["last_download_date"] = today_str
                self._save_state()
                
                if callback:
                    callback()
            except Exception as e:
                logger.error(f"Error in async refresh: {e}")
            finally:
                self._refresh_thread = None

        self._refresh_thread = threading.Thread(target=_refresh_task, daemon=True)
        self._refresh_thread.start()

    def is_refreshing(self) -> bool:
        """
        Checks if a background refresh is in progress.
        
        Returns:
            bool: True if refreshing, False otherwise.
        """
        return self._refresh_thread is not None and self._refresh_thread.is_alive()

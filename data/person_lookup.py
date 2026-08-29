import re
import requests
import duckdb
import pandas as pd
import logging
from typing import Dict, Any, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# WCA IDs are 4 digits + 4 uppercase letters + 2 digits, e.g. 2016SHAW01
_WCA_ID_PATTERN = re.compile(r"\d{4}[A-Z]{4}\d{2}")


class PersonLookup:
    """
    Provides methods to look up WCA persons locally in DuckDB and remotely
    via the WCA API, and to fetch their historical results.
    """

    def __init__(self, data_loader, config: Dict[str, Any]) -> None:
        """
        Args:
            data_loader: WCADataLoader instance for db connections.
            config: Configuration dictionary.
        """
        self.data_loader = data_loader
        self.config = config
        self.api_person_url = config.get("data", {}).get(
            "api_person_url",
            "https://www.worldcubeassociation.org/api/v0/persons",
        )

    # ──────────────────────────────────────────────────────────────────────
    # ID parsing
    # ──────────────────────────────────────────────────────────────────────

    def parse_wca_id(self, input_str: str) -> str:
        """
        Extracts a valid WCA ID from a string (URL or raw ID).

        Args:
            input_str: Something like ``2016SHAW01`` or
                       ``https://www.worldcubeassociation.org/persons/2016SHAW01``.

        Returns:
            The uppercase WCA ID.

        Raises:
            ValueError: If no valid WCA ID can be found.
        """
        text = input_str.strip()

        # Try extracting from URL path first
        if "/" in text:
            path = urlparse(text).path
            segments = [s for s in path.split("/") if s]
            for seg in reversed(segments):
                m = _WCA_ID_PATTERN.search(seg.upper())
                if m:
                    return m.group(0)

        # Fallback: search the whole string
        m = _WCA_ID_PATTERN.search(text.upper())
        if m:
            return m.group(0)

        raise ValueError(f"Could not parse valid WCA ID from: {input_str}")

    # ──────────────────────────────────────────────────────────────────────
    # Local lookup
    # ──────────────────────────────────────────────────────────────────────

    def lookup_local(self, wca_id: str) -> Optional[Dict[str, Any]]:
        """
        Queries the ``model_sequences`` table for any row matching this person.

        Returns:
            A dict with at least ``person_id``, ``person_name``, ``country_id``
            or None if not found.
        """
        try:
            db = self.data_loader.get_db_connection()
            try:
                df = db.execute(
                    """
                    SELECT DISTINCT person_id, person_name, country_id
                    FROM model_sequences
                    WHERE person_id = ?
                    LIMIT 1
                    """,
                    [wca_id],
                ).df()
                if not df.empty:
                    return df.iloc[0].to_dict()
                return None
            finally:
                db.close()
        except Exception as e:
            logger.debug("Local lookup failed for %s: %s", wca_id, e)
            return None

    # ──────────────────────────────────────────────────────────────────────
    # Remote validation
    # ──────────────────────────────────────────────────────────────────────

    def validate_remote(self, wca_id: str) -> Dict[str, Any]:
        """
        Checks the WCA public API for the given WCA ID.

        Returns a dict with a ``status`` key:
          - ``found``: person exists (includes ``person`` sub-dict)
          - ``not_found``: 404 from WCA
          - ``network_error``: connection/timeout failure (includes ``message``)
          - ``api_error``: unexpected HTTP status (includes ``code``)
        """
        url = f"{self.api_person_url}/{wca_id}"
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                return {"status": "found", "person": response.json()}
            elif response.status_code == 404:
                return {"status": "not_found"}
            else:
                return {"status": "api_error", "code": response.status_code}
        except requests.exceptions.ConnectionError:
            return {"status": "network_error", "message": "Could not connect to WCA servers."}
        except requests.exceptions.Timeout:
            return {"status": "network_error", "message": "WCA API request timed out."}
        except requests.exceptions.RequestException as e:
            return {"status": "network_error", "message": str(e)}

    # ──────────────────────────────────────────────────────────────────────
    # Historical results
    # ──────────────────────────────────────────────────────────────────────

    def get_person_results(self, wca_id: str) -> pd.DataFrame:
        """
        Returns all ``model_sequences`` rows for this person, chronologically.
        """
        try:
            db = self.data_loader.get_db_connection()
            try:
                return db.execute(
                    """
                    SELECT * FROM model_sequences
                    WHERE person_id = ?
                    ORDER BY event_id, competition_date ASC
                    """,
                    [wca_id],
                ).df()
            finally:
                db.close()
        except Exception:
            return pd.DataFrame()

    def get_person_ranks(self, wca_id: str) -> pd.DataFrame:
        """
        Returns all ``ranks_single`` rows for this person.
        """
        try:
            db = self.data_loader.get_db_connection()
            try:
                return db.execute(
                    """
                    SELECT event_id, world_rank, country_rank FROM ranks_single
                    WHERE person_id = ?
                    """,
                    [wca_id],
                ).df()
            finally:
                db.close()
        except Exception:
            return pd.DataFrame()

    # ──────────────────────────────────────────────────────────────────────
    # Full lookup pipeline
    # ──────────────────────────────────────────────────────────────────────

    def lookup(self, input_str: str) -> Dict[str, Any]:
        """
        Full lookup pipeline: parse ID → check local → if missing, check
        remote → return combined result with status and data.
        """
        try:
            wca_id = self.parse_wca_id(input_str)
        except ValueError as e:
            return {"status": "error", "message": str(e)}

        local = self.lookup_local(wca_id)
        if local:
            return {
                "status": "found_local",
                "person": local,
                "wca_id": wca_id,
            }

        remote = self.validate_remote(wca_id)
        remote["wca_id"] = wca_id
        return remote

import duckdb
import yaml
import requests
import zipfile
import logging
import os
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class WCADataLoader:
    """
    Handles downloading, managing, and ingesting WCA export data into DuckDB.

    Reads configuration from config.yaml at the project root, downloads the
    official WCA TSV export, and loads it into a local DuckDB database. Produces
    a ``model_sequences`` table suitable for time-series model training.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """
        Initializes the loader, sets up paths, and loads config.

        Args:
            config: Optional pre-loaded configuration dict. If None, loads
                    from config.yaml at the project root.
        """
        self.project_root = PROJECT_ROOT
        if config is None:
            config_path = self.project_root / "config.yaml"
            if config_path.exists():
                with open(config_path, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}
            else:
                config = {}
        self.config = config

        self.data_dir = self.project_root / self.config.get("paths", {}).get(
            "data_dir", "training/wcadata"
        )
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.project_root / self.config.get("paths", {}).get(
            "database", "training/wcadata/wca.duckdb"
        )
        self.permalink_path = self.project_root / self.config.get("data", {}).get(
            "permalink_file", "training/wcadata/permalink.txt"
        )

        self.max_snapshots = self.config.get("data", {}).get("max_snapshots", 2)

        skip = set(
            self.config.get("data", {}).get(
                "skip_tables",
                [
                    "scrambles",
                    "result_attempts",
                    "championships",
                    "eligible_country_iso2s_for_championship",
                ],
            )
        )
        all_tables = [
            "persons",
            "competitions",
            "events",
            "results",
            "ranks_single",
            "ranks_average",
            "round_types",
            "formats",
            "countries",
            "continents",
        ]
        self.tables_to_ingest = [t for t in all_tables if t not in skip]

    def _get_permalink_url(self) -> Optional[str]:
        """Reads the permalink URL from file."""
        if self.permalink_path.exists():
            with open(self.permalink_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        return None

    def get_db_connection(self, read_only: bool = True) -> duckdb.DuckDBPyConnection:
        """
        Returns a connection to the DuckDB database.

        Returns:
            duckdb.DuckDBPyConnection: Database connection.
        """
        return duckdb.connect(str(self.db_path), read_only=read_only)

    def check_new_exports(self) -> Optional[Dict[str, str]]:
        """
        Checks for new exports via the WCA API.

        Returns:
            Dictionary with ``export_date`` and ``tsv_url``, or None on failure.
        """
        api_url = self.config.get("data", {}).get(
            "api_export_url",
            "https://www.worldcubeassociation.org/api/v0/export/public",
        )
        try:
            response = requests.get(api_url, timeout=15)
            response.raise_for_status()
            data = response.json()
            return {
                "export_date": data.get("export_date", ""),
                "tsv_url": data.get("tsv_url", ""),
            }
        except Exception as e:
            logger.error("Failed to check new exports: %s", e)
            return None

    def download_latest(self) -> Optional[str]:
        """
        Checks API for latest export, downloads it, and ingests into DuckDB.

        Returns:
            The filename of the downloaded snapshot, or None on failure.
        """
        export_info = self.check_new_exports()
        if not export_info or not export_info.get("tsv_url"):
            logger.error("Could not retrieve latest export info from WCA API.")
            return None

        tsv_url = export_info["tsv_url"]
        export_date = export_info.get("export_date", "unknown")

        timestamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
        filename = f"WCA_export_{export_date}_{timestamp}.tsv.zip"
        zip_path = self.data_dir / filename

        logger.info("Downloading latest export from %s …", tsv_url)

        try:
            response = requests.get(tsv_url, stream=True, timeout=600)
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            downloaded = 0
            with open(zip_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded * 100 // total
                        print(f"\r  Downloading: {pct}% ({downloaded >> 20} MB)", end="", flush=True)
            print()  # newline after progress

            self.ingest_from_zip(zip_path)
            self._cleanup_old_snapshots()
            return filename

        except Exception as e:
            logger.error("Failed to download or ingest latest export: %s", e)
            if zip_path.exists():
                zip_path.unlink()
            return None

    def ingest_from_zip(self, zip_path: Path) -> None:
        """
        Unzips the archive and ingests selected tables into DuckDB.

        Creates or replaces the ``model_sequences`` materialized table containing
        per-person, per-event chronological result sequences joined with
        competition dates.

        Args:
            zip_path: Path to the downloaded TSV zip archive.
        """
        logger.info("Ingesting from zip: %s", zip_path)
        extract_dir = self.data_dir / "_temp_extract"
        extract_dir.mkdir(exist_ok=True)

        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)

            conn = self.get_db_connection(read_only=False)

            for table in self.tables_to_ingest:
                tsv_file = extract_dir / f"WCA_export_{table}.tsv"
                if tsv_file.exists():
                    logger.info("  Ingesting table: %s", table)
                    tsv_str = str(tsv_file).replace("\\", "/")
                    conn.execute(f"DROP TABLE IF EXISTS {table}")
                    conn.execute(
                        f"""
                        CREATE TABLE {table} AS
                        SELECT * FROM read_csv('{tsv_str}',
                            header = true,
                            delim = '\t',
                            quote = '',
                            auto_detect = true,
                            ignore_errors = true
                        )
                        """
                    )
                    count = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                    logger.info("    → %s rows", f"{count:,}")
                else:
                    logger.warning("  File %s not found in zip.", tsv_file.name)

            # Build model_sequences table ─────────────────────────────────────
            # The v2 schema uses: results columns include personId, personName,
            # personCountryId, competitionId, eventId, roundTypeId, formatId,
            # best, average, pos.
            # competitions columns include: id, name, year, month, day, …
            logger.info("  Creating model_sequences table …")
            conn.execute("DROP TABLE IF EXISTS model_sequences")
            conn.execute(
                """
                CREATE TABLE model_sequences AS
                SELECT
                    r.person_id     AS person_id,
                    r.person_name   AS person_name,
                    r.person_country_id AS country_id,
                    r.event_id      AS event_id,
                    r.competition_id AS competition_id,
                    make_date(
                        CAST(c.year AS INTEGER),
                        CAST(c.month AS INTEGER),
                        CAST(c.day AS INTEGER)
                    ) AS competition_date,
                    CAST(r.best AS INTEGER) AS best,
                    CAST(r.average AS INTEGER) AS average,
                    r.round_type_id AS round_type_id,
                    CAST(r.pos AS INTEGER) AS pos,
                    r.format_id     AS format_id
                FROM results r
                JOIN competitions c ON r.competition_id = c.id
                WHERE CAST(r.best AS INTEGER) > 0
                ORDER BY r.person_id, r.event_id, competition_date
                """
            )
            seq_count = conn.execute("SELECT count(*) FROM model_sequences").fetchone()[0]
            logger.info("    → model_sequences: %s rows", f"{seq_count:,}")

            conn.close()

        except Exception as e:
            logger.error("Error during ingestion: %s", e)
            raise
        finally:
            # Clean up extraction directory
            if extract_dir.exists():
                for f in extract_dir.rglob("*"):
                    if f.is_file():
                        f.unlink()
                for d in sorted(extract_dir.rglob("*"), reverse=True):
                    if d.is_dir():
                        d.rmdir()
                if extract_dir.exists():
                    extract_dir.rmdir()

    def _cleanup_old_snapshots(self) -> None:
        """Deletes older zip snapshots, keeping only the configured maximum."""
        snapshots = sorted(
            self.data_dir.glob("WCA_export_*.tsv.zip"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in snapshots[self.max_snapshots :]:
            logger.info("Deleting old snapshot: %s", old.name)
            old.unlink()

    def ensure_database(self) -> None:
        """
        Checks if DuckDB exists and has data. If not, ingests from the latest
        local zip. If no local zip is available, attempts a download.
        """
        needs_ingest = False
        if not self.db_path.exists():
            needs_ingest = True
        else:
            try:
                conn = self.get_db_connection()
                result = conn.execute(
                    "SELECT count(*) FROM information_schema.tables "
                    "WHERE table_name = 'model_sequences'"
                ).fetchone()
                if result is None or result[0] == 0:
                    needs_ingest = True
                else:
                    row_count = conn.execute(
                        "SELECT count(*) FROM model_sequences"
                    ).fetchone()
                    if row_count is None or row_count[0] == 0:
                        needs_ingest = True
                conn.close()
            except Exception:
                needs_ingest = True

        if needs_ingest:
            snapshots = sorted(
                self.data_dir.glob("WCA_export_*.tsv.zip"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if snapshots:
                logger.info(
                    "Database missing or empty — ingesting from %s",
                    snapshots[0].name,
                )
                self.ingest_from_zip(snapshots[0])
            else:
                logger.info(
                    "No local snapshots found. Downloading latest from WCA …"
                )
                self.download_latest()

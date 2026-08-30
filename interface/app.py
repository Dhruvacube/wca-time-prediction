"""
Flask web application for WCA Time Predictions.

Styled after the Dell 1996 design language defined in DESIGN.md.
Provides routes for future rankings, "who will be #1", and individual
competitor profile analysis.
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for
from pathlib import Path
from typing import Any, Dict, Optional, Union
from datetime import date, timedelta
import logging
import yaml

logger = logging.getLogger(__name__)


# ─── Jinja filter ────────────────────────────────────────────────────────────

def format_time(centiseconds: Union[int, float, None]) -> str:
    """Convert centiseconds to a human-readable WCA time string."""
    if centiseconds is None:
        return "-"
    try:
        cs = int(round(float(centiseconds)))
    except (ValueError, TypeError):
        return "-"

    if cs == -1:
        return "DNF"
    if cs == -2:
        return "DNS"
    if cs <= 0:
        return "-"

    minutes = cs // 6000
    seconds = (cs % 6000) // 100
    hundredths = cs % 100

    if minutes > 0:
        return f"{minutes}:{seconds:02d}.{hundredths:02d}"
    return f"{seconds}.{hundredths:02d}"


# ─── App factory ─────────────────────────────────────────────────────────────

def create_app(
    config: Optional[Dict[str, Any]] = None,
    data_loader=None,
    freshness_manager=None,
    model_store=None,
    models: Optional[Dict] = None,
) -> Flask:
    """
    Create and configure the Flask application.

    Args:
        config: Project configuration dict (from config.yaml).
        data_loader: ``WCADataLoader`` instance.
        freshness_manager: ``DataFreshnessManager`` instance.
        model_store: ``ModelStore`` instance.
        models: Dict of pre-loaded model instances (from ``ModelStore.load_all``).
    """
    app = Flask(__name__)

    # ── store references on the app ──────────────────────────────────────
    app.config["APP_CONFIG"] = config or {}
    app.data_loader = data_loader
    app.freshness = freshness_manager
    app.model_store = model_store
    app.models = models  # may be None if not yet trained

    # Resolve helpers from models dict
    app.ensemble = models.get("ensemble") if models else None
    app.ranking_predictor = None
    app.profile_analyzer = None

    # If we have an ensemble + a data_loader, build the higher-level predictors
    if app.ensemble and data_loader:
        try:
            from models.ranking_predictor import RankingPredictor
            from models.profile_analyzer import ProfileAnalyzer

            app.ranking_predictor = RankingPredictor(app.ensemble, data_loader)
            app.profile_analyzer = ProfileAnalyzer(app.ensemble, data_loader)
        except Exception as e:
            logger.warning("Could not initialize ranking/profile predictors: %s", e)

    # ── Load events list from DuckDB ─────────────────────────────────────
    app.events_list = []
    if data_loader:
        try:
            db = data_loader.get_db_connection()
            rows = db.execute(
                "SELECT id, name FROM events ORDER BY rank"
            ).fetchall()
            app.events_list = [{"id": r[0], "name": r[1]} for r in rows]
            db.close()
        except Exception as e:
            logger.warning("Could not load events list: %s", e)
            app.events_list = [
                {"id": "333", "name": "3x3x3 Cube"},
                {"id": "222", "name": "2x2x2 Cube"},
                {"id": "444", "name": "4x4x4 Cube"},
                {"id": "555", "name": "5x5x5 Cube"},
                {"id": "333oh", "name": "3x3x3 One-Handed"},
                {"id": "pyram", "name": "Pyraminx"},
                {"id": "minx", "name": "Megaminx"},
                {"id": "sq1", "name": "Square-1"},
                {"id": "clock", "name": "Clock"},
                {"id": "skewb", "name": "Skewb"},
            ]

    # ── data date for display ────────────────────────────────────────────
    data_date = "Unknown"
    if freshness_manager:
        data_date = freshness_manager.get_data_date() or "Unknown"
    app.config["DATA_DATE"] = data_date

    # ── Register Jinja filter ────────────────────────────────────────────
    app.jinja_env.filters["format_time"] = format_time

    # ── Person lookup helper ─────────────────────────────────────────────
    app._person_lookup = None
    if data_loader:
        try:
            from data.person_lookup import PersonLookup

            app._person_lookup = PersonLookup(data_loader, config or {})
        except Exception as e:
            logger.warning("Could not initialize PersonLookup: %s", e)

    # ──────────────────────────────────────────────────────────────────────
    # Routes
    # ──────────────────────────────────────────────────────────────────────

    @app.route("/")
    def home():
        models_missing = app.models is None
        return render_template("home.html", data_date=app.config["DATA_DATE"], models_missing=models_missing)

    @app.route("/api/download-models", methods=["POST"])
    def download_models():
        if app.model_store:
            try:
                snapshot = app.model_store.download_from_huggingface()
                if snapshot:
                    app.models = app.model_store.load_all(snapshot)
                    app.ensemble = app.models.get("ensemble") if app.models else None
                    if app.ensemble and app.data_loader:
                        from models.ranking_predictor import RankingPredictor
                        from models.profile_analyzer import ProfileAnalyzer
                        app.ranking_predictor = RankingPredictor(app.ensemble, app.data_loader)
                        app.profile_analyzer = ProfileAnalyzer(app.ensemble, app.data_loader)
                    return jsonify({"status": "success", "snapshot": snapshot})
                else:
                    return jsonify({"status": "error", "message": "Failed to download models"}), 500
            except Exception as e:
                return jsonify({"status": "error", "message": str(e)}), 500
        return jsonify({"status": "error", "message": "Model store not available"}), 500

    # ── Rankings ─────────────────────────────────────────────────────────

    @app.route("/rankings", methods=["GET", "POST"])
    def rankings():
        events = app.events_list
        predictions = None
        event_name = None
        horizon_date_str = None

        if request.method == "POST":
            event_id = request.form.get("event", "333")
            horizon = request.form.get("horizon", "3mo")
            custom_date = request.form.get("custom_date", "")

            # Resolve the event display name
            event_name = event_id
            for ev in events:
                if ev["id"] == event_id:
                    event_name = ev["name"]
                    break

            # Resolve horizon to a date
            today = date.today()
            horizon_map = {
                "1mo": timedelta(days=30),
                "3mo": timedelta(days=90),
                "6mo": timedelta(days=180),
                "1yr": timedelta(days=365),
            }
            if custom_date:
                try:
                    horizon_date = date.fromisoformat(custom_date)
                except ValueError:
                    horizon_date = today + timedelta(days=90)
            else:
                horizon_date = today + horizon_map.get(horizon, timedelta(days=90))

            horizon_date_str = horizon_date.isoformat()

            # Get predictions
            if app.ranking_predictor:
                try:
                    pred_df = app.ranking_predictor.predict_rankings(event_id, horizon_date)
                    if pred_df is not None and not pred_df.empty:
                        predictions = pred_df.to_dict("records")
                except Exception as e:
                    logger.error("Ranking prediction failed: %s", e)

        return render_template(
            "rankings.html",
            events=events,
            predictions=predictions,
            event_name=event_name,
            horizon_date=horizon_date_str,
            data_date=app.config["DATA_DATE"],
        )

    # ── Top predictions ("Who will be #1") ───────────────────────────────

    @app.route("/top-predictions")
    def top_predictions():
        events = app.events_list
        predictions = None
        horizon = request.args.get("horizon", "3mo")

        today = date.today()
        horizon_map = {
            "1mo": timedelta(days=30),
            "3mo": timedelta(days=90),
            "6mo": timedelta(days=180),
            "1yr": timedelta(days=365),
        }
        horizon_date = today + horizon_map.get(horizon, timedelta(days=90))

        if app.ranking_predictor:
            try:
                predictions = app.ranking_predictor.predict_top_per_event(horizon_date)
            except Exception as e:
                logger.error("Top-per-event prediction failed: %s", e)

        # Assign tint colors to events for display
        tints = ["sage", "salmon", "peach", "lime", "sky", "steel", "periwinkle", "olive"]
        event_tints = {}
        for i, ev in enumerate(events):
            event_tints[ev["id"]] = tints[i % len(tints)]

        return render_template(
            "top_predictions.html",
            events=events,
            predictions=predictions,
            event_tints=event_tints,
            horizon=horizon,
            horizon_date=horizon_date.isoformat(),
            data_date=app.config["DATA_DATE"],
        )

    # ── Competitor profile ───────────────────────────────────────────────

    @app.route("/competitor", methods=["GET", "POST"])
    def competitor():
        if request.method == "POST":
            raw_input = request.form.get("wca_id", "").strip()
            if not raw_input:
                return render_template(
                    "competitor.html",
                    error="Please enter a WCA ID or profile URL.",
                    data_date=app.config["DATA_DATE"],
                )

            # Try to parse and redirect
            if app._person_lookup:
                try:
                    wca_id = app._person_lookup.parse_wca_id(raw_input)
                    return redirect(url_for("competitor_profile", wca_id=wca_id))
                except ValueError:
                    return render_template(
                        "competitor.html",
                        error=f"Could not parse a valid WCA ID from: {raw_input}",
                        data_date=app.config["DATA_DATE"],
                    )
            else:
                # Naive fallback: take last path segment
                wca_id = raw_input.strip("/").split("/")[-1].upper()
                return redirect(url_for("competitor_profile", wca_id=wca_id))

        return render_template("competitor.html", data_date=app.config["DATA_DATE"])

    @app.route("/competitor/<wca_id>")
    def competitor_profile(wca_id: str):
        error = None
        profile = None
        wca_id = wca_id.upper()

        if app._person_lookup:
            lookup_result = app._person_lookup.lookup(wca_id)
            status = lookup_result.get("status")

            if status == "found_local":
                # Person is in our data → run analysis
                if app.profile_analyzer:
                    try:
                        profile = app.profile_analyzer.analyze(wca_id)
                    except Exception as e:
                        logger.error("Profile analysis failed for %s: %s", wca_id, e)
                        profile = _basic_profile(app._person_lookup, wca_id)
                else:
                    profile = _basic_profile(app._person_lookup, wca_id)
            elif status == "found":
                error = "no_data"  # found on WCA but not in our snapshot
            elif status == "not_found":
                error = "not_found"
            elif status == "network_error":
                error = "network_error"
            else:
                error = "not_found"
        else:
            error = "not_found"

        return render_template(
            "competitor.html",
            wca_id=wca_id,
            profile=profile,
            error=error,
            data_date=app.config["DATA_DATE"],
        )

    # ── Data refresh API ─────────────────────────────────────────────────

    @app.route("/api/refresh-status")
    def refresh_status():
        should_prompt = False
        is_refreshing = False
        if app.freshness:
            should_prompt = app.freshness.should_prompt()
            is_refreshing = app.freshness.is_refreshing()
        return jsonify({
            "should_prompt": should_prompt,
            "is_refreshing": is_refreshing,
            "data_date": app.config["DATA_DATE"],
        })

    @app.route("/api/refresh-accept", methods=["POST"])
    def refresh_accept():
        if app.freshness and app.data_loader:
            app.freshness.async_refresh(app.data_loader)
        return jsonify({"status": "started"})

    @app.route("/api/refresh-decline", methods=["POST"])
    def refresh_decline():
        if app.freshness:
            app.freshness.record_declined()
        return jsonify({"status": "declined"})

    # ── Error handlers ───────────────────────────────────────────────────

    @app.errorhandler(404)
    def page_not_found(e):
        return render_template("home.html", data_date=app.config["DATA_DATE"]), 404

    @app.errorhandler(500)
    def internal_error(e):
        return render_template("home.html", data_date=app.config["DATA_DATE"]), 500

    return app


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _basic_profile(person_lookup, wca_id: str) -> Optional[Dict]:
    """Build a basic profile dict from raw results when no trained model is
    available (i.e. models not yet trained)."""
    try:
        results_df = person_lookup.get_person_results(wca_id)
        if results_df.empty:
            return None

        person = person_lookup.lookup_local(wca_id)
        ranks_df = person_lookup.get_person_ranks(wca_id)
        
        profile = {
            "person": {
                "id": wca_id,
                "name": person.get("person_name", wca_id) if person else wca_id,
                "country": person.get("country_id", "") if person else "",
            },
            "events": [],
        }

        for event_id, edf in results_df.groupby("event_id"):
            edf = edf.sort_values("competition_date")
            history = []
            for _, row in edf.iterrows():
                date_str = str(row["competition_date"]).split(' ')[0]
                history.append({
                    "date": date_str,
                    "competition": row.get("competition_id", "Unknown"),
                    "best": int(row["best"]),
                    "average": int(row["average"]),
                })
                
            world_rank = 0
            country_rank = 0
            if not ranks_df.empty:
                event_ranks = ranks_df[ranks_df['event_id'] == event_id]
                if not event_ranks.empty:
                    world_rank = int(event_ranks.iloc[0]['world_rank'])
                    country_rank = int(event_ranks.iloc[0]['country_rank'])
                
            event_profile = {
                "name": event_id,
                "history": history,
                "prediction": {"best": None, "lower": None, "upper": None},
                "trajectory": "unknown",
                "trajectory_symbol": "➖",
                "trajectory_text": "Unknown",
                "trajectory_slope": 0.0,
                "current_rank": {"world": world_rank, "country": country_rank},
                "milestones": [],
            }
            profile["events"].append(event_profile)

        return profile
    except Exception as e:
        logger.error("Failed to build basic profile for %s: %s", wca_id, e)
        return None

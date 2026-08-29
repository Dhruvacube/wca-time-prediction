"""
Standalone training script for the WCA time-series prediction ensemble.

Usage:
    python train.py                 # Full training pipeline
    python train.py --ingest-only   # Just ingest data into DuckDB
    python train.py --event 333     # Train only for a specific event
    python train.py --skip-gru      # Skip the slow deep-learning model
    python train.py --cpu-only      # Force CPU even if GPU is available
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta

import yaml
import numpy as np
import pandas as pd
import duckdb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-24s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger("train")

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
    parser = argparse.ArgumentParser(
        description="Train WCA time-series prediction models."
    )
    parser.add_argument(
        "--ingest-only",
        action="store_true",
        help="Just ingest data into DuckDB, don't train",
    )
    parser.add_argument(
        "--event",
        type=str,
        default=None,
        help="Train only for a specific event ID (e.g. 333)",
    )
    parser.add_argument(
        "--skip-gru",
        action="store_true",
        help="Skip the slow GRU training",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force CPU even if GPU available",
    )
    args = parser.parse_args()

    config = load_config()

    # ── 1. Data ingestion ────────────────────────────────────────────────
    from data.loader import WCADataLoader

    logger.info("Initializing data layer …")
    loader = WCADataLoader(config)
    loader.ensure_database()

    if args.ingest_only:
        logger.info("Ingest-only mode — exiting after data ingestion.")
        return

    # ── 2. Load training data from DuckDB ────────────────────────────────
    logger.info("Loading model_sequences from DuckDB …")
    conn = loader.get_db_connection()

    event_filter = ""
    if args.event:
        event_filter = f"WHERE event_id = '{args.event}'"

    df = conn.execute(
        f"""
        SELECT person_id, person_name, country_id, event_id,
               competition_id, competition_date, best, average,
               round_type_id, pos, format_id
        FROM model_sequences
        {event_filter}
        ORDER BY person_id, event_id, competition_date
        """
    ).df()

    if df.empty:
        logger.error("No data found in model_sequences. Cannot train.")
        sys.exit(1)

    logger.info("Loaded %s rows from model_sequences.", f"{len(df):,}")
    df["competition_date"] = pd.to_datetime(df["competition_date"])

    # ── 3. Temporal train / validation split ─────────────────────────────
    split_months = config.get("model", {}).get("train_val_split_months", 6)
    max_date = df["competition_date"].max()
    split_date = max_date - pd.DateOffset(months=split_months)

    train_df = df[df["competition_date"] <= split_date].copy()
    val_df = df[df["competition_date"] > split_date].copy()

    logger.info(
        "Temporal split at %s  →  train: %s rows, val: %s rows",
        split_date.date(),
        f"{len(train_df):,}",
        f"{len(val_df):,}",
    )

    start_time = time.time()

    # ── 4. Classical forecaster ──────────────────────────────────────────
    from models.classical import ClassicalForecaster

    logger.info("Training Classical Forecaster (ARIMA / ETS) …")
    classical = ClassicalForecaster()
    # Classical model is fit-on-predict (per person/event), so no bulk fit step.

    # ── 5. Feature engineering + Gradient boost ──────────────────────────
    from models.features import FeatureEngineer
    from models.gradient_boost import GradientBoostPredictor

    logger.info("Engineering features …")
    fe = FeatureEngineer()
    train_features = fe.build_features(train_df)
    val_features = fe.build_features(val_df)

    logger.info(
        "Features: train %s rows, val %s rows",
        f"{len(train_features):,}",
        f"{len(val_features):,}",
    )

    logger.info("Training LightGBM …")
    lgbm = GradientBoostPredictor(config)
    if not train_features.empty and not val_features.empty:
        lgbm.train(train_features, val_features)
    else:
        logger.warning("Insufficient feature data for LightGBM — skipping.")

    # ── 6. GRU sequence model ────────────────────────────────────────────
    from models.deep_sequence import SequencePredictor

    gru = None
    if not args.skip_gru:
        logger.info("Preparing sequences for GRU …")
        gru = SequencePredictor()

        if args.cpu_only:
            import torch
            gru.device = torch.device("cpu")

        # Build sequences: per person per event, list of (best_time, days_gap)
        sequences_by_event: dict[str, list] = {}
        for event_id, edf in train_df.groupby("event_id"):
            person_seqs = []
            for person_id, pdf in edf.groupby("person_id"):
                pdf = pdf.sort_values("competition_date")
                seq = []
                prev = None
                for _, row in pdf.iterrows():
                    d = row["competition_date"]
                    gap = (d - prev).days if prev is not None else 0
                    seq.append((float(row["best"]), float(gap)))
                    prev = d
                if len(seq) >= 2:
                    person_seqs.append(seq)
            sequences_by_event[event_id] = person_seqs

        logger.info("Training GRU models for %d events …", len(sequences_by_event))
        gru.train(sequences_by_event)
    else:
        logger.info("Skipping GRU training (--skip-gru).")

    # ── 7. Ensemble weight learning ──────────────────────────────────────
    from models.ensemble import EnsemblePredictor

    logger.info("Learning ensemble weights on validation set …")
    ensemble = EnsemblePredictor(config)
    ensemble.set_models(classical, lgbm, gru)

    # Collect validation predictions for a sample of val rows
    val_sample = val_df.groupby(["person_id", "event_id"]).last().reset_index()
    if len(val_sample) > 2000:
        val_sample = val_sample.sample(2000, random_state=42)

    # Pre-filter training history for only the people in val_sample
    pid_eid_set = set(zip(val_sample['person_id'], val_sample['event_id']))
    
    # 1. Classical Batch Prediction
    # We pass the relevant histories to batch_predict
    histories_for_val = train_df[
        train_df[['person_id', 'event_id']].apply(tuple, axis=1).isin(pid_eid_set)
    ]
    # Keep only those with at least 3 comps
    group_sizes = histories_for_val.groupby(['person_id', 'event_id']).size()
    valid_groups = group_sizes[group_sizes >= 3].index
    histories_for_val = histories_for_val[histories_for_val[['person_id', 'event_id']].apply(tuple, axis=1).isin(valid_groups)]
    
    val_preds_list = []
    
    if not histories_for_val.empty:
        # Classical
        logger.info("Batch predicting classical models for validation...")
        c_preds_df = classical.batch_predict(histories_for_val)
        c_preds_map = c_preds_df.set_index(['person_id', 'event_id'])['predicted_best'].to_dict() if not c_preds_df.empty else {}
        
        # LGBM
        logger.info("Batch predicting LGBM models for validation...")
        lgbm_preds_map = {}
        if lgbm.model_best:
            # Rebuild features for just the histories we need
            feats = fe.build_features(histories_for_val)
            if not feats.empty:
                last_feats = feats.groupby(['person_id', 'event_id']).tail(1).copy()
                l_res = lgbm.predict(last_feats)
                last_feats['lgbm_predicted'] = l_res['lgbm_predicted_best'].values
                lgbm_preds_map = last_feats.set_index(['person_id', 'event_id'])['lgbm_predicted'].to_dict()
                
        # GRU
        logger.info("Batch predicting GRU models for validation...")
        gru_preds_map = {}
        if gru:
            for eid, group in histories_for_val.groupby('event_id'):
                seqs = []
                pids = []
                for pid, p_group in group.groupby('person_id'):
                    p_group = p_group.sort_values('competition_date')
                    seq = []
                    prev = None
                    for _, r in p_group.iterrows():
                        d = r['competition_date']
                        gap = (d - prev).days if prev is not None else 0
                        seq.append((float(r['best']), float(gap)))
                        prev = d
                    seqs.append(seq)
                    pids.append(pid)
                    
                if seqs:
                    batch_preds = gru.predict_batch(seqs, eid)
                    if batch_preds:
                        for p, p_pred in zip(pids, batch_preds):
                            gru_preds_map[(p, eid)] = p_pred
                            
        # Merge results
        for _, row in val_sample.iterrows():
            key = (row['person_id'], row['event_id'])
            if key not in valid_groups:
                continue
            val_preds_list.append({
                "actual_best": row['best'],
                "classical_predicted": c_preds_map.get(key),
                "lgbm_predicted": lgbm_preds_map.get(key),
                "gru_predicted": gru_preds_map.get(key),
            })

    if val_preds_list:
        val_preds_df = pd.DataFrame(val_preds_list)
        ensemble.learn_weights(val_preds_df)
        logger.info("Ensemble weights: %s", ensemble.weights)

    # ── 8. Save all models ───────────────────────────────────────────────
    from models.model_store import ModelStore

    store = ModelStore(config)
    snapshot_date = datetime.now().strftime("%Y-%m-%d")
    store.save_all(snapshot_date, classical, lgbm, gru, ensemble)

    # ── 9. Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - start_time

    # Compute quick validation metrics
    if val_preds_list:
        vp = pd.DataFrame(val_preds_list).dropna(subset=["actual_best"])
        for col in ["classical_predicted", "lgbm_predicted", "gru_predicted"]:
            valid = vp.dropna(subset=[col])
            if not valid.empty:
                mae = np.mean(np.abs(valid["actual_best"] - valid[col]))
                rmse = np.sqrt(np.mean((valid["actual_best"] - valid[col]) ** 2))
                label = col.replace("_predicted", "").upper()
                logger.info("  %s  →  MAE %.1f cs,  RMSE %.1f cs", label, mae, rmse)

    print()
    print("=" * 56)
    print("  TRAINING COMPLETE")
    print("=" * 56)
    print(f"  Time elapsed   : {timedelta(seconds=int(elapsed))}")
    print(f"  Split date     : {split_date.date()}")
    print(f"  Data snapshot  : {snapshot_date}")
    if args.event:
        print(f"  Event filter   : {args.event}")
    print(f"  Models saved   : training/models/{snapshot_date}/")
    print("=" * 56)
    print()


if __name__ == "__main__":
    main()

# WCA Time Prediction

Machine learning system that predicts future World Cube Association competition results using an ensemble of time-series models.

## Features

- **Future Rankings Prediction** — predict leaderboards for any WCA event at any future date
- **Who Will Be #1** — see predicted top competitors across all 17 WCA events  
- **Competitor Profile Analysis** — individual trajectory analysis, predictions, and milestone forecasting
- **Auto-updating data** — daily prompt to refresh from official WCA export
- **Retro Dell 1996 Interface** — A highly stylized UI resembling classic web design with ribbon cards, black page frames, and rigid typography.

## Quick Start

### Prerequisites
- Python 3.11+
- (Optional) NVIDIA GPU with CUDA for faster training

### Setup
```bash
# Create and activate virtual environment
python -m venv env
# Windows:
env\Scripts\activate
# Linux/Mac:
source env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Download & Ingest Data
```bash
# Ingest the WCA export into the local database
python train.py --ingest-only
```

### Train Models
If you wish to train the models yourself:
```bash
# Full training (may take 1-2 hours on CPU)
python train.py

# Quick training (skip deep learning model)
python train.py --skip-gru

# Train for a specific event only
python train.py --event 333

# Force CPU training
python train.py --cpu-only
```

### Download Pre-trained Models
If you don't want to train the models from scratch, you can easily download the pre-trained weights from Hugging Face:
```bash
# Start the web app and automatically download models if missing
python run.py --download-model
```
Alternatively, you can start the app without the flag (`python run.py`) and click the "Download Models" button on the web interface homepage.

### Run the Web App
```bash
python run.py
# Open http://localhost:5000 in your browser
```

## Architecture

The system uses a 4-layer architecture:
1. **Data Layer**: Manages the ingestion of the WCA TSV export, updates the local DuckDB database (`wca.duckdb`), and tracks freshness. Results are stored in centiseconds (with special handling for DNF/DNS).
2. **Models Layer**: Responsible for feature engineering and training. Employs a stacked ensemble approach:
   - **Classical Models**: ARIMA/ETS for statistical baseline predictions.
   - **Gradient Boosting**: LightGBM over engineered features (e.g., recent moving averages, event frequency).
   - **Deep Sequence Model**: PyTorch GRU that captures non-linear long-term sequences.
   - **Ensemble Predictor**: Combines the predictions from all three base models into a final result.
3. **Interface Layer**: A Flask web application providing visualizations, built with a strict Dell 1996 retro aesthetic (Arial Black, solid borders, colored ribbon cards).
4. **Configuration Layer**: A central `config.yaml` to orchestrate paths, model hyperparameters, and interface settings.

### Data Flow
1. **WCA TSV Export** → Extracted and processed into sequences.
2. **DuckDB Storage** → High-performance analytical queries on historical data.
3. **Feature Engineering** → Transformation of raw sequence data into trainable inputs.
4. **Model Training** → Splitting chronologically to train the ensemble.
5. **Predictions** → Served dynamically via the Flask frontend.

## Configuration

All settings in `config.yaml`:
- `paths` — data directory (`training/wcadata`), model directory (`training/models`), database location (`training/wcadata/wca.duckdb`).
- `data` — API URLs, snapshot retention count.
- `model` — hyperparameters for each model family (e.g. learning rate, GRU hidden size).
- `interface` — Flask host/port settings.

## Project Structure

```text
d:\Projects\wca-time-prediction\
├── config.yaml             # Main configuration
├── train.py                # Standalone training script
├── run.py                  # Main web app entry point
├── README.md               # Project documentation
├── requirements.txt        # Python dependencies
├── env/                    # Python virtual environment (Python 3.13)
├── data/                   # Data layer components
│   ├── loader.py
│   ├── freshness.py
│   └── person_lookup.py
├── models/                 # Model layer components
│   ├── features.py
│   ├── classical.py
│   ├── gradient_boost.py
│   ├── deep_sequence.py
│   ├── ensemble.py
│   ├── ranking_predictor.py
│   ├── profile_analyzer.py
│   └── model_store.py
├── interface/              # Web interface components
│   ├── app.py
│   ├── static/             # CSS / JS / Images
│   └── templates/          # HTML Templates
└── training/               # Persistent data and artifacts
    ├── wcadata/            # WCA exports and DuckDB database
    └── models/             # Trained model artifacts by snapshot date
```

## Data Source

Official WCA Results Export: https://www.worldcubeassociation.org/export/results
Data is © World Cube Association and used per their export terms.

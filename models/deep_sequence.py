import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
import yaml
import logging
import json

logger = logging.getLogger(__name__)

def load_config() -> dict:
    """Load the project configuration from config.yaml."""
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class WCASequenceDataset(Dataset):
    """
    Dataset for WCA sequences.
    """
    def __init__(self, sequences: list, sequence_length: int):
        self.sequences = sequences
        self.sequence_length = sequence_length
        
    def __len__(self) -> int:
        return len(self.sequences)
        
    def __getitem__(self, idx: int) -> tuple:
        seq = self.sequences[idx]
        if len(seq) > self.sequence_length + 1:
            seq = seq[-(self.sequence_length + 1):]
            
        input_seq = seq[:-1]
        target = seq[-1][0]
        
        pad_len = self.sequence_length - len(input_seq)
        if pad_len > 0:
            input_seq = [(0.0, 0.0)] * pad_len + input_seq
            
        return torch.tensor(input_seq, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)

class GRUModel(nn.Module):
    """
    GRU Neural Network for time-series.
    """
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return out.squeeze(-1)

class SequencePredictor:
    """
    Deep Sequence predictor using PyTorch GRU.
    """
    def __init__(self):
        self.config = load_config()
        self.seq_config = self.config.get('model', {}).get('gru', {})
        self.sequence_length = self.seq_config.get('sequence_length', 10)
        self.hidden_size = self.seq_config.get('hidden_size', 64)
        self.num_layers = self.seq_config.get('num_layers', 2)
        self.dropout = self.seq_config.get('dropout', 0.2)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.type == 'cpu':
            logger.warning("CUDA not available, falling back to CPU for GRU.")
            
        self.models = {}
        self.norm_params = {}
        
    def train(self, sequences_by_event: dict) -> None:
        """
        Trains one GRU model per event.
        """
        epochs = self.seq_config.get('epochs', 10)
        batch_size = self.seq_config.get('batch_size', 32)
        lr = self.seq_config.get('learning_rate', 0.001)
        
        for event_id, persons_seqs in sequences_by_event.items():
            if len(persons_seqs) < 100:
                logger.info(f"Skipping event {event_id} due to insufficient sequences (<100)")
                continue
                
            all_times = [item[0] for seq in persons_seqs for item in seq]
            mean_time = np.mean(all_times)
            std_time = np.std(all_times)
            if std_time == 0:
                std_time = 1.0
                
            self.norm_params[event_id] = {'mean': float(mean_time), 'std': float(std_time)}
            
            norm_seqs = []
            for seq in persons_seqs:
                if len(seq) < 2:
                    continue
                norm_seq = [((t - mean_time) / std_time, gap) for t, gap in seq]
                norm_seqs.append(norm_seq)
                
            dataset = WCASequenceDataset(norm_seqs, self.sequence_length)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            
            model = GRUModel(2, self.hidden_size, self.num_layers, self.dropout).to(self.device)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            criterion = nn.MSELoss()
            
            model.train()
            for epoch in range(epochs):
                for batch_x, batch_y in dataloader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    optimizer.zero_grad()
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    
            self.models[event_id] = model
            
    def predict(self, person_sequence: list, event_id: str) -> dict | None:
        """
        Predicts next time for a person's sequence.
        """
        if event_id not in self.models or event_id not in self.norm_params:
            return None
            
        model = self.models[event_id]
        model.eval()
        params = self.norm_params[event_id]
        
        norm_seq = [((t - params['mean']) / params['std'], gap) for t, gap in person_sequence]
        if len(norm_seq) > self.sequence_length:
            norm_seq = norm_seq[-self.sequence_length:]
            
        pad_len = self.sequence_length - len(norm_seq)
        if pad_len > 0:
            norm_seq = [(0.0, 0.0)] * pad_len + norm_seq
            
        input_tensor = torch.tensor([norm_seq], dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            output = model(input_tensor)
            
        pred_norm = output.item()
        pred_best = (pred_norm * params['std']) + params['mean']
        
        return {
            'gru_predicted_best': float(pred_best),
            'confidence': 0.8
        }

    def predict_batch(self, sequences_list: list, event_id: str) -> list | None:
        """
        Predicts next time for a list of sequences simultaneously.
        """
        if event_id not in self.models or event_id not in self.norm_params:
            return None
            
        model = self.models[event_id]
        model.eval()
        params = self.norm_params[event_id]
        
        batch_tensors = []
        for person_sequence in sequences_list:
            norm_seq = [((t - params['mean']) / params['std'], gap) for t, gap in person_sequence]
            if len(norm_seq) > self.sequence_length:
                norm_seq = norm_seq[-self.sequence_length:]
                
            pad_len = self.sequence_length - len(norm_seq)
            if pad_len > 0:
                norm_seq = [(0.0, 0.0)] * pad_len + norm_seq
            batch_tensors.append(norm_seq)
            
        input_tensor = torch.tensor(batch_tensors, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            
        # outputs shape will be [batch_size]
        if outputs.dim() == 0:
            outputs = outputs.unsqueeze(0)
            
        preds_norm = outputs.cpu().numpy()
        preds_best = (preds_norm * params['std']) + params['mean']
        
        return preds_best.tolist()
        
    def save(self, path: Path) -> None:
        """Save models and norm params."""
        path.mkdir(parents=True, exist_ok=True)
        state_dicts = {e: m.state_dict() for e, m in self.models.items()}
        torch.save(state_dicts, path / "models.pth")
        
        with open(path / "norm_params.json", "w") as f:
            json.dump(self.norm_params, f)
            
    def load(self, path: Path) -> None:
        """Load models and norm params."""
        models_path = path / "models.pth"
        params_path = path / "norm_params.json"
        
        if params_path.exists():
            with open(params_path, "r") as f:
                self.norm_params = json.load(f)
                
        if models_path.exists():
            state_dicts = torch.load(models_path, map_location=self.device)
            for event_id, state in state_dicts.items():
                model = GRUModel(2, self.hidden_size, self.num_layers, self.dropout)
                model.load_state_dict(state)
                model.to(self.device)
                self.models[event_id] = model

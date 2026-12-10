"""
Persistence, Baseline LSTM, and Mask-Concat LSTM (Lipton et al., 2016) forecasters.
Ported unchanged from the predecessor project (already causal / bug-fixed).
"""
import torch
import torch.nn as nn


class PersistenceBaseline:
    """
    Causal persistence baseline: predicts the future PM2.5 trajectory using the
    last genuinely-observed PM2.5 value in the input window (not a zeroed/imputed
    stand-in), so it is not artificially crippled by simulated outages.
    """
    def __init__(self, target_idx=11, n_out=10):
        self.target_idx = target_idx
        self.n_out = n_out

    def predict(self, x, mask=None):
        if isinstance(x, torch.Tensor):
            B, T, D = x.shape
            if mask is not None:
                target_mask = mask[:, :, self.target_idx]  # (B, T)
                preds = torch.zeros(B, self.n_out, device=x.device)
                for b in range(B):
                    valid_indices = torch.where(target_mask[b] == 1.0)[0]
                    if len(valid_indices) > 0:
                        last_valid_step = valid_indices[-1]
                        val = x[b, last_valid_step, self.target_idx]
                    else:
                        val = x[b, -1, self.target_idx]  # fallback to imputed
                    preds[b, :] = val
                return preds
            else:
                last_val = x[:, -1, self.target_idx].unsqueeze(1)
                return last_val.repeat(1, self.n_out)
        else:
            import numpy as np
            last_val = x[:, -1, self.target_idx:self.target_idx + 1]
            return np.repeat(last_val, self.n_out, axis=1)


class BaselineLSTM(nn.Module):
    """Standard multivariate LSTM forecaster, mask-blind (causal forward-fill input only)."""
    def __init__(self, input_dim=12, hidden_dim=50, n_out=10, num_layers=1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_out = n_out
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_dim, n_out)

    def forward(self, x, mask=None, delta=None):
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        return self.head(last_hidden)


class MaskConcatLSTM(nn.Module):
    """Ablation baseline following Lipton et al. (2016): concatenates mask with input."""
    def __init__(self, input_dim=12, hidden_dim=50, n_out=10, num_layers=1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_out = n_out
        self.lstm = nn.LSTM(input_size=input_dim * 2, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_dim, n_out)

    def forward(self, x, mask, delta=None):
        if mask is None:
            mask = torch.ones_like(x)
        concat_input = torch.cat([x, mask], dim=-1)
        lstm_out, _ = self.lstm(concat_input)
        last_hidden = lstm_out[:, -1, :]
        return self.head(last_hidden)

"""
Replication of Base Paper Architectures (Karnati et al., Springer 2025, Neural Computing & Applications)
Forecasting models:
  1. Bi-LSTM (Bidirectional LSTM, 50 units forward + 50 units backward)
  2. CNN-LSTM (Conv1D 64 filters kernel=2 + MaxPool + LSTM 50 units)
  3. GRU (Gated Recurrent Unit, 50 units)
  4. Standard LSTM (50 units)
Coupled with both:
  - Base Paper Imputation (Offline Ffill+Bfill, KNN, Linear Interpolation)
  - Proposed mu-Gate Universal Adapter
"""
import torch
import torch.nn as nn
from src.models.missingness_aware_lstm import FeatureGatingModule


class BiLSTMForecaster(nn.Module):
    """Bidirectional LSTM forecaster following Karnati et al. (2025)."""
    def __init__(self, input_dim=12, hidden_dim=50, n_out=10):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_out = n_out
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        # Bidirectional outputs 2 * hidden_dim
        self.head = nn.Linear(hidden_dim * 2, n_out)

    def forward(self, x, mask=None, delta=None):
        _, (h_n, _) = self.bilstm(x)
        # h_n: (num_layers * num_directions, B, H) = (2, B, H) for num_layers=1, bidirectional=True.
        # h_n[0] is the forward direction's final (fully-accumulated, t=T-1) hidden state.
        # h_n[1] is the backward direction's final (fully-accumulated, t=0) hidden state --
        # NOT out[:, -1, hidden_dim:], which is the backward pass's *first* processed step
        # (backward recurrence runs T-1 -> 0) and therefore carries almost no context.
        # Fixed 2026-11: see CHANGELOG.md.
        last_hidden = torch.cat([h_n[0], h_n[1]], dim=-1)
        return self.head(last_hidden)


class CNNLSTMForecaster(nn.Module):
    """
    CNN-LSTM forecaster following Karnati et al. (2025):
    Conv1D (64 filters, kernel size 2) -> ReLU -> MaxPool1d -> LSTM (50 units) -> Linear head.
    """
    def __init__(self, input_dim=12, conv_filters=64, kernel_size=2, hidden_dim=50, n_out=10):
        super().__init__()
        self.input_dim = input_dim
        self.conv_filters = conv_filters
        self.hidden_dim = hidden_dim
        self.n_out = n_out
        
        # Conv1D expects shape (Batch, Channels, Length) -> transpose input
        self.conv1d = nn.Conv1d(
            in_channels=input_dim,
            out_channels=conv_filters,
            kernel_size=kernel_size,
            padding=1
        )
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2, stride=1, padding=0)
        
        self.lstm = nn.LSTM(
            input_size=conv_filters,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )
        self.head = nn.Linear(hidden_dim, n_out)

    def forward(self, x, mask=None, delta=None):
        # x: (Batch, Seq_len, Input_dim) -> (Batch, Input_dim, Seq_len)
        x_trans = x.transpose(1, 2)
        c_out = self.pool(self.relu(self.conv1d(x_trans)))
        # Back to (Batch, Seq_len, Conv_filters)
        c_trans = c_out.transpose(1, 2)
        lstm_out, _ = self.lstm(c_trans)
        last_hidden = lstm_out[:, -1, :]
        return self.head(last_hidden)


class GRUForecaster(nn.Module):
    """Standard Gated Recurrent Unit (GRU) forecaster following Karnati et al. (2025)."""
    def __init__(self, input_dim=12, hidden_dim=50, n_out=10):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_out = n_out
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )
        self.head = nn.Linear(hidden_dim, n_out)

    def forward(self, x, mask=None, delta=None):
        gru_out, _ = self.gru(x)
        last_hidden = gru_out[:, -1, :]
        return self.head(last_hidden)


class GatedModelWrapper(nn.Module):
    """Universal mu-Gate input adapter wrapped around any base temporal model."""
    def __init__(self, base_model, input_dim=12):
        super().__init__()
        self.adapter = FeatureGatingModule(input_dim=input_dim)
        self.base_model = base_model

    def forward(self, x, mask=None, delta=None):
        if mask is None:
            mask = torch.ones_like(x)
        x_gated, _ = self.adapter(x, mask)
        return self.base_model(x_gated, mask=mask, delta=delta)

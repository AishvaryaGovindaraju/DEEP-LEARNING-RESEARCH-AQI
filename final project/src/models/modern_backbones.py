"""
Backbone-agnostic forecasters (DLinear, TCN) and wrappers equipping any
backbone with mu-Gate or mask-concatenation. Ported unchanged from the
predecessor project.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.missingness_aware_lstm import FeatureGatingModule


class SeriesDecomposition(nn.Module):
    """Series decomposition block for DLinear (Zeng et al., AAAI 2023)."""
    def __init__(self, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        pad_len = self.kernel_size - 1
        x_trans = x.permute(0, 2, 1)
        x_padded = F.pad(x_trans, (pad_len, 0), mode='replicate')
        trend = self.avg(x_padded).permute(0, 2, 1)
        seasonal = x - trend
        return trend, seasonal


class DLinearForecaster(nn.Module):
    """DLinear: Are Transformers Effective for Time Series? (AAAI 2023)."""
    def __init__(self, input_dim=12, seq_len=5, pred_len=10, kernel_size=3):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.decom = SeriesDecomposition(kernel_size=kernel_size)
        self.linear_trend = nn.Linear(seq_len * input_dim, pred_len)
        self.linear_seasonal = nn.Linear(seq_len * input_dim, pred_len)

    def forward(self, x, mask=None, delta=None):
        B, T, D = x.shape
        trend, seasonal = self.decom(x)
        trend_flat = trend.reshape(B, T * D)
        seasonal_flat = seasonal.reshape(B, T * D)
        return self.linear_trend(trend_flat) + self.linear_seasonal(seasonal_flat)


class Chomp1d(nn.Module):
    """Ensures strict causality in 1D convolutions by trimming future padding."""
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """Causal dilated residual block for TCN (Bai et al., 2018)."""
    def __init__(self, in_channels, out_channels, kernel_size=2, stride=1, dilation=1, padding=1, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNForecaster(nn.Module):
    """Temporal Convolutional Network Forecaster (Bai et al., 2018)."""
    def __init__(self, input_dim=12, seq_len=5, pred_len=10, num_channels=[32, 32], kernel_size=2, dropout=0.1):
        super().__init__()
        layers = []
        for i in range(len(num_channels)):
            dilation_size = 2 ** i
            in_ch = input_dim if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]
            padding = (kernel_size - 1) * dilation_size
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size=kernel_size, stride=1,
                                         dilation=dilation_size, padding=padding, dropout=dropout))
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(num_channels[-1], pred_len)

    def forward(self, x, mask=None, delta=None):
        x_trans = x.permute(0, 2, 1)
        conv_out = self.network(x_trans)
        last_step = conv_out[:, :, -1]
        return self.head(last_step)


class UniversalGatedForecaster(nn.Module):
    """
    Equips any backbone (LSTM, TCN, DLinear) with the mu-Gate missingness adapter.

    The gating equation itself (g_t = sigmoid(W_x x_t + W_m m_t + b_g);
    x_tilde_t = g_t * x_t + (1 - g_t) * c) used to be reimplemented inline here,
    duplicating src/models/missingness_aware_lstm.py's FeatureGatingModule. Both
    copies were mathematically identical at the time, but any future edit to one
    and not the other would have silently made "mu-Gate" mean two different things
    across experiments. Consolidated 2026-11 to share one module -- see CHANGELOG.md.
    """
    def __init__(self, backbone_type='lstm', input_dim=12, seq_len=5, pred_len=10):
        super().__init__()
        self.backbone_type = backbone_type
        self.input_dim = input_dim

        self.gate_module = FeatureGatingModule(input_dim=input_dim)

        if backbone_type == 'lstm':
            self.backbone = nn.LSTM(input_size=input_dim, hidden_size=50, num_layers=1, batch_first=True)
            self.head = nn.Linear(50, pred_len)
        elif backbone_type == 'tcn':
            self.backbone = TCNForecaster(input_dim=input_dim, seq_len=seq_len, pred_len=pred_len, num_channels=[32, 32])
            self.head = None
        elif backbone_type == 'dlinear':
            self.backbone = DLinearForecaster(input_dim=input_dim, seq_len=seq_len, pred_len=pred_len)
            self.head = None
        else:
            raise ValueError(f"Unsupported backbone_type: {backbone_type}")

    def forward(self, x, mask=None, delta=None):
        if mask is None:
            mask = torch.ones_like(x)
        x_gated, _ = self.gate_module(x, mask)

        if self.backbone_type == 'lstm':
            lstm_out, _ = self.backbone(x_gated)
            return self.head(lstm_out[:, -1, :])
        return self.backbone(x_gated)


class MaskConcatWrapper(nn.Module):
    """Mask-concatenation wrapper (Lipton et al., 2016) for any backbone."""
    def __init__(self, backbone_type='lstm', input_dim=12, seq_len=5, pred_len=10):
        super().__init__()
        self.backbone_type = backbone_type
        concat_dim = input_dim * 2

        if backbone_type == 'lstm':
            self.backbone = nn.LSTM(input_size=concat_dim, hidden_size=50, num_layers=1, batch_first=True)
            self.head = nn.Linear(50, pred_len)
        elif backbone_type == 'tcn':
            self.backbone = TCNForecaster(input_dim=concat_dim, seq_len=seq_len, pred_len=pred_len, num_channels=[32, 32])
            self.head = None
        elif backbone_type == 'dlinear':
            self.backbone = DLinearForecaster(input_dim=concat_dim, seq_len=seq_len, pred_len=pred_len)
            self.head = None
        else:
            raise ValueError(f"Unsupported backbone_type: {backbone_type}")

    def forward(self, x, mask=None, delta=None):
        if mask is None:
            mask = torch.ones_like(x)
        concat_input = torch.cat([x, mask], dim=-1)
        if self.backbone_type == 'lstm':
            lstm_out, _ = self.backbone(concat_input)
            return self.head(lstm_out[:, -1, :])
        return self.backbone(concat_input)

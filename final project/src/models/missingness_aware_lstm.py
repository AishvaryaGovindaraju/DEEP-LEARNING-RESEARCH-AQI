"""
Proposed Missingness-Aware Feature-Gated LSTM (mu-Gate).

Note on architectural novelty (carried over honestly from the predecessor
project's own audit, not softened here): the gate
    g_t = sigmoid(W_x x_t + W_m m_t + b_g)
    x_tilde_t = g_t * x_t + (1 - g_t) * c
is mathematically a standard Gated Linear Unit / channel-attention gate
conditioned on a missingness mask, not a new mechanism. Its value in this
project is empirical (parameter-efficient robustness under structured sensor
failures) and architectural (backbone-agnostic plug-in), not novelty of the
gating equation itself. See GRU-D (src/models/grud.py) for the mechanism
this project's base paper actually proposes, now benchmarked directly.
"""
import torch
import torch.nn as nn


class FeatureGatingModule(nn.Module):
    """
    Lightweight feature-wise missingness-aware gating module (mu-Gate).
    g_t = sigmoid(W_x x_t + W_m m_t + b_g)
    x_tilde_t = g_t * x_t + (1 - g_t) * c
    """
    def __init__(self, input_dim=12):
        super().__init__()
        self.input_dim = input_dim
        self.W_x = nn.Linear(input_dim, input_dim, bias=False)
        self.W_m = nn.Linear(input_dim, input_dim, bias=True)
        self.sigmoid = nn.Sigmoid()
        self.c_fallback = nn.Parameter(torch.zeros(input_dim))

    def forward(self, x, mask):
        if mask is None:
            mask = torch.ones_like(x)
        gate = self.sigmoid(self.W_x(x) + self.W_m(mask))
        x_gated = gate * x + (1.0 - gate) * self.c_fallback.unsqueeze(0).unsqueeze(0)
        return x_gated, gate


class MissingnessAwareLSTM(nn.Module):
    """FeatureGatingModule + standard 50-unit LSTM forecaster."""
    def __init__(self, input_dim=12, hidden_dim=50, n_out=10, num_layers=1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_out = n_out
        self.gate_module = FeatureGatingModule(input_dim=input_dim)
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_dim, n_out)

    def forward(self, x, mask=None, delta=None):
        if mask is None:
            mask = torch.ones_like(x)
        x_gated, gate = self.gate_module(x, mask)
        lstm_out, _ = self.lstm(x_gated)
        last_hidden = lstm_out[:, -1, :]
        return self.head(last_hidden)

    def get_gate_weights(self, x, mask=None):
        if mask is None:
            mask = torch.ones_like(x)
        _, gate = self.gate_module(x, mask)
        return gate

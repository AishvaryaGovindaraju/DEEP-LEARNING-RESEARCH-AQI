"""
GRU-D forecaster -- Che, Purushotham, Cho, Sontag & Liu (2018),
"Recurrent Neural Networks for Multivariate Time Series with Missing Values",
Scientific Reports 8:6085, DOI 10.1038/s41598-018-24271-9.

This is this project's named base paper's own method, implemented here so it
is an actually-benchmarked baseline rather than only a literature citation
(the single highest-leverage gap identified in the project assessment).

Adaptation notes (fixed-cadence, discrete time):
  - GRU-D's original delta_t is a continuous elapsed time between irregular
    observations (ICU telemetry). CPCB records here are regularized to an
    exact 8-hour cadence (see data/DATA_DICTIONARY.md), so delta_t reduces to
    an integer step-count since the last observation of each channel --
    computed by src.data.causal_pipeline.compute_step_deltas and carried
    through the dataset as `delta`.
  - GRU-D's input-decay term blends the last-observed value x'_t^d with the
    empirical training mean: x_hat = m*x + (1-m)*(gamma_x * x' + (1-gamma_x) * mean).
    Because this project's causal pipeline already causally forward-fills
    missing entries before scaling (see causal_pipeline.py), the provided
    `x` tensor already equals x'_t at any missing position by construction
    -- so x'_t does not need a separate cache; `x` is reused directly in the
    decay blend below. This is an implementation simplification, not a
    change to the decay mechanism itself.
  - The empirical mean is supplied in SCALED (0,1) space via
    `x_mean_scaled`, computed once by the training script from the fitted
    pipeline's scaler and training means, so the decay target lives in the
    same space as the rest of the forward pass.

Diagonal decay constraint: Che et al. constrain the input-decay weight
matrix W_gamma_x to be diagonal, making each channel's decay independent of
the others. That is implemented here as an elementwise (D,) weight vector
rather than a full (D, D) matrix with the off-diagonal zeroed, which is
numerically identical and avoids wasting parameters on entries that would
be masked to zero.
"""
import torch
import torch.nn as nn


class GRUDCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Input decay (diagonal: per-channel independent decay rate)
        self.w_gamma_x = nn.Parameter(torch.zeros(input_dim))
        self.b_gamma_x = nn.Parameter(torch.zeros(input_dim))

        # Hidden-state decay (full H x D projection from per-channel delta to hidden decay)
        self.gamma_h_linear = nn.Linear(input_dim, hidden_dim)

        # GRU-D gates: W_* on x_hat, U_* on h_hat, V_* on mask m
        self.W_r = nn.Linear(input_dim, hidden_dim, bias=False)
        self.U_r = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V_r = nn.Linear(input_dim, hidden_dim, bias=True)

        self.W_z = nn.Linear(input_dim, hidden_dim, bias=False)
        self.U_z = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V_z = nn.Linear(input_dim, hidden_dim, bias=True)

        self.W_h = nn.Linear(input_dim, hidden_dim, bias=False)
        self.U_h = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V_h = nn.Linear(input_dim, hidden_dim, bias=True)

    def forward(self, x_t, m_t, delta_t, h_prev, x_mean_scaled):
        """
        x_t, m_t, delta_t: (B, D)
        h_prev: (B, H)
        x_mean_scaled: (D,) empirical per-channel mean in scaled [0,1] space
        """
        # Input decay toward the empirical mean (x_t already equals the causally
        # forward-filled last observation at missing positions; see module docstring)
        gamma_x = torch.exp(-torch.relu(self.w_gamma_x * delta_t + self.b_gamma_x))  # (B, D)
        x_hat = m_t * x_t + (1.0 - m_t) * (gamma_x * x_t + (1.0 - gamma_x) * x_mean_scaled)

        # Hidden-state decay
        gamma_h = torch.exp(-torch.relu(self.gamma_h_linear(delta_t)))  # (B, H)
        h_hat = gamma_h * h_prev

        r_t = torch.sigmoid(self.W_r(x_hat) + self.U_r(h_hat) + self.V_r(m_t))
        z_t = torch.sigmoid(self.W_z(x_hat) + self.U_z(h_hat) + self.V_z(m_t))
        h_tilde = torch.tanh(self.W_h(x_hat) + self.U_h(r_t * h_hat) + self.V_h(m_t))
        h_t = (1.0 - z_t) * h_hat + z_t * h_tilde
        return h_t


class GRUD(nn.Module):
    """GRU-D forecaster: GRUDCell stepped across the input window, linear forecast head."""
    def __init__(self, input_dim=12, hidden_dim=50, n_out=10, x_mean_scaled=None):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_out = n_out
        self.cell = GRUDCell(input_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, n_out)

        if x_mean_scaled is None:
            x_mean_scaled = torch.zeros(input_dim)
        else:
            x_mean_scaled = torch.as_tensor(x_mean_scaled, dtype=torch.float32)
        self.register_buffer('x_mean_scaled', x_mean_scaled)

    def forward(self, x, mask=None, delta=None):
        """
        x, mask, delta: (B, T, D)
        """
        B, T, D = x.shape
        device = x.device
        if mask is None:
            mask = torch.ones_like(x)
        if delta is None:
            delta = torch.ones_like(x)

        h = torch.zeros(B, self.hidden_dim, device=device)
        for t in range(T):
            h = self.cell(x[:, t, :], mask[:, t, :], delta[:, t, :], h, self.x_mean_scaled)
        return self.head(h)

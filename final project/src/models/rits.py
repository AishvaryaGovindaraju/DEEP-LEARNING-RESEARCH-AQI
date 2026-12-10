"""
Causal RITS forecaster -- the single-direction (forward-only) recurrent
imputation submodule of Cao, Wang, Li, Li, Li & Li (2018), "BRITS:
Bidirectional Recurrent Imputation for Time Series", NeurIPS 2018
(Wei Cao, Dong Wang, Jian Li, Hao Li, Lei Li, Yitan Li).

Why only RITS, not full bidirectional BRITS: BRITS's backward pass imputes
x_t using x_{t+1}, x_{t+2}, ... -- i.e. the future. At real-time forecast
origin t, those future observations do not exist yet, so running full BRITS
for online forecasting either leaks future information or collapses to the
forward-only half anyway. This project's own literature review already
makes this argument (see the original project's
LITERATURE_AND_NOVELTY_REVIEW.md, "Why Excluded as an Online Forecaster");
this module implements exactly the forward-only half that argument leaves
standing, so BRITS's mechanism is represented in the benchmark without
reintroducing a future-leakage path.

Mechanism per step t (combines two independent estimates of the missing
value, which is RITS's actual point of difference from GRU-D's single
decay-to-mean blend):
  1. Decay the previous hidden state toward zero: h_hat = gamma_h * h_{t-1},
     gamma_h = exp(-relu(W_gh @ delta_t + b_gh)).
  2. History-based estimate from the decayed hidden state:
     x_hat_t = W_hx @ h_hat + b_hx.
  3. History-complemented input: x_c = m*x + (1-m)*x_hat.
  4. Feature-based estimate via a linear regression across the *other*
     channels of x_c (diagonal of W_z is held at zero so a channel cannot
     be used to impute itself -- the standard BRITS zero-diagonal trick):
     z_hat_t = W_z @ x_c + b_z.
  5. Combine the two estimates with a learned, mask-and-decay-conditioned
     weight: beta_t = sigmoid(W_beta @ [gamma_x_t ; m_t] + b_beta);
     c_hat_t = beta_t * z_hat_t + (1-beta_t) * x_hat_t.
  6. Final complemented input: x_c_final = m*x + (1-m)*c_hat_t, fed with the
     mask into a standard GRU cell seeded from the decayed hidden state.

Trained with the same pure forecasting MSE loss as every other model in this
benchmark (no auxiliary imputation loss), so the comparison with GRU-D,
mask-concat, and mu-Gate is on identical training objective and schedule.
"""
import torch
import torch.nn as nn


class RITSCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.gamma_h_linear = nn.Linear(input_dim, hidden_dim)
        self.history_regression = nn.Linear(hidden_dim, input_dim)

        # Feature regression with a forced-zero diagonal (a channel cannot impute itself)
        self.feature_regression = nn.Linear(input_dim, input_dim)
        self.register_buffer('feature_mask', 1.0 - torch.eye(input_dim))

        self.w_gamma_x = nn.Parameter(torch.zeros(input_dim))
        self.b_gamma_x = nn.Parameter(torch.zeros(input_dim))
        self.beta_linear = nn.Linear(input_dim * 2, input_dim)

        self.rnn_cell = nn.GRUCell(input_dim * 2, hidden_dim)

    def forward(self, x_t, m_t, delta_t, h_prev):
        gamma_h = torch.exp(-torch.relu(self.gamma_h_linear(delta_t)))  # (B, H)
        h_hat = gamma_h * h_prev

        x_hat = self.history_regression(h_hat)  # (B, D) history-based estimate
        x_c = m_t * x_t + (1.0 - m_t) * x_hat

        z_weight = self.feature_regression.weight * self.feature_mask
        z_hat = torch.nn.functional.linear(x_c, z_weight, self.feature_regression.bias)

        gamma_x = torch.exp(-torch.relu(self.w_gamma_x * delta_t + self.b_gamma_x))  # (B, D)
        beta = torch.sigmoid(self.beta_linear(torch.cat([gamma_x, m_t], dim=-1)))  # (B, D)
        c_hat = beta * z_hat + (1.0 - beta) * x_hat

        x_c_final = m_t * x_t + (1.0 - m_t) * c_hat
        rnn_input = torch.cat([x_c_final, m_t], dim=-1)
        h_t = self.rnn_cell(rnn_input, h_hat)
        return h_t


class CausalRITS(nn.Module):
    """Causal (forward-only) RITS forecaster: RITSCell stepped across the input window."""
    def __init__(self, input_dim=12, hidden_dim=50, n_out=10):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_out = n_out
        self.cell = RITSCell(input_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, n_out)

    def forward(self, x, mask=None, delta=None):
        B, T, D = x.shape
        device = x.device
        if mask is None:
            mask = torch.ones_like(x)
        if delta is None:
            delta = torch.ones_like(x)

        h = torch.zeros(B, self.hidden_dim, device=device)
        for t in range(T):
            h = self.cell(x[:, t, :], mask[:, t, :], delta[:, t, :], h)
        return self.head(h)

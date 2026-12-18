"""
Power-forecasting baseline model for Wind/PV Baseline V2.

Expected input:
    x: [B, seq_len, enc_in]

Expected output:
    y_hat: [B, pred_len, 1]

The framework's DirectForecastAdapter can wrap this Model(args) without
changing Exp_Main.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        enc_in = int(configs.enc_in)
        hidden = int(getattr(configs, "d_model", 128))
        layers = int(getattr(configs, "e_layers", 2))
        dropout = float(getattr(configs, "dropout", 0.1))
        self.pred_len = int(configs.pred_len)

        self.input_proj = nn.Linear(enc_in, hidden)
        self.lstm = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.pred_len),
        )

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"LSTM expects [B,T,F], got {tuple(x.shape)}")
        z = self.input_proj(x)
        z, _ = self.lstm(z)
        h = self.norm(z[:, -1, :])
        y = self.head(h).unsqueeze(-1)
        return y

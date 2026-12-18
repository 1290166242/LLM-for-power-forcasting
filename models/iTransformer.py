"""
Power-forecasting baseline model for Wind/PV Baseline V2.

Expected input:
    x: [B, seq_len, enc_in]

Expected output:
    y_hat: [B, pred_len, 1]

The framework's DirectForecastAdapter can wrap this Model(args) without
changing Exp_Main.
"""

import math
import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Compact iTransformer-style baseline:
    - variables are treated as tokens;
    - each token embeds its complete historical trajectory;
    - self-attention runs across variables;
    - each variable token predicts its future trajectory.

    The final output selects the target variable only.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.enc_in = int(configs.enc_in)
        self.target_index = int(getattr(configs, "target_index", -1))

        d_model = int(getattr(configs, "d_model", 128))
        n_heads = int(getattr(configs, "n_heads", 8))
        e_layers = int(getattr(configs, "e_layers", 3))
        d_ff = int(getattr(configs, "d_ff", 256))
        dropout = float(getattr(configs, "dropout", 0.1))

        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        self.history_embedding = nn.Linear(self.seq_len, d_model)
        self.token_norm = nn.LayerNorm(d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=e_layers)
        self.head = nn.Linear(d_model, self.pred_len)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"iTransformer expects [B,T,F], got {tuple(x.shape)}")
        if x.size(1) != self.seq_len:
            raise ValueError(
                f"iTransformer was configured with seq_len={self.seq_len}, "
                f"but received T={x.size(1)}"
            )

        # [B,T,F] -> [B,F,T]: each variable becomes one token.
        tokens = x.transpose(1, 2)

        # Instance normalization across the history of each variable.
        means = tokens.mean(dim=-1, keepdim=True)
        stdev = torch.sqrt(tokens.var(dim=-1, keepdim=True, unbiased=False) + 1e-5)
        tokens = (tokens - means) / stdev

        z = self.token_norm(self.history_embedding(tokens))
        z = self.encoder(z)
        pred_all = self.head(z)  # [B,F,H]

        idx = self.target_index if self.target_index >= 0 else (pred_all.size(1) - 1)
        pred = pred_all[:, idx, :].unsqueeze(-1)

        # Restore the target variable scale inside the normalized representation.
        target_mean = means[:, idx, :]
        target_std = stdev[:, idx, :]
        pred = pred * target_std.unsqueeze(1) + target_mean.unsqueeze(1)
        return pred

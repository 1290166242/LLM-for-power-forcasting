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
    """Naive persistence: repeat the most recent observed target value."""

    def __init__(self, configs):
        super().__init__()
        self.pred_len = int(configs.pred_len)
        self.target_index = int(getattr(configs, "target_index", -1))

        # Keeps the generic optimizer path valid while preserving exact
        # persistence behavior. The dummy parameter has zero contribution.
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=True)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"Persistence expects [B,T,F], got {tuple(x.shape)}")

        idx = self.target_index
        last_value = x[:, -1:, idx:idx + 1] if idx >= 0 else x[:, -1:, -1:]
        pred = last_value.repeat(1, self.pred_len, 1)
        return pred + 0.0 * self._dummy

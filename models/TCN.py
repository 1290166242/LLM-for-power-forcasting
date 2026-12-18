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


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.norm = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        y = self.net(x)
        return self.norm(y + self.downsample(x))


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        enc_in = int(configs.enc_in)
        hidden = int(getattr(configs, "d_model", 128))
        levels = int(getattr(configs, "e_layers", 3))
        dropout = float(getattr(configs, "dropout", 0.1))
        kernel = int(getattr(configs, "tcn_kernel_size", 3))
        self.pred_len = int(configs.pred_len)

        blocks = []
        in_ch = enc_in
        for i in range(levels):
            blocks.append(
                TemporalBlock(
                    in_ch=in_ch,
                    out_ch=hidden,
                    kernel_size=kernel,
                    dilation=2 ** i,
                    dropout=dropout,
                )
            )
            in_ch = hidden

        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.pred_len),
        )

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"TCN expects [B,T,F], got {tuple(x.shape)}")
        z = x.transpose(1, 2)
        z = self.tcn(z)
        h = z[:, :, -1]
        return self.head(h).unsqueeze(-1)

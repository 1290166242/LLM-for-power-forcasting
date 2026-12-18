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
import torch.nn.functional as F


class InceptionBlockV1(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels=6):
        super().__init__()
        kernels = []
        for i in range(num_kernels):
            k = 2 * i + 1
            kernels.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=(1, k),
                    padding=(0, i),
                )
            )
        self.kernels = nn.ModuleList(kernels)

    def forward(self, x):
        ys = [conv(x) for conv in self.kernels]
        return torch.stack(ys, dim=-1).mean(-1)


def dominant_periods(x, top_k):
    """
    x: [B,T,D]
    returns:
        periods: Python list[int]
        weights: [B,K]
    """
    xf = torch.fft.rfft(x, dim=1)
    amplitude = xf.abs().mean(dim=0).mean(dim=-1)
    if amplitude.numel() <= 1:
        return [x.size(1)], x.new_ones((x.size(0), 1))

    amplitude = amplitude.clone()
    amplitude[0] = 0
    k = min(top_k, max(1, amplitude.numel() - 1))
    _, freq_idx = torch.topk(amplitude, k)

    periods = []
    valid_freqs = []
    for idx in freq_idx.tolist():
        idx = max(int(idx), 1)
        periods.append(max(1, x.size(1) // idx))
        valid_freqs.append(idx)

    per_sample = xf.abs().mean(dim=-1)
    weights = per_sample[:, valid_freqs]
    return periods, weights


class TimesBlock(nn.Module):
    def __init__(self, d_model, d_ff, top_k=5, num_kernels=6):
        super().__init__()
        self.top_k = int(top_k)
        self.conv = nn.Sequential(
            InceptionBlockV1(d_model, d_ff, num_kernels),
            nn.GELU(),
            InceptionBlockV1(d_ff, d_model, num_kernels),
        )

    def forward(self, x):
        # x: [B,T,D]
        B, T, D = x.shape
        periods, weights = dominant_periods(x, self.top_k)
        results = []

        for period in periods:
            length = ((T + period - 1) // period) * period
            if length > T:
                pad = x.new_zeros((B, length - T, D))
                z = torch.cat([x, pad], dim=1)
            else:
                z = x

            z = z.reshape(B, length // period, period, D)
            z = z.permute(0, 3, 1, 2).contiguous()  # [B,D,n_periods,period]
            z = self.conv(z)
            z = z.permute(0, 2, 3, 1).reshape(B, length, D)
            results.append(z[:, :T, :])

        stack = torch.stack(results, dim=-1)  # [B,T,D,K]
        weights = torch.softmax(weights, dim=1)
        weights = weights[:, None, None, :]
        out = (stack * weights).sum(dim=-1)
        return out + x


class Model(nn.Module):
    """
    TimesNet-style period-discovery baseline.

    This implementation preserves the main TimesNet idea:
    FFT-based dominant-period discovery + 2D temporal variation modeling.
    """

    def __init__(self, configs):
        super().__init__()
        enc_in = int(configs.enc_in)
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)

        d_model = int(getattr(configs, "d_model", 128))
        d_ff = int(getattr(configs, "d_ff", 256))
        e_layers = int(getattr(configs, "e_layers", 2))
        dropout = float(getattr(configs, "dropout", 0.1))
        top_k = int(getattr(configs, "top_k", 5))
        num_kernels = int(getattr(configs, "num_kernels", 6))

        self.input_proj = nn.Linear(enc_in, d_model)
        self.blocks = nn.ModuleList(
            [TimesBlock(d_model, d_ff, top_k, num_kernels) for _ in range(e_layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(e_layers)])
        self.dropout = nn.Dropout(dropout)

        self.temporal_head = nn.Linear(self.seq_len, self.pred_len)
        self.channel_head = nn.Linear(d_model, 1)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"TimesNet expects [B,T,F], got {tuple(x.shape)}")
        if x.size(1) != self.seq_len:
            raise ValueError(
                f"TimesNet was configured with seq_len={self.seq_len}, "
                f"but received T={x.size(1)}"
            )

        z = self.input_proj(x)
        for block, norm in zip(self.blocks, self.norms):
            z = norm(block(z))
            z = self.dropout(z)

        # [B,T,D] -> [B,D,T] -> [B,D,H] -> [B,H,D]
        z = self.temporal_head(z.transpose(1, 2)).transpose(1, 2)
        return self.channel_head(z)

"""
STMGDDT: paper-faithful engineering reimplementation for the user's Wind/PV baseline V2.

Paper:
Hou, Li, Huang, "Spatiotemporal forecasting using multi-graph neural network
assisted dual domain transformer for wind power", Energy Conversion and
Management 325 (2025) 119393.

Important:
- This is NOT the authors' official source code.
- The paper does not disclose every tensor dimension / threshold / implementation
  detail, so this file implements the published architecture as faithfully as
  possible while keeping a stable interface for the baseline.
- Input protocol:
    x:      [B, T, N, E]
    graphs: [3, N, N] or [B, 3, N, N]
  Output:
    pred:   [B, H, N, 1]

Recommended paper setup:
    T=36
    H in {1,3,6,12,18,24,30,36}
    N=134
    batch_size=64
    epochs=50
    lr=0.005
    lr_decay=0.9
    num ST blocks=2
    dropout=0.1
    n_heads=8
    encoder_layers=2
    decoder_layers=2
    num_modes=4
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_adjacency(a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Symmetric normalization: D^{-1/2} (A + I) D^{-1/2}.
    Supports [..., N, N].
    """
    n = a.size(-1)
    eye = torch.eye(n, device=a.device, dtype=a.dtype)
    while eye.dim() < a.dim():
        eye = eye.unsqueeze(0)
    a = a + eye
    deg = a.sum(dim=-1).clamp_min(eps)
    d_inv_sqrt = deg.rsqrt()
    return d_inv_sqrt.unsqueeze(-1) * a * d_inv_sqrt.unsqueeze(-2)


class MultiGraphFusion(nn.Module):
    """
    Learnable fusion of Distance / Pearson / FastDTW graphs.

    The paper uses attention-based fusion of multiple relational graphs.
    Here each graph first receives a learnable score, then a node-pair gate
    refines the fused adjacency. This keeps the fused graph trainable and
    preserves the three-relation design.
    """
    def __init__(self, num_graphs: int = 3, hidden: int = 16):
        super().__init__()
        self.graph_logits = nn.Parameter(torch.zeros(num_graphs))
        self.edge_mlp = nn.Sequential(
            nn.Linear(num_graphs, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, graphs: torch.Tensor) -> torch.Tensor:
        # [3,N,N] -> [1,3,N,N]
        if graphs.dim() == 3:
            graphs = graphs.unsqueeze(0)
        if graphs.dim() != 4:
            raise ValueError(f"graphs must be [3,N,N] or [B,3,N,N], got {tuple(graphs.shape)}")

        w = torch.softmax(self.graph_logits, dim=0).view(1, -1, 1, 1)
        base = (graphs * w).sum(dim=1)  # [B,N,N]

        edge_feat = graphs.permute(0, 2, 3, 1)  # [B,N,N,3]
        gate = self.edge_mlp(edge_feat).squeeze(-1)
        fused = base * gate
        fused = 0.5 * (fused + fused.transpose(-1, -2))
        return normalize_adjacency(fused)


class GraphConv(nn.Module):
    """Simple spectral-style first-order graph convolution."""
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.linear = nn.Linear(c_in, c_out)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # x [B,T,N,C], a [B,N,N] or [1,N,N]
        if a.size(0) == 1 and x.size(0) > 1:
            a = a.expand(x.size(0), -1, -1)
        x = torch.einsum("bij,btjc->btic", a, x)
        return self.linear(x)


class TemporalConv(nn.Module):
    """1-D temporal convolution independently for each turbine."""
    def __init__(self, channels: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B,T,N,C] -> [B*N,C,T]
        b, t, n, c = x.shape
        z = x.permute(0, 2, 3, 1).reshape(b * n, c, t)
        y = self.net(z)
        y = y.reshape(b, n, c, t).permute(0, 3, 1, 2)
        return self.norm(x + y)


class STBlock(nn.Module):
    """GCN + 1D-CNN spatiotemporal block."""
    def __init__(self, c_in: int, c_hidden: int, dropout: float):
        super().__init__()
        self.gcn = GraphConv(c_in, c_hidden)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.tcn = TemporalConv(c_hidden, dropout)
        self.res = nn.Linear(c_in, c_hidden) if c_in != c_hidden else nn.Identity()
        self.norm = nn.LayerNorm(c_hidden)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        residual = self.res(x)
        y = self.drop(self.act(self.gcn(x, a)))
        y = self.tcn(y)
        return self.norm(y + residual)


class FrequencySelfAttention(nn.Module):
    """
    Frequency-domain attention inspired by the paper's IMFA.

    The paper applies FFT to Q/K/V, combines real/imaginary/frequency information,
    applies attention, projects, then performs inverse FFT. This module follows
    that idea without relying on a non-differentiable external VMD package.
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        # real + imag + normalized frequency scalar
        self.freq_proj = nn.Linear(2 * self.head_dim + 1, self.head_dim)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B,T,D]
        q = self._split(self.q(x))
        k = self._split(self.k(x))
        v = self._split(self.v(x))

        qf = torch.fft.rfft(q, dim=2)
        kf = torch.fft.rfft(k, dim=2)
        vf = torch.fft.rfft(v, dim=2)

        f = qf.size(2)
        freq = torch.linspace(0, 1, f, device=x.device, dtype=x.dtype)
        freq = freq.view(1, 1, f, 1).expand(qf.size(0), self.n_heads, -1, -1)

        def embed(z):
            ri = torch.cat([z.real, z.imag, freq], dim=-1)
            return self.freq_proj(ri)

        qe = embed(qf)
        ke = embed(kf)
        ve = embed(vf)

        score = torch.matmul(qe, ke.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn = self.drop(torch.softmax(score, dim=-1))
        yf = torch.matmul(attn, ve)

        # Treat attention result as real spectrum correction.
        # This is stable and fully differentiable.
        complex_y = torch.complex(yf, torch.zeros_like(yf))
        yt = torch.fft.irfft(complex_y, n=x.size(1), dim=2)

        b, h, t, dh = yt.shape
        yt = yt.transpose(1, 2).contiguous().view(b, t, h * dh)
        return self.out(yt)


class DualDomainEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.time_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.freq_attn = FrequencySelfAttention(d_model, n_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.n1 = nn.LayerNorm(d_model)
        self.n2 = nn.LayerNorm(d_model)
        self.n3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t, _ = self.time_attn(x, x, x, need_weights=False)
        x = self.n1(x + self.drop(t))
        f = self.freq_attn(x)
        x = self.n2(x + self.drop(f))
        x = self.n3(x + self.drop(self.ffn(x)))
        return x


class DualDomainDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.freq_attn = FrequencySelfAttention(d_model, n_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.n1 = nn.LayerNorm(d_model)
        self.n2 = nn.LayerNorm(d_model)
        self.n3 = nn.LayerNorm(d_model)
        self.n4 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        y, _ = self.self_attn(q, q, q, need_weights=False)
        q = self.n1(q + self.drop(y))
        y, _ = self.cross_attn(q, memory, memory, need_weights=False)
        q = self.n2(q + self.drop(y))
        y = self.freq_attn(q)
        q = self.n3(q + self.drop(y))
        q = self.n4(q + self.drop(self.ffn(q)))
        return q


class DDFormer(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        enc_layers: int,
        dec_layers: int,
        dropout: float,
        max_nodes: int = 256,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model

        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        self.node_emb = nn.Embedding(max_nodes, d_model)
        self.future_queries = nn.Parameter(torch.randn(1, pred_len, d_model) * 0.02)

        self.encoder = nn.ModuleList([
            DualDomainEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(enc_layers)
        ])
        self.decoder = nn.ModuleList([
            DualDomainDecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(dec_layers)
        ])
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x [B,T,N,D]
        b, t, n, d = x.shape
        if t != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {t}")
        if n > self.node_emb.num_embeddings:
            raise ValueError("Increase max_nodes")

        node_ids = torch.arange(n, device=x.device)
        ne = self.node_emb(node_ids).view(1, 1, n, d)

        z = x + ne
        # process each node's temporal sequence independently after ST spatial fusion
        z = z.permute(0, 2, 1, 3).reshape(b * n, t, d)
        z = z + self.pos[:, :t]

        for layer in self.encoder:
            z = layer(z)

        q = self.future_queries.expand(b * n, -1, -1)
        for layer in self.decoder:
            q = layer(q, z)

        y = self.head(q)  # [B*N,H,1]
        y = y.view(b, n, self.pred_len, 1).permute(0, 2, 1, 3)
        return y


class Model(nn.Module):
    """
    Baseline-compatible STMGDDT model.

    Call options:
      1) model(x, graphs)
      2) model(batch) where batch is a dict containing:
           batch["past_values"] -> [B,T,N,E]
           batch["graph_adj"]   -> [3,N,N] or [B,3,N,N]

    Returns:
      If input is a dict: {"pred": [B,H,N,1]}
      Otherwise: tensor [B,H,N,1]
    """
    def __init__(self, configs):
        super().__init__()

        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.enc_in = int(configs.enc_in)

        d_model = int(getattr(configs, "d_model", 128))
        n_heads = int(getattr(configs, "n_heads", 8))
        d_ff = int(getattr(configs, "d_ff", 256))
        enc_layers = int(getattr(configs, "e_layers", 2))
        dec_layers = int(getattr(configs, "d_layers", 2))
        dropout = float(getattr(configs, "dropout", 0.1))
        st_blocks = int(getattr(configs, "st_blocks", 2))
        max_nodes = int(getattr(configs, "num_nodes", 134))

        self.graph_fusion = MultiGraphFusion(num_graphs=3)
        self.input_proj = nn.Linear(self.enc_in, d_model)

        blocks = []
        c_in = d_model
        for _ in range(st_blocks):
            blocks.append(STBlock(c_in, d_model, dropout))
            c_in = d_model
        self.st_blocks = nn.ModuleList(blocks)

        self.ddformer = DDFormer(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            enc_layers=enc_layers,
            dec_layers=dec_layers,
            dropout=dropout,
            max_nodes=max_nodes,
        )

    def _forward_tensor(self, x: torch.Tensor, graphs: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(
                f"STMGDDT expects x [B,T,N,E], got {tuple(x.shape)}. "
                "This is a multi-turbine spatial model, not the old [B,T,E] protocol."
            )
        if x.size(-1) != self.enc_in:
            raise ValueError(f"Expected {self.enc_in} input features, got {x.size(-1)}")

        a = self.graph_fusion(graphs)
        z = self.input_proj(x)
        for block in self.st_blocks:
            z = block(z, a)
        return self.ddformer(z)

    def forward(self, x, graphs: Optional[torch.Tensor] = None):
        if isinstance(x, dict):
            batch = x
            values = batch["past_values"]
            graph_adj = batch.get("graph_adj", None)
            if graph_adj is None:
                graph_adj = batch.get("graphs", None)
            if graph_adj is None:
                raise KeyError(
                    "STMGDDT requires batch['graph_adj'] (3,N,N) for "
                    "Distance/Pearson/FastDTW graphs."
                )
            pred = self._forward_tensor(values, graph_adj)
            return {"pred": pred}

        if graphs is None:
            raise ValueError("graphs must be provided when calling model(x, graphs)")
        return self._forward_tensor(x, graphs)

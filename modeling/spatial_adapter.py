"""Adapter for spatial models whose input/output contract differs from [B,T,F].

Expected batch keys:
    past_values [B,T,N,F]
    graph_adj   [B,3,N,N] or [3,N,N]
The wrapped model returns {"pred": [B,H,N,1]}.
"""
from __future__ import annotations

import torch.nn as nn


class SpatialForecastAdapter(nn.Module):
    def __init__(self, backbone: nn.Module, args=None, **kwargs):
        super().__init__()
        self.backbone = backbone
        self.args = args

    def forward(self, batch):
        if not isinstance(batch, dict):
            raise TypeError(
                "SpatialForecastAdapter expects a dictionary batch. "
                "Do not flatten [B,T,N,F] into [B,T,N*F]."
            )
        if "past_values" not in batch:
            raise KeyError("Spatial batch is missing 'past_values'.")
        if "graph_adj" not in batch:
            raise KeyError("Spatial batch is missing 'graph_adj'.")
        result = self.backbone(batch)
        if isinstance(result, dict):
            if "pred" not in result:
                raise KeyError("Spatial backbone dictionary must contain key 'pred'.")
            result.setdefault("aux_loss", {})
            result.setdefault("extra", {})
            return result
        return {"pred": result, "aux_loss": {}, "extra": {}}

import torch
import torch.nn as nn

class FoundationForecastAdapter(nn.Module):
    """Zero-shot adapter: all three TSFMs consume the normalized target history."""
    def __init__(self, backbone, args):
        super().__init__()
        self.backbone, self.args = backbone, args
        self.inference_only = bool(getattr(backbone, "inference_only", True))

    def forward(self, batch):
        if not isinstance(batch, dict) or "past_target" not in batch:
            raise TypeError("Expected V2 batch containing past_target.")
        x = batch["past_target"].squeeze(-1)
        y = self.backbone.forecast(x)
        if not torch.is_tensor(y):
            y = torch.as_tensor(y, device=x.device)
        if y.ndim == 2:
            y = y.unsqueeze(-1)
        if y.ndim != 3 or y.shape[1] < int(self.args.pred_len):
            raise ValueError(f"Invalid forecast shape: {tuple(y.shape)}")
        return {"pred": y[:, :int(self.args.pred_len), :1], "aux_loss": {}, "extra": {}}

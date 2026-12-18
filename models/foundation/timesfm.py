import torch

class Model:
    inference_only = True
    def __init__(self, args):
        try:
            import timesfm
        except ImportError as e:
            raise ImportError("Install with: pip install 'timesfm[torch]'") from e
        path = getattr(args, "pretrained_path", None) or "google/timesfm-2.5-200m-pytorch"
        self.horizon = int(args.pred_len)
        ctx = int(getattr(args, "foundation_context_len", 1024))
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            path, cache_dir=getattr(args, "foundation_cache_dir", None))
        self.model.compile(timesfm.ForecastConfig(max_context=ctx,
            max_horizon=self.horizon, normalize_inputs=True,
            use_continuous_quantile_head=False))

    @torch.inference_mode()
    def forecast(self, context):
        device = context.device
        inputs = [r.detach().float().cpu().numpy() for r in context]
        point, _ = self.model.forecast(horizon=self.horizon, inputs=inputs)
        return torch.as_tensor(point, dtype=torch.float32, device=device)

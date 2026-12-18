import numpy as np
import pandas as pd
import torch

class Model:
    inference_only = True
    def __init__(self, args):
        try:
            from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
        except ImportError as e:
            raise ImportError("Install Uni2TS and GluonTS: pip install uni2ts gluonts") from e
        path = getattr(args, "pretrained_path", None) or "Salesforce/moirai-1.1-R-small"
        self.horizon = int(args.pred_len)
        self.context = int(getattr(args, "foundation_context_len", max(args.seq_len, 200)))
        self.freq = getattr(args, "freq", "h")
        model = MoiraiForecast(module=MoiraiModule.from_pretrained(path),
            prediction_length=self.horizon, context_length=self.context,
            patch_size="auto", num_samples=int(getattr(args, "moirai_num_samples", 100)),
            target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        self.predictor = model.create_predictor(batch_size=1)

    @torch.inference_mode()
    def forecast(self, context):
        from gluonts.dataset.common import ListDataset
        device, result = context.device, []
        for row in context.detach().float().cpu().numpy():
            ds = ListDataset([{"start": pd.Period("2000-01-01", freq=self.freq),
                               "target": np.asarray(row[-self.context:], dtype=np.float32)}], freq=self.freq)
            fc = next(iter(self.predictor.predict(ds)))
            result.append(np.median(np.asarray(fc.samples), axis=0)[:self.horizon])
        return torch.as_tensor(np.stack(result), dtype=torch.float32, device=device)

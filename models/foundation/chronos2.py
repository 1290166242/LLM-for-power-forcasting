import numpy as np
import pandas as pd
import torch

class Model:
    inference_only = True
    def __init__(self, args):
        try:
            from chronos import Chronos2Pipeline
        except ImportError as e:
            raise ImportError("Install with: pip install 'chronos-forecasting>=2.0' pandas pyarrow") from e
        path = getattr(args, "pretrained_path", None) or "amazon/chronos-2"
        device = "cuda" if getattr(args, "use_gpu", False) and torch.cuda.is_available() else "cpu"
        self.pipe = Chronos2Pipeline.from_pretrained(path, device_map=device,
            local_files_only=bool(getattr(args, "local_files_only", False)))
        self.horizon, self.context = int(args.pred_len), int(getattr(args, "foundation_context_len", 512))
        self.freq = getattr(args, "foundation_freq", "h")

    @torch.inference_mode()
    def forecast(self, context):
        device, rows = context.device, []
        for i, row in enumerate(context.detach().float().cpu().numpy()):
            row = np.asarray(row[-self.context:], dtype=np.float32)
            frame = pd.DataFrame({"id": str(i),
                "timestamp": pd.date_range("2000-01-01", periods=len(row), freq=self.freq),
                "target": row})
            pred = self.pipe.predict_df(frame, prediction_length=self.horizon,
                quantile_levels=[0.1, 0.5, 0.9], id_column="id",
                timestamp_column="timestamp", target="target")
            col = "0.5" if "0.5" in pred.columns else 0.5
            if col not in pred.columns:
                cols = [c for c in pred.columns if c not in ("id", "timestamp", "target")]
                if not cols: raise RuntimeError(f"Unknown Chronos-2 output columns: {list(pred.columns)}")
                col = cols[len(cols)//2]
            rows.append(pred[col].to_numpy(dtype=np.float32)[-self.horizon:])
        return torch.as_tensor(np.stack(rows), device=device)

import torch
import torch.nn as nn
from modeling.spatial_adapter import SpatialForecastAdapter
from modeling.foundation_adapter import FoundationForecastAdapter

class BaseForecastAdapter(nn.Module):
    adapter_name="base"
    def __init__(self, backbone, args):
        super().__init__(); self.backbone=backbone; self.args=args
        self.inference_only=bool(getattr(backbone,"inference_only",False))
    def _unwrap(self, raw):
        if isinstance(raw,dict):
            for k in ("pred","prediction","forecast","output","logits"):
                if k in raw: return raw[k],raw
            raise KeyError("No prediction key in model output.")
        if isinstance(raw,(tuple,list)):
            if not raw: raise ValueError("Empty model output")
            return raw[0],{"raw_aux":raw[1:]}
        return raw,{}
    def _normalize(self, raw, batch):
        pred,extra=self._unwrap(raw)
        if not torch.is_tensor(pred): pred=torch.as_tensor(pred,device=batch["x"].device)
        if pred.ndim==2: pred=pred.unsqueeze(-1)
        if pred.ndim!=3: raise ValueError(f"Expected [B,H,C], got {tuple(pred.shape)}")
        pred=pred[:,-int(self.args.pred_len):,:]
        target=batch.get("target")
        if torch.is_tensor(target) and pred.shape[-1]!=target.shape[-1]:
            idx=batch.get("target_index")
            if idx is None or target.shape[-1]!=1: raise RuntimeError("Output channels mismatch.")
            idx=int(idx); idx=idx if idx>=0 else pred.shape[-1]+idx
            pred=pred[:,:,idx:idx+1]
        return {"pred":pred,"aux_loss":{},"extra":extra}
    def state_dict(self,*a,**kw): return self.backbone.state_dict(*a,**kw)
    def load_state_dict(self,s,strict=True): return self.backbone.load_state_dict(s,strict=strict)

class DirectForecastAdapter(BaseForecastAdapter):
    adapter_name="direct"
    def forward(self,batch): return self._normalize(self.backbone(batch["x"]),batch)

class TargetForecastAdapter(BaseForecastAdapter):
    """Trainable univariate adapter using the canonical V2 past_target field."""
    adapter_name="target_direct"
    def forward(self,batch):
        return self._normalize(self.backbone(batch["past_target"]),batch)

class EncoderDecoderForecastAdapter(BaseForecastAdapter):
    adapter_name="encoder_decoder"
    def forward(self,batch):
        return self._normalize(self.backbone(batch["x"],batch["x_mark"],batch["dec_inp"],batch["y_mark"]),batch)

class EncoderDecoderTargetForecastAdapter(BaseForecastAdapter):
    adapter_name="encoder_decoder_target"
    def forward(self,batch):
        y=batch.get("legacy_batch_y")
        if y is None: raise RuntimeError("legacy_batch_y is required.")
        return self._normalize(self.backbone(batch["x"],batch["x_mark"],batch["dec_inp"],batch["y_mark"],y),batch)

ADAPTERS={"direct":DirectForecastAdapter,"target_direct":TargetForecastAdapter,"encoder_decoder":EncoderDecoderForecastAdapter,
          "encoder_decoder_target":EncoderDecoderTargetForecastAdapter,
          "spatial":SpatialForecastAdapter,"foundation":FoundationForecastAdapter}
def get_adapter_class(name):
    key=str(name).lower()
    if key not in ADAPTERS: raise KeyError(f"Unknown adapter {name!r}")
    return ADAPTERS[key]

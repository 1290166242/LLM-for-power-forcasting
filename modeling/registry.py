from dataclasses import asdict, dataclass
from typing import Callable, Dict, Optional

@dataclass(frozen=True)
class ModelSpec:
    name: str
    module_path: str
    class_name: str = "Model"
    adapter: str = "direct"
    init_mode: str = "args"
    builder: Optional[Callable] = None
    def to_dict(self):
        d = asdict(self); d.pop("builder", None); return d

MODEL_REGISTRY: Dict[str, ModelSpec] = {}

def register_model(name, module_path, class_name="Model", adapter="direct",
                   init_mode="args", builder=None, overwrite=False):
    if name in MODEL_REGISTRY and not overwrite: raise KeyError(f"{name} already registered")
    MODEL_REGISTRY[name] = ModelSpec(name,module_path,class_name,adapter,init_mode,builder)

def get_model_spec(name):
    if name not in MODEL_REGISTRY: raise KeyError(f"Unknown model {name!r}; available={sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name]

def list_models(): return sorted(MODEL_REGISTRY)

for n,m,a in [
    ("PatchTST","models.PatchTST","direct"),("DLinear","models.DLinear","direct"),
    ("Autoformer","models.Autoformer","encoder_decoder"),("Informer","models.Informer","encoder_decoder"),
    ("Transformer","models.Transformer","encoder_decoder"),("STMGDDT","models.STMGDDT","spatial"),
    ("Persistence","models.Persistence","direct"),("LSTM","models.LSTM","direct"),
    ("TCN","models.TCN","direct"),("iTransformer","models.iTransformer","direct"),
    ("TimesNet","models.TimesNet","direct"),
    ("Chronos2","models.foundation.chronos2","foundation"),
    ("TimesFM","models.foundation.timesfm","foundation"),
    ("Moirai","models.foundation.moirai","foundation"),
    ("GPT4TS","models.foundation.gpt4ts","target_direct"),
    ("TimeLLM","models.foundation.timellm","target_direct"),
]:
    register_model(n,m,adapter=a)

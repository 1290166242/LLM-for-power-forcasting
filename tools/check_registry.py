from modeling.registry import get_model_spec
import importlib
for name in ("Chronos2","TimesFM","Moirai","GPT4TS","TimeLLM"):
    spec=get_model_spec(name)
    mod=importlib.import_module(spec.module_path)
    assert hasattr(mod,spec.class_name)
    print(name, spec.module_path, spec.adapter)
print("Registry import test passed; pretrained weights are not loaded.")

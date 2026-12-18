import importlib, json
import torch.nn as nn
from modeling.adapters import get_adapter_class
from modeling.registry import ModelSpec, get_model_spec

def _parse_model_kwargs(value):
    if value in (None,"","{}"): return {}
    if isinstance(value,dict): return dict(value)
    try: obj=json.loads(value)
    except json.JSONDecodeError as e: raise ValueError("--model_kwargs must be JSON object") from e
    if not isinstance(obj,dict): raise ValueError("--model_kwargs must be JSON object")
    return obj

def _dynamic_spec_from_args(args):
    path=getattr(args,"model_module",None)
    return None if not path else ModelSpec(args.model,path,getattr(args,"model_class","Model"),
        getattr(args,"model_adapter","direct"),getattr(args,"model_init","args"))

def _build_backbone(spec,args):
    kwargs=_parse_model_kwargs(getattr(args,"model_kwargs","{}"))
    for k,v in kwargs.items(): setattr(args,k,v)
    if spec.builder is not None: model=spec.builder(args,kwargs)
    else:
        cls=getattr(importlib.import_module(spec.module_path),spec.class_name)
        mode=str(spec.init_mode).lower()
        if mode=="args": model=cls(args)
        elif mode=="kwargs": model=cls(**kwargs)
        elif mode=="none": model=cls()
        else: raise ValueError(f"Unsupported init mode {mode}")
    return model.float() if isinstance(model,nn.Module) else model

def build_forecast_model(args):
    spec=_dynamic_spec_from_args(args) or get_model_spec(args.model)
    model=get_adapter_class(spec.adapter)(_build_backbone(spec,args),args)
    model._forecast_model_info={**spec.to_dict(),"model_kwargs":_parse_model_kwargs(getattr(args,"model_kwargs","{}")),
                                "inference_only":bool(getattr(model,"inference_only",False))}
    if args.use_multi_gpu and args.use_gpu:
        if getattr(model,"inference_only",False):
            raise ValueError("Foundation inference models do not support DataParallel in this adapter.")
        model=nn.DataParallel(model,device_ids=args.device_ids)
    return model

def describe_forecast_model(model):
    target=model.module if isinstance(model,nn.DataParallel) else model
    return dict(getattr(target,"_forecast_model_info",{}))

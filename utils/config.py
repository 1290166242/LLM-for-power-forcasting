import yaml


MODEL_PARAM_KEYS = [
    "fc_dropout", "head_dropout", "patch_len", "stride", "padding_patch",
    "revin", "affine", "subtract_last", "decomposition", "kernel_size",
    "individual", "embed_type", "enc_in", "dec_in", "c_out", "output_dim",
    "d_model", "n_heads", "e_layers", "d_layers", "d_ff", "moving_avg",
    "factor", "distil", "dropout", "embed", "activation", "output_attention",
    "pass_batch_y_to_model", "auto_model_dims",
    "model_module", "model_class", "model_adapter", "model_init", "model_kwargs",
]

DATA_KEYS = [
    "root_path", "data_path", "date_col", "target", "input_features",
    "include_target_history", "site_id", "freq", "num_workers",
    "sort_by_time", "drop_duplicate_timestamps", "features",
    "train_ratio", "val_ratio", "test_ratio",
]

PREPROCESS_KEYS = [
    "missing_method", "outlier_method", "outlier_lower_quantile",
    "outlier_upper_quantile", "outlier_iqr_factor", "outlier_zscore_limit",
    "input_scaler", "target_scaler", "target_capacity",
]


def namespace_to_config(args):
    values = vars(args).copy()
    model_params = {key: values.get(key) for key in MODEL_PARAM_KEYS if key in values}

    config = {
        "experiment": {
            "model_id": values.get("model_id"),
            "description": values.get("des"),
            "random_seed": values.get("random_seed"),
            "repeat_index": values.get("repeat_idx", 0),
            "iterations": values.get("itr"),
        },
        "data": {
            "name": values.get("data"),
            **{key: values.get(key) for key in DATA_KEYS},
            "preprocessing": {
                key: values.get(key) for key in PREPROCESS_KEYS
            },
        },
        "task": {
            "seq_len": values.get("seq_len"),
            "label_len": values.get("label_len"),
            "pred_len": values.get("pred_len"),
            "output_dim": values.get("output_dim", 1),
        },
        "model": {
            "name": values.get("model"),
            "params": model_params,
        },
        "train": {
            "train_epochs": values.get("train_epochs"),
            "batch_size": values.get("batch_size"),
            "patience": values.get("patience"),
            "learning_rate": values.get("learning_rate"),
            "lradj": values.get("lradj"),
            "pct_start": values.get("pct_start"),
            "use_amp": values.get("use_amp"),
        },
        "loss": {
            "name": values.get("loss"),
            "params": {
                "huber_delta": values.get("huber_delta"),
                "loss_alpha": values.get("loss_alpha"),
            },
        },
        "hardware": {
            "use_gpu": values.get("use_gpu"),
            "gpu": values.get("gpu"),
            "use_multi_gpu": values.get("use_multi_gpu"),
            "devices": values.get("devices"),
        },
        "evaluation": {
            "metric_scale": values.get("metric_scale"),
            "test_flop": values.get("test_flop"),
            "max_visualizations": values.get("max_visualizations"),
            "mape_threshold": values.get("mape_threshold"),
            "inference_warmup_batches": values.get("inference_warmup_batches"),
        },
        "runtime": {
            "output_root": values.get("output_root"),
            "do_predict": values.get("do_predict"),
        },
    }
    return config


def save_yaml(config, path):
    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def _flatten_saved_config(config):
    flat = {}

    experiment = config.get("experiment", {})
    flat["model_id"] = experiment.get("model_id")
    flat["des"] = experiment.get("description")
    flat["random_seed"] = experiment.get("random_seed")
    flat["itr"] = experiment.get("iterations", 1)

    data = config.get("data", {})
    if "name" in data:
        flat["data"] = data["name"]
    for key in DATA_KEYS:
        if key in data:
            flat[key] = data[key]
    preprocessing = data.get("preprocessing", {})
    for key in PREPROCESS_KEYS:
        if key in preprocessing:
            flat[key] = preprocessing[key]

    task = config.get("task", {})
    flat.update(task)

    model = config.get("model", {})
    if "name" in model:
        flat["model"] = model["name"]
    flat.update(model.get("params", {}))

    train = config.get("train", {})
    flat.update(train)

    loss = config.get("loss", {})
    if "name" in loss:
        flat["loss"] = loss["name"]
    if "huber_delta" in loss:
        flat["huber_delta"] = loss["huber_delta"]
    for key, value in (loss.get("params", {}) or {}).items():
        flat[key] = value

    hardware = config.get("hardware", {})
    flat.update(hardware)

    evaluation = config.get("evaluation", {})
    flat.update(evaluation)

    runtime = config.get("runtime", {})
    flat.update(runtime)
    return flat


def apply_saved_config(args, config_path):
    config = load_yaml(config_path)
    for key, value in _flatten_saved_config(config).items():
        if value is not None:
            setattr(args, key, value)
    return args

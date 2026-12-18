import argparse
import copy
import os
import random

import numpy as np
import torch

from exp.exp_main import Exp_Main
from exp.exp_spatial import Exp_Spatial
from utils.config import apply_saved_config, namespace_to_config
from utils.experiment import ExperimentManager


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Wind/PV Power Forecasting Research Platform - Final V2"
    )

    # Runtime / compatibility
    parser.add_argument("--mode", type=str, choices=["train", "test", "predict"], default=None)
    parser.add_argument("--is_training", type=int, default=1)
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--output_root", type=str, default="./outputs")
    parser.add_argument("--checkpoints", type=str, default=None,
                        help="Deprecated compatibility argument.")

    # Experiment identity
    parser.add_argument("--random_seed", type=int, default=2021)
    parser.add_argument("--model_id", type=str, default="test")
    parser.add_argument("--model", type=str, default="PatchTST")
    parser.add_argument("--des", type=str, default="Exp")

    # Step-3 model integration. Built-ins only need --model.
    parser.add_argument("--model_module", type=str, default=None)
    parser.add_argument("--model_class", type=str, default="Model")
    parser.add_argument("--model_adapter", type=str, default="direct",
                        choices=["direct", "encoder_decoder", "encoder_decoder_target", "spatial"])
    parser.add_argument("--model_init", type=str, default="args",
                        choices=["args", "kwargs", "none"])
    parser.add_argument("--model_kwargs", type=str, default="{}",
                        help="JSON object for extra model-specific parameters.")
    parser.add_argument("--itr", type=int, default=1)

    # Dataset identity
    parser.add_argument("--data", type=str, default="weather",
                        help="Step-2 V2 example: weather. Old datasets remain available through legacy names.")
    parser.add_argument("--root_path", type=str, default="../dataset/")
    parser.add_argument("--data_path", type=str, default="weather.csv")
    parser.add_argument("--date_col", type=str, default="date")
    parser.add_argument("--target", type=str, default="OT")
    parser.add_argument("--input_features", type=str, default="all",
                        help="Comma-separated feature names or 'all'.")
    parser.add_argument("--include_target_history", type=str2bool, default=True)
    parser.add_argument("--site_id", type=int, default=0)
    parser.add_argument("--freq", type=str, default="h")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--sort_by_time", type=str2bool, default=True)
    parser.add_argument("--drop_duplicate_timestamps", type=str2bool, default=True)

    # SDWPF / Longyuan dataset options (used only when --data sdwpf)
    parser.add_argument("--sdwpf_turbine_id", type=int, default=1,
                        help="Single-turbine Step-2 mode. Multi-turbine joint modeling is added later.")
    parser.add_argument("--sdwpf_chunk_size", type=int, default=500000,
                        help="CSV chunk size so the 4.7M-row file does not need to be loaded fully into memory.")
    parser.add_argument("--sdwpf_interval_minutes", type=int, default=10)
    parser.add_argument("--sdwpf_reindex_grid", type=str2bool, default=True,
                        help="Reindex the selected turbine onto a complete regular 10-minute grid.")
    parser.add_argument("--sdwpf_split_by_day", type=str2bool, default=True,
                        help="Keep train/val/test boundaries on whole Day values.")
    parser.add_argument("--sdwpf_clip_negative_power", type=str2bool, default=True,
                        help="Apply the paper caveat: negative Patv/Prtv values are set to zero.")
    parser.add_argument("--sdwpf_use_paper_validity_mask", type=str2bool, default=True,
                        help="Mask missing/unknown/abnormal Patv points using the paper rules.")
    parser.add_argument("--sdwpf_synthetic_start_date", type=str, default="2000-01-01",
                        help="Relative date origin used because SDWPF publishes Day+Tmstamp rather than a calendar date.")

    # Chronological split
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.2)

    # Preprocessing pipeline
    parser.add_argument("--missing_method", type=str, default="mean",
                        choices=["none", "ffill", "bfill", "linear", "mean", "median"])
    parser.add_argument("--outlier_method", type=str, default="none",
                        choices=["none", "quantile", "iqr", "zscore"])
    parser.add_argument("--outlier_lower_quantile", type=float, default=0.001)
    parser.add_argument("--outlier_upper_quantile", type=float, default=0.999)
    parser.add_argument("--outlier_iqr_factor", type=float, default=3.0)
    parser.add_argument("--outlier_zscore_limit", type=float, default=5.0)
    parser.add_argument("--input_scaler", type=str, default="standard",
                        choices=["standard", "minmax", "robust", "none"])
    parser.add_argument("--target_scaler", type=str, default="standard",
                        choices=["standard", "minmax", "robust", "none", "capacity"])
    parser.add_argument("--target_capacity", type=float, default=None,
                        help="Required only when target_scaler=capacity.")

    # Legacy data compatibility. Ignored by V2 weather dataset.
    parser.add_argument("--features", type=str, default="M", choices=["M", "S", "MS"])

    # Forecasting task
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--pred_len", type=int, default=96)

    # Model-dimension resolution
    parser.add_argument("--auto_model_dims", type=str2bool, default=True,
                        help="For V2 datasets infer enc_in/dec_in from data and set task c_out=1.")

    # PatchTST
    parser.add_argument("--fc_dropout", type=float, default=0.05)
    parser.add_argument("--head_dropout", type=float, default=0.0)
    parser.add_argument("--patch_len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--padding_patch", type=str, default="end")
    parser.add_argument("--revin", type=int, default=1)
    parser.add_argument("--affine", type=int, default=0)
    parser.add_argument("--subtract_last", type=int, default=0)
    parser.add_argument("--decomposition", type=int, default=1)
    parser.add_argument("--kernel_size", type=float, default=0.3)
    parser.add_argument("--individual", type=int, default=0)

    #STMGDDT
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None
    )

    parser.add_argument(
        "--num_nodes",
        type=int,
        default=134
    )

    parser.add_argument(
        "--st_blocks",
        type=int,
        default=2
    )

    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="exponential",
        choices=["none", "exponential"]
    )

    parser.add_argument(
        "--lr_decay",
        type=float,
        default=0.9
    )

    # TCN
    parser.add_argument(
        "--tcn_kernel_size",
        type=int,
        default=3,
        help="Kernel size for TCN convolution blocks."
    )

    # TimesNet
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of dominant periods used by TimesNet."
    )

    parser.add_argument(
        "--num_kernels",
        type=int,
        default=6,
        help="Number of Inception kernels used by TimesNet."
    )

    # Former-family parameters. enc/dec/c_out can be overwritten by V2 data schema.
    parser.add_argument("--embed_type", type=int, default=0)
    parser.add_argument("--enc_in", type=int, default=7)
    parser.add_argument("--dec_in", type=int, default=7)
    parser.add_argument("--c_out", type=int, default=1)
    parser.add_argument("--output_dim", type=int, default=1)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--e_layers", type=int, default=2)
    parser.add_argument("--d_layers", type=int, default=1)
    parser.add_argument("--d_ff", type=int, default=2048)
    parser.add_argument("--moving_avg", type=int, default=25)
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--distil", type=str2bool, default=True)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--embed", type=str, default="timeF")
    parser.add_argument("--activation", type=str, default="gelu")
    parser.add_argument("--output_attention", action="store_true")
    parser.add_argument("--do_predict", action="store_true")
    parser.add_argument("--pass_batch_y_to_model", action="store_true")
    # Add inside build_parser(), immediately after --model_kwargs:
    parser.add_argument("--pretrained_path", type=str, default=None)
    parser.add_argument("--foundation_cache_dir", type=str, default=None)
    parser.add_argument("--foundation_context_len", type=int, default=512)
    parser.add_argument("--foundation_quantile", type=str, default="0.5")
    parser.add_argument("--foundation_freq", type=str, default="h")
    parser.add_argument("--local_files_only", type=str2bool, default=False)
    parser.add_argument("--freeze_backbone", type=str2bool, default=True)
    parser.add_argument("--moirai_num_samples", type=int, default=100)

    # Optimization / loss
    parser.add_argument("--train_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--loss", type=str, default="mse",
                        choices=["mse", "mae", "huber", "smoothl1", "logcosh", "mse_mae"])
    parser.add_argument("--huber_delta", type=float, default=1.0)
    parser.add_argument("--loss_alpha", type=float, default=0.5)
    parser.add_argument("--lradj", type=str, default="type3")
    parser.add_argument("--pct_start", type=float, default=0.3)
    parser.add_argument("--use_amp", action="store_true")

    # GPU
    parser.add_argument("--use_gpu", type=str2bool, default=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--use_multi_gpu", action="store_true")
    parser.add_argument("--devices", type=str, default="0")

    # Evaluation / profiling
    parser.add_argument("--metric_scale", type=str, default="original",
                        choices=["original", "normalized"],
                        help="V2 metrics are recommended on original target scale.")
    parser.add_argument("--test_flop", action="store_true", default=False)
    parser.add_argument("--max_visualizations", type=int, default=10)
    parser.add_argument("--mape_threshold", type=float, default=1e-5)
    parser.add_argument("--inference_warmup_batches", type=int, default=5)

    return parser


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_devices(args):
    args.use_gpu = bool(torch.cuda.is_available() and args.use_gpu)
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(" ", "")
        args.device_ids = [int(item) for item in args.devices.split(",")]
        args.gpu = args.device_ids[0]
    else:
        args.device_ids = [args.gpu]
    return args


def resolve_mode(args):
    if args.mode is not None:
        return args.mode
    return "train" if int(args.is_training) == 1 else "test"


def load_run_config_if_needed(args, mode):
    if mode not in {"test", "predict"} or not args.run_dir:
        return args

    run_dir = os.path.abspath(args.run_dir)
    config_path = os.path.join(run_dir, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Saved config not found: {config_path}")

    runtime = {
        "mode": mode,
        "run_dir": run_dir,
        "use_gpu": args.use_gpu,
        "gpu": args.gpu,
        "use_multi_gpu": args.use_multi_gpu,
        "devices": args.devices,
    }
    args = apply_saved_config(args, config_path)
    for key, value in runtime.items():
        setattr(args, key, value)
    return args



def select_experiment_class(args):
    """Use the spatial runner only for the new joint spatial dataset/model."""
    if getattr(args, "data", None) == "sdwpf_spatial" or getattr(args, "model", None) == "STMGDDT":
        return Exp_Spatial
    return Exp_Main


def train_runs(base_args):
    for repeat_idx in range(base_args.itr):
        args = copy.deepcopy(base_args)
        args.repeat_idx = repeat_idx
        args.mode = "train"
        set_random_seed(args.random_seed)
        args = configure_devices(args)

        manager = ExperimentManager(args)
        args.run_dir = manager.run_dir
        manager.save_config(namespace_to_config(args))
        manager.save_metadata(status="running")
        manager.start_logging()

        try:
            print("=" * 80)
            print(f"Run directory : {manager.run_dir}")
            print(f"Model         : {args.model}")
            print(f"Dataset       : {args.data} / {args.data_path}")
            print(f"Target        : {args.target}")
            print(f"Sequence      : {args.seq_len} -> {args.pred_len}")
            print(f"Seed          : {args.random_seed}")
            print(f"Repeat index  : {repeat_idx}")
            print("=" * 80)

            exp = select_experiment_class(args)(args)
            exp.train()
            exp.test(load_best=False)
            if args.do_predict:
                exp.predict(load_best=False)
            manager.save_metadata(status="completed")
        except Exception as exc:
            manager.save_metadata(status="failed", extra={"error": repr(exc)})
            raise
        finally:
            manager.stop_logging()


def reload_run(args, mode):
    args.mode = mode
    args = configure_devices(args)
    set_random_seed(args.random_seed)

    run_dir = os.path.abspath(args.run_dir)
    args.run_dir = run_dir
    manager = ExperimentManager.from_existing(run_dir, args)
    manager.start_logging(log_name=f"{mode}.log")
    try:
        print("=" * 80)
        print(f"Reload mode   : {mode}")
        print(f"Run directory : {run_dir}")
        print("=" * 80)
        exp = select_experiment_class(args)(args)
        if mode == "test":
            exp.test(load_best=True)
        elif mode == "predict":
            exp.predict(load_best=True)
    finally:
        manager.stop_logging()


def main():
    parser = build_parser()
    args = parser.parse_args()
    mode = resolve_mode(args)
    args.mode = mode
    args = load_run_config_if_needed(args, mode)

    if mode == "train":
        train_runs(args)
    else:
        if not args.run_dir:
            raise ValueError(f"--run_dir is required for mode={mode}.")
        reload_run(args, mode)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

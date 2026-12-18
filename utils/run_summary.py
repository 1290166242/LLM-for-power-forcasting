import csv
import json
import os


SUMMARY_FIELDS = [
    "run_id", "model", "dataset", "data_path", "target", "seed",
    "seq_len", "pred_len", "loss",
    "MAE", "MSE", "RMSE", "MAPE", "WAPE",
    "SMAPE", "R2", "BIAS",
    "valid_target_ratio",
    "total_parameters", "trainable_parameters", "model_size_mb",
    "total_training_time_sec", "average_epoch_time_sec", "epochs_completed",
    "forward_latency_ms_per_sample", "forward_throughput_samples_per_sec",
    "end_to_end_latency_ms_per_sample", "end_to_end_throughput_samples_per_sec",
    "peak_gpu_memory_mb",
    "run_dir",
]


def _load_json(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


def build_run_summary(args, run_dir, test_result):
    training = _load_json(os.path.join(run_dir, "metrics", "training_summary.json"))
    return {
        "run_id": os.path.basename(os.path.abspath(run_dir)),
        "model": getattr(args, "model", None),
        "dataset": getattr(args, "data", None),
        "data_path": getattr(args, "data_path", None),
        "target": getattr(args, "target", None),
        "seed": getattr(args, "random_seed", None),
        "seq_len": getattr(args, "seq_len", None),
        "pred_len": getattr(args, "pred_len", None),
        "loss": getattr(args, "loss", None),
        "MAE": test_result.get("MAE"),
        "MSE": test_result.get("MSE"),
        "RMSE": test_result.get("RMSE"),
        "MAPE": test_result.get("MAPE"),
        "WAPE": test_result.get("WAPE"),
        "SMAPE": test_result.get("SMAPE"),
        "R2": test_result.get("R2"),
        "BIAS": test_result.get("BIAS"),
        "valid_target_ratio": test_result.get("valid_target_ratio"),
        "total_parameters": test_result.get("total_parameters"),
        "trainable_parameters": test_result.get("trainable_parameters"),
        "model_size_mb": test_result.get("model_size_mb"),
        "total_training_time_sec": training.get("total_training_time_sec"),
        "average_epoch_time_sec": training.get("average_epoch_time_sec"),
        "epochs_completed": training.get("epochs_completed"),
        "forward_latency_ms_per_sample": test_result.get("forward_latency_ms_per_sample"),
        "forward_throughput_samples_per_sec": test_result.get("forward_throughput_samples_per_sec"),
        "end_to_end_latency_ms_per_sample": test_result.get("end_to_end_latency_ms_per_sample"),
        "end_to_end_throughput_samples_per_sec": test_result.get("end_to_end_throughput_samples_per_sec"),
        "peak_gpu_memory_mb": test_result.get("peak_gpu_memory_mb"),
        "run_dir": os.path.abspath(run_dir),
    }


def save_run_summary(args, run_dir, test_result):
    summary = build_run_summary(args, run_dir, test_result)

    per_run_path = os.path.join(run_dir, "summary.json")
    with open(per_run_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False, allow_nan=True)

    output_root = os.path.abspath(getattr(args, "output_root", os.path.dirname(run_dir)))
    os.makedirs(output_root, exist_ok=True)
    csv_path = os.path.join(output_root, "runs_summary.csv")

    # Upsert by run_id: re-testing the same run updates one row instead of
    # creating duplicates in the global experiment table.
    rows = []
    if os.path.exists(csv_path):
        try:
            with open(csv_path, "r", newline="", encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
        except Exception:
            rows = []

    by_id = {row.get("run_id"): row for row in rows if row.get("run_id")}
    by_id[summary["run_id"]] = summary

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in by_id.values():
            writer.writerow(row)

    return per_run_path, csv_path

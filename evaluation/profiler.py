import time

import torch

from utils.tools import count_parameters, estimate_model_size_mb


class ModelProfiler:
    """Measure model size and forward-pass efficiency consistently."""

    def __init__(self, model, device, use_gpu=False, warmup_batches=5):
        self.model = model
        self.device = device
        self.use_gpu = bool(use_gpu and torch.cuda.is_available())
        self.warmup_batches = max(0, int(warmup_batches))
        self.forward_seconds = 0.0
        self.forward_samples = 0
        self.end_to_end_seconds = 0.0
        self.end_to_end_samples = 0

    def reset(self):
        self.forward_seconds = 0.0
        self.forward_samples = 0
        self.end_to_end_seconds = 0.0
        self.end_to_end_samples = 0
        if self.use_gpu:
            torch.cuda.reset_peak_memory_stats(self.device)

    def synchronize(self):
        if self.use_gpu:
            torch.cuda.synchronize(self.device)

    def start_timer(self):
        self.synchronize()
        return time.perf_counter()

    def stop_forward(self, start, batch_size, batch_index):
        self.synchronize()
        elapsed = time.perf_counter() - start
        if batch_index >= self.warmup_batches:
            self.forward_seconds += elapsed
            self.forward_samples += int(batch_size)
        return elapsed

    def add_end_to_end(self, elapsed, batch_size, batch_index):
        if batch_index >= self.warmup_batches:
            self.end_to_end_seconds += float(elapsed)
            self.end_to_end_samples += int(batch_size)

    def summary(self):
        total_params, trainable_params = count_parameters(self.model)
        model_size_mb = estimate_model_size_mb(self.model)

        forward_latency = (
            self.forward_seconds / self.forward_samples * 1000.0
            if self.forward_samples > 0 else None
        )
        forward_throughput = (
            self.forward_samples / self.forward_seconds
            if self.forward_seconds > 0 else None
        )
        e2e_latency = (
            self.end_to_end_seconds / self.end_to_end_samples * 1000.0
            if self.end_to_end_samples > 0 else None
        )
        e2e_throughput = (
            self.end_to_end_samples / self.end_to_end_seconds
            if self.end_to_end_seconds > 0 else None
        )
        peak_gpu_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            if self.use_gpu else None
        )

        return {
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "model_size_mb": float(model_size_mb),
            "forward_latency_ms_per_sample": forward_latency,
            "forward_throughput_samples_per_sec": forward_throughput,
            "end_to_end_latency_ms_per_sample": e2e_latency,
            "end_to_end_throughput_samples_per_sec": e2e_throughput,
            "peak_gpu_memory_mb": peak_gpu_mb,
            "profiling_warmup_batches": self.warmup_batches,
        }

import json
import os
import platform
import socket
import sys
import uuid
from datetime import datetime

import torch

from utils.config import save_yaml


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False


class ExperimentManager:
    def __init__(self, args):
        self.args = args
        self.output_root = os.path.abspath(args.output_root)
        self.run_id = self._build_run_id(args)
        self.run_dir = os.path.join(self.output_root, self.run_id)
        self.logs_dir = os.path.join(self.run_dir, "logs")
        self.checkpoints_dir = os.path.join(self.run_dir, "checkpoints")
        self.metrics_dir = os.path.join(self.run_dir, "metrics")
        self.predictions_dir = os.path.join(self.run_dir, "predictions")
        self.figures_dir = os.path.join(self.run_dir, "figures")
        self.artifacts_dir = os.path.join(self.run_dir, "artifacts")
        self._stdout = None
        self._stderr = None
        self._log_file = None
        self._create_dirs()

    @classmethod
    def from_existing(cls, run_dir, args):
        obj = cls.__new__(cls)
        obj.args = args
        obj.run_dir = os.path.abspath(run_dir)
        obj.output_root = os.path.dirname(obj.run_dir)
        obj.run_id = os.path.basename(obj.run_dir)
        obj.logs_dir = os.path.join(obj.run_dir, "logs")
        obj.checkpoints_dir = os.path.join(obj.run_dir, "checkpoints")
        obj.metrics_dir = os.path.join(obj.run_dir, "metrics")
        obj.predictions_dir = os.path.join(obj.run_dir, "predictions")
        obj.figures_dir = os.path.join(obj.run_dir, "figures")
        obj.artifacts_dir = os.path.join(obj.run_dir, "artifacts")
        obj._stdout = None
        obj._stderr = None
        obj._log_file = None
        obj._create_dirs()
        return obj

    @staticmethod
    def _sanitize(value):
        value = str(value)
        safe = []
        for char in value:
            if char.isalnum() or char in {"-", "_"}:
                safe.append(char)
            else:
                safe.append("-")
        text = "".join(safe).strip("-")
        return text[:48] if text else "run"

    def _build_run_id(self, args):
        now = datetime.now()
        timestamp = now.strftime("%Y%m%d-%H%M%S-") + f"{now.microsecond // 1000:03d}"
        unique = uuid.uuid4().hex[:6]
        model = self._sanitize(args.model)
        model_id = self._sanitize(args.model_id)
        data = self._sanitize(args.data)
        seed = self._sanitize(args.random_seed)
        return f"{timestamp}_{model}_{model_id}_{data}_seed{seed}_{unique}"

    def _create_dirs(self):
        for path in [
            self.run_dir,
            self.logs_dir,
            self.checkpoints_dir,
            self.metrics_dir,
            self.predictions_dir,
            self.figures_dir,
            self.artifacts_dir,
        ]:
            os.makedirs(path, exist_ok=True)

    def save_config(self, config):
        save_yaml(config, os.path.join(self.run_dir, "config.yaml"))

    def save_metadata(self, status, extra=None):
        path = os.path.join(self.run_dir, "metadata.json")
        existing = {}
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as file:
                    existing = json.load(file)
            except Exception:
                existing = {}

        metadata = {
            **existing,
            "run_id": self.run_id,
            "status": status,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(sys.argv),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
        }
        if "created_at" not in metadata:
            metadata["created_at"] = datetime.now().isoformat(timespec="seconds")
        if extra:
            metadata.update(extra)

        with open(path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)

    def start_logging(self, log_name="run.log"):
        if self._log_file is not None:
            return
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        log_path = os.path.join(self.logs_dir, log_name)
        self._log_file = open(log_path, "a", encoding="utf-8", buffering=1)
        sys.stdout = TeeStream(self._stdout, self._log_file)
        sys.stderr = TeeStream(self._stderr, self._log_file)

    def stop_logging(self):
        if self._log_file is None:
            return
        sys.stdout = self._stdout
        sys.stderr = self._stderr
        self._log_file.close()
        self._log_file = None
        self._stdout = None
        self._stderr = None

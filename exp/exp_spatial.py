"""Isolated experiment runner for STMGDDT / joint spatial SDWPF forecasting.

This class intentionally does not use Exp_Main.__init__, because the ordinary
build_data_module(args) path should not need to know about the new spatial task.
It reuses the existing Exp_Main helper methods, CheckpointManager, EarlyStopping,
Loss Registry, Profiler and experiment output layout, while keeping its train/test
protocol isolated from all existing single-series experiments.
"""
from __future__ import annotations

import csv
import json
import os
import time

import numpy as np
import torch
from torch import optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader

from engine.checkpoint import CheckpointManager
from evaluation.profiler import ModelProfiler
from evaluation.spatial_evaluator import evaluate_spatial, spatial_horizon_metrics
from exp.exp_basic import Exp_Basic
from exp.exp_main import Exp_Main
from losses.registry import build_loss
from modeling.spatial_adapter import SpatialForecastAdapter
from utils.config import namespace_to_config
from utils.run_summary import save_run_summary
from utils.tools import (
    EarlyStopping,
    count_parameters,
    estimate_model_size_mb,
    visual,
)
from data_provider.datasets.sdwpf_spatial import SdwpfSpatialDataset


class Exp_Spatial(Exp_Main):
    """STMGDDT experiment implementation isolated from the normal Exp_Main path."""

    def __init__(self, args):
        self.run_dir = os.path.abspath(args.run_dir)
        self.checkpoint_dir = os.path.join(self.run_dir, "checkpoints")
        self.metrics_dir = os.path.join(self.run_dir, "metrics")
        self.predictions_dir = os.path.join(self.run_dir, "predictions")
        self.figures_dir = os.path.join(self.run_dir, "figures")
        self.artifacts_dir = os.path.join(self.run_dir, "artifacts")
        for path in (
            self.checkpoint_dir,
            self.metrics_dir,
            self.predictions_dir,
            self.figures_dir,
            self.artifacts_dir,
        ):
            os.makedirs(path, exist_ok=True)

        # Initialise only the stable base class. In particular, do not call
        # Exp_Main.__init__, which would invoke build_data_module(args) for a
        # dataset name that is intentionally private to this spatial experiment.
        Exp_Basic.__init__(self, args)
        self.checkpoints = CheckpointManager(self.checkpoint_dir)
        self.data_info = None
        self.cache_dir = getattr(args, "cache_dir", None)
        if not self.cache_dir:
            self.cache_dir = os.path.join(args.root_path, "processed_spatial")
        metadata_path = os.path.join(self.cache_dir, "metadata.json")
        if not os.path.isfile(metadata_path):
            raise FileNotFoundError(
                f"Spatial cache metadata not found: {metadata_path}. "
                "Run tools/prepare_sdwpf_spatial.py first."
            )
        with open(metadata_path, "r", encoding="utf-8") as file:
            self.spatial_metadata = json.load(file)

    def _build_model(self):
        # Deliberately instantiate this model directly. No changes to the existing
        # model registry/factory are required for the first isolated integration.
        from models.STMGDDT import Model as STMGDDTModel

        backbone = STMGDDTModel(self.args)
        return SpatialForecastAdapter(backbone, self.args).float()

    def _get_data(self, flag):
        dataset = SdwpfSpatialDataset(
            root_path=self.args.root_path,
            cache_dir=self.cache_dir,
            flag=flag,
            seq_len=self.args.seq_len,
            pred_len=self.args.pred_len,
        )
        loader = DataLoader(
            dataset,
            batch_size=int(self.args.batch_size),
            shuffle=(flag == "train"),
            num_workers=int(self.args.num_workers),
            drop_last=False,
            pin_memory=bool(self.args.use_gpu),
        )
        return dataset, loader, dataset.info

    def _ensure_model(self, data_info):
        if self.model is not None:
            return
        # The node and feature dimensions belong to the spatial data schema.
        self.args.enc_in = int(data_info["num_features"])
        self.args.dec_in = int(data_info["num_features"])
        self.args.c_out = 1
        self.args.output_dim = 1
        self.args.num_nodes = int(data_info["num_nodes"])
        self.data_info = data_info
        self.model = self._build_model().to(self.device)
        self._save_resolved_config()
        self._save_model_artifact()
        print("-" * 78)
        print("Spatial data/model dimensions")
        print(f"Data API       : {data_info.get('api_version')}")
        print(f"Nodes          : {data_info.get('num_nodes')}")
        print(f"Input features : {data_info.get('num_features')}")
        print(f"Target         : {data_info.get('target_name')}")
        print(f"Sequence       : {self.args.seq_len} -> {self.args.pred_len}")
        print(f"Model          : STMGDDT")
        print("-" * 78)

    def _save_model_artifact(self):
        total_params, trainable_params = count_parameters(self.model)
        payload = {
            "model": "STMGDDT",
            "module": "models.STMGDDT",
            "adapter": "spatial",
            "input_shape": ["batch", int(self.args.seq_len),
                            int(self.args.num_nodes), int(self.args.enc_in)],
            "output_shape": ["batch", int(self.args.pred_len),
                             int(self.args.num_nodes), 1],
            "parameters": {
                "total": int(total_params),
                "trainable": int(trainable_params),
            },
            "paper_reproduction_note": (
                "Engineering reimplementation. The current frequency branch uses "
                "FFT attention and is not an exact VMD/IMFA reproduction."
            ),
        }
        with open(os.path.join(self.artifacts_dir, "model_config.json"),
                  "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)

    def _prepare_batch(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("Spatial dataset must return a dictionary batch.")
        moved = {
            key: value.to(self.device, non_blocking=True)
            if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        x = moved["past_values"].float()
        target = moved["target"].float()
        mask = moved["target_mask"].bool()
        graphs = moved["graph_adj"].float()
        target_index = int(self.spatial_metadata["target_index"])
        past_target = x[..., target_index:target_index + 1]
        moved.update({
            "api_version": "spatial_v1",
            "x": x,
            "past_values": x,
            "target": target,
            "target_mask": mask,
            "graph_adj": graphs,
            "past_target": past_target,
            "target_index": target_index,
            "legacy_batch_y": None,
        })
        return moved

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=float(self.args.learning_rate))

    def _select_criterion(self):
        return build_loss(self.args)

    def _masked_loss(self, criterion, prediction, target, valid_mask=None):
        return criterion(prediction, target, valid_mask)

    def vali(self, vali_loader, criterion):
        losses = []
        self.model.eval()
        with torch.no_grad():
            for batch in vali_loader:
                prepared = self._prepare_batch(batch)
                with torch.cuda.amp.autocast(enabled=bool(self.args.use_amp)):
                    output = self._call_model(prepared, training=False)
                    prediction, target = self._prediction_and_target(output, prepared)
                    loss = self._masked_loss(
                        criterion, prediction, target, prepared["target_mask"]
                    )
                if loss is not None and torch.isfinite(loss):
                    losses.append(float(loss.item()))
        self.model.train()
        if not losses:
            raise RuntimeError(
                "Validation produced no finite masked losses. Check target masks, "
                "split boundaries, and preprocessing cache."
            )
        return float(np.mean(losses))

    def train(self):
        train_data, train_loader, train_info = self._get_data("train")
        _, vali_loader, vali_info = self._get_data("val")
        self._ensure_model(train_info)
        self._validate_data_info(train_info, vali_info)

        train_steps = len(train_loader)
        if train_steps == 0:
            raise RuntimeError("Spatial training DataLoader is empty.")

        optimizer = self._select_optimizer()
        criterion = self._select_criterion()
        scheduler_name = getattr(self.args, "lr_scheduler", "exponential")
        if scheduler_name == "exponential":
            scheduler = lr_scheduler.ExponentialLR(
                optimizer, gamma=float(getattr(self.args, "lr_decay", 0.9))
            )
        elif scheduler_name == "none":
            scheduler = None
        else:
            raise ValueError(f"Unsupported spatial lr_scheduler: {scheduler_name}")

        scaler = torch.cuda.amp.GradScaler(enabled=bool(self.args.use_amp))
        early_stopping = EarlyStopping(
            patience=int(self.args.patience),
            verbose=True,
            checkpoint_path=self.checkpoints.best_path,
        )

        history = []
        epoch_times = []
        train_start = time.perf_counter()
        for epoch in range(int(self.args.train_epochs)):
            self.model.train()
            epoch_start = time.perf_counter()
            train_losses = []

            for step, batch in enumerate(train_loader):
                optimizer.zero_grad(set_to_none=True)
                prepared = self._prepare_batch(batch)
                with torch.cuda.amp.autocast(enabled=bool(self.args.use_amp)):
                    output = self._call_model(prepared, training=True)
                    prediction, target = self._prediction_and_target(output, prepared)
                    loss = self._masked_loss(
                        criterion, prediction, target, prepared["target_mask"]
                    )

                if loss is None:
                    continue
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite training loss at epoch={epoch + 1}, step={step + 1}"
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_losses.append(float(loss.item()))

                if (step + 1) % 100 == 0:
                    print(
                        f"iters: {step + 1}, epoch: {epoch + 1} | "
                        f"loss: {loss.item():.7f}"
                    )

            if not train_losses:
                raise RuntimeError(
                    "No valid training batches contributed to the loss. "
                    "Check target_mask and the SDWPF validity rules."
                )

            epoch_time = time.perf_counter() - epoch_start
            epoch_times.append(epoch_time)
            train_loss = float(np.mean(train_losses))
            val_loss = self.vali(vali_loader, criterion)
            current_lr = float(optimizer.param_groups[0]["lr"])
            history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": current_lr,
                "epoch_time_sec": epoch_time,
            })
            self._save_json("training_history.json", history)

            print(
                f"Epoch: {epoch + 1}/{self.args.train_epochs} | "
                f"Train Loss: {train_loss:.7f} | Val Loss: {val_loss:.7f} | "
                f"LR: {current_lr:.7g} | Time: {epoch_time:.2f}s"
            )

            early_stopping(
                val_loss,
                self.model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch + 1,
                config=namespace_to_config(self.args),
            )
            if early_stopping.early_stop:
                print("Early stopping")
                break

            # One exponential decay step per epoch, only for this spatial run.
            if scheduler is not None:
                scheduler.step()

        total_time = time.perf_counter() - train_start
        last_epoch = history[-1]["epoch"] if history else 0
        last_val = history[-1]["val_loss"] if history else None
        self.checkpoints.save_last(
            self.model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=last_epoch,
            val_loss=last_val,
            config=namespace_to_config(self.args),
        )
        self.checkpoints.load_best(self.model, self.device)

        summary = {
            "total_training_time_sec": total_time,
            "average_epoch_time_sec": float(np.mean(epoch_times)) if epoch_times else None,
            "epochs_completed": len(history),
            "best_val_loss": early_stopping.val_loss_min,
            "best_checkpoint": self.checkpoints.best_path,
            "last_checkpoint": self.checkpoints.last_path,
            "data_api": train_info.get("api_version"),
            "target_name": train_info.get("target_name"),
            "output_dim": 1,
            "num_nodes": train_info.get("num_nodes"),
            "scheduler": scheduler_name,
            "lr_decay": getattr(self.args, "lr_decay", None),
        }
        self._save_json("training_summary.json", summary)
        print(f"Spatial training completed in {total_time:.2f}s")
        print(f"Best checkpoint: {self.checkpoints.best_path}")
        print(f"Last checkpoint: {self.checkpoints.last_path}")
        return self.model

    def test(self, load_best=False):
        test_data, test_loader, test_info = self._get_data("test")
        self._ensure_model(test_info)
        if load_best:
            print(f"Loading best checkpoint: {self.checkpoints.best_path}")
            self.checkpoints.load_best(self.model, self.device)

        pred_batches, true_batches, mask_batches = [], [], []
        input_samples = []
        max_vis = max(0, int(getattr(self.args, "max_visualizations", 0)))
        profiler = ModelProfiler(
            self.model,
            self.device,
            use_gpu=self.args.use_gpu,
            warmup_batches=self.args.inference_warmup_batches,
        )
        profiler.reset()
        self.model.eval()
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                e2e_start = profiler.start_timer()
                prepared = self._prepare_batch(batch)
                forward_start = profiler.start_timer()
                with torch.cuda.amp.autocast(enabled=bool(self.args.use_amp)):
                    output = self._call_model(prepared, training=False)
                    prediction, target = self._prediction_and_target(output, prepared)
                profiler.stop_forward(
                    forward_start,
                    batch_size=int(prepared["x"].shape[0]),
                    batch_index=i,
                )
                profiler.synchronize()
                profiler.add_end_to_end(
                    time.perf_counter() - e2e_start,
                    batch_size=int(prepared["x"].shape[0]),
                    batch_index=i,
                )
                pred_batches.append(prediction.detach().cpu().numpy())
                true_batches.append(target.detach().cpu().numpy())
                mask_batches.append(prepared["target_mask"].detach().cpu().numpy().astype(bool))
                if i < max_vis:
                    input_samples.append(prepared["x"][:1].detach().cpu().numpy())

        if not pred_batches:
            raise RuntimeError("Spatial test DataLoader is empty.")

        pred_scaled = np.concatenate(pred_batches, axis=0)
        true_scaled = np.concatenate(true_batches, axis=0)
        masks = np.concatenate(mask_batches, axis=0)
        input_values = (
            np.concatenate(input_samples, axis=0)
            if input_samples else None
        )

        target_mean = float(self.spatial_metadata["scaler_mean"][
            int(self.spatial_metadata["target_index"])
        ])
        target_std = float(self.spatial_metadata["scaler_std"][
            int(self.spatial_metadata["target_index"])
        ])
        pred_original = pred_scaled * target_std + target_mean
        true_original = true_scaled * target_std + target_mean

        rated_capacity = getattr(self.args, "target_capacity", None)
        metrics = evaluate_spatial(
            pred_scaled,
            true_scaled,
            masks,
            target_mean=target_mean,
            target_std=target_std,
            rated_power_kw=rated_capacity,
            mape_threshold=float(getattr(self.args, "mape_threshold", 1e-5)),
        )
        horizon_rows = spatial_horizon_metrics(
            pred_scaled,
            true_scaled,
            masks,
            target_mean=target_mean,
            target_std=target_std,
            mape_threshold=float(getattr(self.args, "mape_threshold", 1e-5)),
        )

        # Save horizon metrics without changing the ordinary Evaluator.
        horizon_csv = os.path.join(self.metrics_dir, "horizon_metrics.csv")
        if horizon_rows:
            with open(horizon_csv, "w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(horizon_rows[0].keys()))
                writer.writeheader()
                writer.writerows(horizon_rows)
        self._save_json("horizon_metrics.json", horizon_rows)

        np.save(os.path.join(self.predictions_dir, "pred_scaled.npy"), pred_scaled)
        np.save(os.path.join(self.predictions_dir, "true_scaled.npy"), true_scaled)
        np.save(os.path.join(self.predictions_dir, "pred.npy"), pred_original)
        np.save(os.path.join(self.predictions_dir, "true.npy"), true_original)
        np.save(os.path.join(self.predictions_dir, "target_mask.npy"), masks)
        if input_values is not None:
            np.save(os.path.join(self.predictions_dir, "input_samples.npy"), input_values)

        # Plot only the selected sample inputs, and only the first turbine.
        for i in range(min(max_vis, len(pred_original), len(input_values) if input_values is not None else 0)):
            past = input_values[i, :, 0, int(self.spatial_metadata["target_index"])]
            past = past * target_std + target_mean
            gt = np.concatenate([past, true_original[i, :, 0, 0]], axis=0)
            pd = np.concatenate([past, pred_original[i, :, 0, 0]], axis=0)
            visual(gt, pd, os.path.join(self.figures_dir, f"sample_{i:04d}_turbine0.pdf"))

        efficiency = profiler.summary()
        total_params, trainable_params = count_parameters(self.model)
        result = {
            **metrics,
            **efficiency,
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "model_size_mb": float(estimate_model_size_mb(self.model)),
            "metric_scale": "original",
            "target_name": test_info.get("target_name", "Patv"),
            "data_api": test_info.get("api_version", "spatial_v1"),
            "prediction_shape": list(pred_original.shape),
            "forecast_horizon": int(pred_original.shape[1]),
            "num_nodes": int(pred_original.shape[2]),
            "run_dir": self.run_dir,
            "paper_reproduction_note": (
                "Engineering reimplementation; frequency branch is FFT attention, "
                "not exact VMD/IMFA."
            ),
        }
        self._save_json("test_metrics.json", result)

        summary_json, summary_csv = save_run_summary(self.args, self.run_dir, result)
        result["run_summary_json"] = summary_json
        result["global_summary_csv"] = summary_csv
        self._save_json("test_metrics.json", result)

        print("=" * 78)
        print("STMGDDT Spatial Test Results")
        print(f"MAE (kW)              : {result['MAE']:.6f}")
        print(f"RMSE (kW)             : {result['RMSE']:.6f}")
        print(f"WAPE (%)              : {result['WAPE'] * 100:.4f}")
        print(f"Valid targets         : {result['valid_target_points']} / {result['total_target_points']}")
        if "NMAE_comprehensive_percent" in result:
            print(f"Paper NMAE-composite % : {result['NMAE_comprehensive_percent']:.6f}")
            print(f"Paper NRMSE-composite %: {result['NRMSE_comprehensive_percent']:.6f}")
        print(f"Metrics               : {os.path.join(self.metrics_dir, 'test_metrics.json')}")
        print(f"Horizon metrics       : {horizon_csv}")
        print("=" * 78)
        return result

    def predict(self, load_best=False):
        raise NotImplementedError(
            "Spatial prediction-only windows are not part of this reproduction package. "
            "Train/test evaluation is supported."
        )

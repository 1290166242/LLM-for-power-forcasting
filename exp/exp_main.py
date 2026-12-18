import json
import os
import time

import numpy as np
import torch
from torch import optim
from torch.optim import lr_scheduler

from data_provider.data_factory import build_data_module
from engine.checkpoint import CheckpointManager
from evaluation.evaluator import ForecastEvaluator
from evaluation.profiler import ModelProfiler
from exp.exp_basic import Exp_Basic
from losses.registry import build_loss
from modeling.factory import build_forecast_model, describe_forecast_model
from utils.config import namespace_to_config, save_yaml
from utils.run_summary import save_run_summary
from utils.tools import (
    EarlyStopping,
    adjust_learning_rate,
    count_parameters,
    estimate_model_size_mb,
    load_checkpoint,
    save_checkpoint,
    test_params_flop,
    visual,
)


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        self.run_dir = os.path.abspath(args.run_dir)
        self.checkpoint_dir = os.path.join(self.run_dir, "checkpoints")
        self.metrics_dir = os.path.join(self.run_dir, "metrics")
        self.predictions_dir = os.path.join(self.run_dir, "predictions")
        self.figures_dir = os.path.join(self.run_dir, "figures")
        self.artifacts_dir = os.path.join(self.run_dir, "artifacts")
        for path in [
            self.checkpoint_dir,
            self.metrics_dir,
            self.predictions_dir,
            self.figures_dir,
            self.artifacts_dir,
        ]:
            os.makedirs(path, exist_ok=True)

        super().__init__(args)
        self.checkpoints = CheckpointManager(self.checkpoint_dir)
        self.data_module = build_data_module(args)
        self.data_info = None

    def _build_model(self):
        return build_forecast_model(self.args)

    def _get_data(self, flag):
        return self.data_module.get_loader(flag)

    def _ensure_model(self, data_info):
        if self.model is not None:
            return

        self.data_info = data_info
        if data_info.get("api_version") == "power_v2" and self.args.auto_model_dims:
            n_features = int(data_info["num_features"])
            self.args.enc_in = n_features
            self.args.dec_in = n_features
            # The forecasting task itself is one-dimensional from Step 2 onward.
            # PatchTST/DLinear may still emit all input channels until Step 3; the
            # trainer selects target_index in that transitional case.
            self.args.c_out = 1
            self.args.output_dim = 1

        self.model = self._build_model().to(self.device)
        self._save_resolved_config()
        self._save_model_artifact()

        print("-" * 80)
        print("Resolved data/model dimensions")
        print(f"Data API      : {data_info.get('api_version')}")
        print(f"Input features: {data_info.get('num_features')}")
        print(f"Target        : {data_info.get('target_name')}")
        print(f"Target index  : {data_info.get('target_index')}")
        print(f"enc_in        : {self.args.enc_in}")
        print(f"dec_in        : {self.args.dec_in}")
        print(f"c_out(task)   : {self.args.c_out}")
        model_info = describe_forecast_model(self.model)
        print(f"Model adapter : {model_info.get('adapter', 'unknown')}")
        print("-" * 80)

    def _save_resolved_config(self):
        save_yaml(namespace_to_config(self.args), os.path.join(self.run_dir, "config.yaml"))

    def _save_model_artifact(self):
        total_params, trainable_params = count_parameters(self.model)
        payload = {
            **describe_forecast_model(self.model),
            "resolved_dimensions": {
                "enc_in": int(self.args.enc_in),
                "dec_in": int(self.args.dec_in),
                "c_out": int(self.args.c_out),
                "output_dim": int(self.args.output_dim),
            },
            "parameters": {
                "total": int(total_params),
                "trainable": int(trainable_params),
            },
        }
        with open(os.path.join(self.artifacts_dir, "model_config.json"),
                  "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return build_loss(self.args)

    def _masked_loss(self, criterion, prediction, target, valid_mask=None):
        return criterion(prediction, target, valid_mask)

    def _prepare_batch(self, batch):
        if isinstance(batch, dict):
            past_values = batch["past_values"].float().to(self.device)
            target = batch["target"].float().to(self.device)
            target_mask = batch.get("target_mask")
            if target_mask is None:
                target_mask = torch.ones_like(target, dtype=torch.bool, device=self.device)
            else:
                target_mask = target_mask.bool().to(self.device)
            past_target = batch["past_target"].float().to(self.device)
            x_mark = batch["past_time_features"].float().to(self.device)
            y_mark = batch["future_time_features"].float().to(self.device)
            decoder_context = batch["decoder_context"].float().to(self.device)

            zeros = torch.zeros(
                decoder_context.shape[0],
                self.args.pred_len,
                decoder_context.shape[-1],
                dtype=decoder_context.dtype,
                device=self.device,
            )
            dec_inp = torch.cat([decoder_context, zeros], dim=1)
            target_index = int(batch["target_index"].reshape(-1)[0].item())

            return {
                "api_version": "power_v2",
                "x": past_values,
                "target": target,
                "target_mask": target_mask,
                "past_target": past_target,
                "x_mark": x_mark,
                "y_mark": y_mark,
                "dec_inp": dec_inp,
                "target_index": target_index,
                "legacy_batch_y": None,
            }

        if not isinstance(batch, (list, tuple)) or len(batch) != 4:
            raise TypeError(
                "Unsupported batch format. V2 datasets must return a dictionary; "
                "legacy datasets must return (batch_x, batch_y, batch_x_mark, batch_y_mark)."
            )

        batch_x, batch_y, batch_x_mark, batch_y_mark = batch
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)
        dec_zeros = torch.zeros_like(batch_y[:, -self.args.pred_len:, :])
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_zeros], dim=1)
        f_dim = -1 if self.args.features == "MS" else 0
        legacy_target = batch_y[:, -self.args.pred_len:, f_dim:]
        target_index = -1 if self.args.features == "MS" else None
        return {
            "api_version": "legacy",
            "x": batch_x,
            "target": legacy_target,
            "target_mask": torch.ones_like(legacy_target, dtype=torch.bool),
            "past_target": batch_x[:, :, -1:],
            "x_mark": batch_x_mark,
            "y_mark": batch_y_mark,
            "dec_inp": dec_inp,
            "target_index": target_index,
            "legacy_batch_y": batch_y,
        }

    def _call_model(self, prepared, training=False):
        output = self.model(prepared)
        if not isinstance(output, dict) or "pred" not in output:
            raise TypeError(
                "Every Step-3 adapter must return a dict containing the key 'pred'."
            )
        return output

    def _prediction_and_target(self, model_output, prepared):
        prediction = model_output["pred"]
        target = prepared["target"]
        if target is None:
            raise RuntimeError("Prepared batch has no target.")
        if prediction.shape != target.shape:
            raise RuntimeError(
                f"Prediction/target mismatch after adaptation: "
                f"pred={tuple(prediction.shape)}, target={tuple(target.shape)}"
            )
        return prediction, target

    def vali(self, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for batch in vali_loader:
                prepared = self._prepare_batch(batch)
                with torch.cuda.amp.autocast(enabled=self.args.use_amp):
                    outputs = self._call_model(prepared, training=False)
                    prediction, target = self._prediction_and_target(outputs, prepared)
                    loss = self._masked_loss(
                        criterion, prediction, target, prepared.get("target_mask")
                    )
                if loss is not None:
                    total_loss.append(loss.item())
        self.model.train()
        return float(np.mean(total_loss)) if total_loss else float("nan")

    def train(self):
        _, train_loader, train_info = self._get_data(flag="train")
        _, vali_loader, vali_info = self._get_data(flag="val")
        self._ensure_model(train_info)
        self._validate_data_info(train_info, vali_info)
        if bool(getattr(self.model, 'inference_only', False)):
            print('Inference-only foundation model: skip supervised training.')
            self._save_json('training_summary.json', {'training': 'skipped', 'reason': 'zero_shot_inference'})
            return self.model

        train_steps = len(train_loader)
        if train_steps == 0:
            raise RuntimeError("Training DataLoader is empty. Check data length/batch_size.")

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        scheduler = lr_scheduler.OneCycleLR(
            optimizer=model_optim,
            steps_per_epoch=train_steps,
            pct_start=self.args.pct_start,
            epochs=self.args.train_epochs,
            max_lr=self.args.learning_rate,
        )
        scaler = torch.cuda.amp.GradScaler(enabled=self.args.use_amp)

        best_path = self.checkpoints.best_path
        last_path = self.checkpoints.last_path
        early_stopping = EarlyStopping(
            patience=self.args.patience,
            verbose=True,
            checkpoint_path=best_path,
        )

        history = []
        epoch_times = []
        train_start = time.perf_counter()

        for epoch in range(self.args.train_epochs):
            self.model.train()
            epoch_start = time.perf_counter()
            train_loss = []

            for i, batch in enumerate(train_loader):
                model_optim.zero_grad(set_to_none=True)
                prepared = self._prepare_batch(batch)

                with torch.cuda.amp.autocast(enabled=self.args.use_amp):
                    outputs = self._call_model(prepared, training=True)
                    prediction, target = self._prediction_and_target(outputs, prepared)
                    loss = self._masked_loss(
                        criterion, prediction, target, prepared.get("target_mask")
                    )

                if loss is None:
                    continue

                scaler.scale(loss).backward()
                scaler.step(model_optim)
                scaler.update()
                train_loss.append(loss.item())

                if self.args.lradj == "TST":
                    adjust_learning_rate(
                        model_optim, scheduler, epoch + 1, self.args, printout=False
                    )
                    scheduler.step()

                if (i + 1) % 100 == 0:
                    print(f"iters: {i + 1}, epoch: {epoch + 1} | loss: {loss.item():.7f}")

            epoch_time = time.perf_counter() - epoch_start
            epoch_times.append(epoch_time)
            train_loss_value = float(np.mean(train_loss))
            vali_loss = self.vali(vali_loader, criterion)
            current_lr = float(model_optim.param_groups[0]["lr"])

            record = {
                "epoch": epoch + 1,
                "train_loss": train_loss_value,
                "val_loss": vali_loss,
                "learning_rate": current_lr,
                "epoch_time_sec": epoch_time,
            }
            history.append(record)
            self._save_json("training_history.json", history)

            print(
                f"Epoch: {epoch + 1}, Steps: {train_steps} | "
                f"Train Loss: {train_loss_value:.7f} "
                f"Val Loss: {vali_loss:.7f} Time: {epoch_time:.2f}s"
            )

            early_stopping(
                vali_loss,
                self.model,
                optimizer=model_optim,
                scheduler=scheduler,
                epoch=epoch + 1,
                config=namespace_to_config(self.args),
            )
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != "TST":
                adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)
            else:
                print(f"Updating learning rate to {scheduler.get_last_lr()[0]}")

        total_train_time = time.perf_counter() - train_start
        self.checkpoints.save_last(
            self.model,
            optimizer=model_optim,
            scheduler=scheduler,
            epoch=history[-1]["epoch"] if history else 0,
            val_loss=history[-1]["val_loss"] if history else None,
            config=namespace_to_config(self.args),
        )
        self.checkpoints.load_best(self.model, self.device)

        summary = {
            "total_training_time_sec": total_train_time,
            "average_epoch_time_sec": float(np.mean(epoch_times)) if epoch_times else None,
            "epochs_completed": len(history),
            "best_val_loss": early_stopping.val_loss_min,
            "best_checkpoint": best_path,
            "last_checkpoint": last_path,
            "data_api": train_info.get("api_version"),
            "target_name": train_info.get("target_name"),
            "output_dim": train_info.get("output_dim"),
        }
        self._save_json("training_summary.json", summary)

        print("-" * 80)
        print(f"Training completed in {total_train_time:.2f}s")
        if epoch_times:
            print(f"Average epoch time: {np.mean(epoch_times):.2f}s")
        print(f"Best checkpoint: {best_path}")
        print(f"Last checkpoint: {last_path}")
        print("-" * 80)
        return self.model

    def test(self, load_best=False):
        _, test_loader, test_info = self._get_data(flag="test")
        self._ensure_model(test_info)

        if load_best:
            print(f"Loading best checkpoint: {self.checkpoints.best_path}")
            self.checkpoints.load_best(self.model, self.device)

        preds_scaled = []
        trues_scaled = []
        target_masks = []
        inputx = []

        profiler = ModelProfiler(
            self.model,
            self.device,
            use_gpu=self.args.use_gpu,
            warmup_batches=self.args.inference_warmup_batches,
        )
        profiler.reset()
        first_input_shape = None

        self.model.eval()
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                # End-to-end test timing includes batch preparation / host->device
                # transfer plus model forward. DataLoader waiting time is not included.
                e2e_start = profiler.start_timer()

                prepared = self._prepare_batch(batch)
                if first_input_shape is None:
                    first_input_shape = tuple(prepared["x"].shape[1:])

                forward_start = profiler.start_timer()
                with torch.cuda.amp.autocast(enabled=self.args.use_amp):
                    outputs = self._call_model(prepared, training=False)
                    prediction, target = self._prediction_and_target(outputs, prepared)
                profiler.stop_forward(
                    forward_start,
                    batch_size=prepared["x"].shape[0],
                    batch_index=i,
                )

                profiler.synchronize()
                e2e_elapsed = time.perf_counter() - e2e_start
                profiler.add_end_to_end(
                    e2e_elapsed,
                    batch_size=prepared["x"].shape[0],
                    batch_index=i,
                )

                pred_np = prediction.detach().cpu().numpy()
                true_np = target.detach().cpu().numpy()
                x_np = prepared["x"].detach().cpu().numpy()
                past_target_np = prepared["past_target"].detach().cpu().numpy()

                preds_scaled.append(pred_np)
                trues_scaled.append(true_np)

                batch_mask = prepared.get("target_mask")
                if batch_mask is None:
                    batch_mask_np = np.ones_like(true_np, dtype=bool)
                else:
                    batch_mask_np = batch_mask.detach().cpu().numpy().astype(bool)
                target_masks.append(batch_mask_np)
                inputx.append(x_np)

                if i < self.args.max_visualizations:
                    plot_pred, plot_true, plot_past = self._to_metric_scale(
                        pred_np[:1], true_np[:1], past_target_np[:1], test_info
                    )
                    gt = np.concatenate(
                        [plot_past[0, :, 0], plot_true[0, :, 0]], axis=0
                    )
                    pd = np.concatenate(
                        [plot_past[0, :, 0], plot_pred[0, :, 0]], axis=0
                    )
                    visual(gt, pd, os.path.join(self.figures_dir, f"sample_{i:04d}.pdf"))

        if not preds_scaled:
            raise RuntimeError("Test DataLoader is empty.")

        preds_scaled = np.concatenate(preds_scaled, axis=0)
        trues_scaled = np.concatenate(trues_scaled, axis=0)
        target_masks = np.concatenate(target_masks, axis=0)
        inputx = np.concatenate(inputx, axis=0)

        preds_eval, trues_eval, _ = self._to_metric_scale(
            preds_scaled, trues_scaled, None, test_info
        )

        capacity = getattr(self.args, "target_capacity", None)
        evaluator = ForecastEvaluator(
            self.metrics_dir,
            mape_threshold=self.args.mape_threshold,
            capacity=capacity,
        )
        metrics = evaluator.evaluate(
            preds_eval,
            trues_eval,
            valid_mask=target_masks,
        )
        horizon_rows = evaluator.horizon_metrics(
            preds_eval,
            trues_eval,
            valid_mask=target_masks,
        )

        efficiency = profiler.summary()
        result = {
            **metrics,
            **efficiency,
            "metric_scale": self._resolved_metric_scale(test_info),
            "target_name": test_info.get("target_name"),
            "data_api": test_info.get("api_version"),
            "prediction_shape": list(preds_eval.shape),
            "forecast_horizon": int(preds_eval.shape[1]),
        }

        # Optional MACs/parameter complexity for direct-input models only.
        if self.args.test_flop and first_input_shape is not None:
            complexity = test_params_flop(self.model, first_input_shape)
            if complexity is not None:
                result["macs"] = complexity[0]
                result["complexity_parameters"] = complexity[1]

        evaluator.save(result, horizon_rows, filename="test_metrics.json")

        np.save(os.path.join(self.predictions_dir, "pred_scaled.npy"), preds_scaled)
        np.save(os.path.join(self.predictions_dir, "true_scaled.npy"), trues_scaled)
        np.save(os.path.join(self.predictions_dir, "pred.npy"), preds_eval)
        np.save(os.path.join(self.predictions_dir, "true.npy"), trues_eval)
        np.save(os.path.join(self.predictions_dir, "target_mask.npy"), target_masks)
        np.save(os.path.join(self.predictions_dir, "input.npy"), inputx)

        summary_json, summary_csv = save_run_summary(
            self.args,
            self.run_dir,
            result,
        )
        result["run_summary_json"] = summary_json
        result["global_summary_csv"] = summary_csv

        self._print_test_results(result)
        return result

    def predict(self, load_best=False):
        # Legacy predict is kept for compatibility. V2 prediction-only windows will
        # be finalized together with the real power datasets because future known
        # covariates/NWP affect that protocol.
        _, pred_loader, info = self._get_data(flag="pred")
        self._ensure_model(info)
        if load_best:
            self.checkpoints.load_best(self.model, self.device)

        preds = []
        self.model.eval()
        with torch.no_grad():
            for batch in pred_loader:
                prepared = self._prepare_batch(batch)
                output = self._call_model(prepared, training=False)
                preds.append(output["pred"].detach().cpu().numpy())
        preds = np.concatenate(preds, axis=0)
        np.save(os.path.join(self.predictions_dir, "real_prediction.npy"), preds)
        return preds

    def _to_metric_scale(self, pred, true, past_target, data_info):
        use_original = (
            data_info.get("api_version") == "power_v2"
            and self.args.metric_scale == "original"
        )
        if not use_original:
            return pred, true, past_target

        pred_out = self.data_module.inverse_target(pred)
        true_out = self.data_module.inverse_target(true)
        past_out = (
            self.data_module.inverse_target(past_target)
            if past_target is not None else None
        )
        return pred_out, true_out, past_out

    def _resolved_metric_scale(self, data_info):
        if data_info.get("api_version") == "power_v2":
            return self.args.metric_scale
        return "legacy_normalized"

    def _validate_data_info(self, left, right):
        keys = ["api_version", "num_features", "target_name", "target_index"]
        for key in keys:
            if left.get(key) != right.get(key):
                raise RuntimeError(
                    f"Train/validation data schema mismatch for '{key}': "
                    f"{left.get(key)} != {right.get(key)}"
                )

    def _save_json(self, filename, payload):
        path = os.path.join(self.metrics_dir, filename)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False, allow_nan=True)

    @staticmethod
    def _fmt(value, digits=6):
        if value is None:
            return "N/A"
        try:
            if np.isnan(value):
                return "NaN"
        except TypeError:
            pass
        return f"{value:.{digits}f}"

    def _print_test_results(self, result):
        print("=" * 78)
        print("Test Results")
        print("-" * 78)
        print(f"Target       : {result.get('target_name')}")
        print(f"Scale        : {result.get('metric_scale')}")
        print("-" * 78)
        print("Core forecasting metrics")
        print(f"MAE          : {self._fmt(result['MAE'])}")
        print(f"MSE          : {self._fmt(result['MSE'])}")
        print(f"RMSE         : {self._fmt(result['RMSE'])}")
        print(f"MAPE         : {self._fmt(result['MAPE'] * 100)} %")
        print(f"WAPE         : {self._fmt(result['WAPE'] * 100)} %")
        if "valid_target_ratio" in result:
            print(
                f"Valid points : {result['valid_target_points']} / "
                f"{result['total_target_points']} "
                f"({result['valid_target_ratio'] * 100:.2f} %)"
            )
        print("-" * 78)
        print("Efficiency")
        print(f"Params       : {result['total_parameters'] / 1e6:.3f} M")
        print(f"Trainable    : {result['trainable_parameters'] / 1e6:.3f} M")
        print(f"Model size   : {result['model_size_mb']:.3f} MB")
        if result.get("forward_latency_ms_per_sample") is not None:
            print(
                f"Forward      : "
                f"{result['forward_latency_ms_per_sample']:.4f} ms/sample"
            )
        if result.get("forward_throughput_samples_per_sec") is not None:
            print(
                f"Throughput   : "
                f"{result['forward_throughput_samples_per_sec']:.2f} samples/s"
            )
        if result.get("end_to_end_latency_ms_per_sample") is not None:
            print(
                f"End-to-end   : "
                f"{result['end_to_end_latency_ms_per_sample']:.4f} ms/sample"
            )
        if result.get("peak_gpu_memory_mb") is not None:
            print(f"Peak GPU     : {result['peak_gpu_memory_mb']:.2f} MB")
        print("-" * 78)
        print(f"Detailed metrics : {os.path.join(self.metrics_dir, 'test_metrics.json')}")
        print(f"Horizon metrics  : {os.path.join(self.metrics_dir, 'horizon_metrics.csv')}")
        if result.get("global_summary_csv"):
            print(f"Run summary      : {result['global_summary_csv']}")
        print("=" * 78)


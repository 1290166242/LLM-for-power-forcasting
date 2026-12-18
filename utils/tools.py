import os

import numpy as np
import torch
import matplotlib.pyplot as plt

plt.switch_backend("agg")


def adjust_learning_rate(optimizer, scheduler, epoch, args, printout=True):
    if args.lradj == "type1":
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == "type2":
        lr_adjust = {
            2: 5e-5,
            4: 1e-5,
            6: 5e-6,
            8: 1e-6,
            10: 5e-7,
            15: 1e-7,
            20: 5e-8,
        }
    elif args.lradj == "type3":
        lr_adjust = {
            epoch: args.learning_rate
            if epoch < 3
            else args.learning_rate * (0.9 ** ((epoch - 3) // 1))
        }
    elif args.lradj == "constant":
        lr_adjust = {epoch: args.learning_rate}
    elif args.lradj == "sigmoid":
        k = 0.5
        s = 10
        w = 10
        lr_adjust = {
            epoch: args.learning_rate / (1 + np.exp(-k * (epoch - w)))
            - args.learning_rate / (1 + np.exp(-k / s * (epoch - w * s)))
        }
    elif args.lradj == "3":
        lr_adjust = {epoch: args.learning_rate if epoch < 10 else args.learning_rate * 0.1}
    elif args.lradj == "4":
        lr_adjust = {epoch: args.learning_rate if epoch < 15 else args.learning_rate * 0.1}
    elif args.lradj == "5":
        lr_adjust = {epoch: args.learning_rate if epoch < 25 else args.learning_rate * 0.1}
    elif args.lradj == "6":
        lr_adjust = {epoch: args.learning_rate if epoch < 5 else args.learning_rate * 0.1}
    elif args.lradj == "TST":
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}
    else:
        raise ValueError(f"Unknown learning-rate schedule: {args.lradj}")

    if epoch in lr_adjust:
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        if printout:
            print(f"Updating learning rate to {lr}")


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def save_checkpoint(path, model, optimizer=None, scheduler=None, epoch=None,
                    val_loss=None, config=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "epoch": epoch,
        "val_loss": val_loss,
        "model_state_dict": unwrap_model(model).state_dict(),
        "config": config,
    }
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(state, path)


def load_checkpoint(path, model, device, optimizer=None, scheduler=None, strict=True):
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    unwrap_model(model).load_state_dict(state_dict, strict=strict)
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0.0, checkpoint_path=None):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.checkpoint_path = checkpoint_path

    def __call__(self, val_loss, model, optimizer=None, scheduler=None,
                 epoch=None, config=None):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self._save(val_loss, model, optimizer, scheduler, epoch, config)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self._save(val_loss, model, optimizer, scheduler, epoch, config)
            self.counter = 0

    def _save(self, val_loss, model, optimizer, scheduler, epoch, config):
        if self.checkpoint_path is None:
            raise ValueError("EarlyStopping requires checkpoint_path.")
        if self.verbose:
            print(
                f"Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). "
                "Saving best model ..."
            )
        save_checkpoint(
            self.checkpoint_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            val_loss=float(val_loss),
            config=config,
        )
        self.val_loss_min = float(val_loss)


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def estimate_model_size_mb(model):
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_bytes + buffer_bytes) / (1024 ** 2)


def visual(true, preds=None, name="./pic/test.pdf"):
    os.makedirs(os.path.dirname(name), exist_ok=True)
    plt.figure()
    plt.plot(true, label="GroundTruth", linewidth=2)
    if preds is not None:
        plt.plot(preds, label="Prediction", linewidth=2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(name, bbox_inches="tight")
    plt.close()


def test_params_flop(model, x_shape):
    """Optional MACs estimate for models that can be called with one Tensor.

    Step-3 models are wrapped by an Adapter. ptflops cannot profile a dictionary
    input directly, so for the standard direct adapter we profile the backbone.
    Encoder-decoder / multimodal adapters are skipped rather than crashing.
    """
    try:
        from ptflops import get_model_complexity_info
    except ImportError:
        print("ptflops is not installed; skipping MACs/FLOPs calculation.")
        return None

    base_model = unwrap_model(model)
    adapter_name = getattr(base_model, "adapter_name", None)

    if hasattr(base_model, "backbone"):
        if adapter_name != "direct":
            print(
                f"MACs profiling skipped for adapter='{adapter_name}'. "
                "Use a model-specific profiler if complexity numbers are required."
            )
            return None
        profile_model = base_model.backbone
    else:
        profile_model = base_model

    total, trainable = count_parameters(model)
    print(f"INFO: Total parameter count: {total / 1e6:.2f}M")
    print(f"INFO: Trainable parameter count: {trainable / 1e6:.2f}M")

    try:
        macs, params = get_model_complexity_info(
            profile_model,
            x_shape,
            as_strings=True,
            print_per_layer_stat=False,
        )
    except Exception as exc:
        print(f"MACs/FLOPs profiling failed and was skipped: {exc}")
        return None

    print(f"Computational complexity: {macs}")
    print(f"Number of parameters: {params}")
    return macs, params


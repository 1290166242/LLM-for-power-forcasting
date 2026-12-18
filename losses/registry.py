import math

import torch
import torch.nn as nn
import torch.nn.functional as F


LOSS_REGISTRY = {}


def register_loss(name):
    def decorator(cls):
        key = str(name).lower()
        if key in LOSS_REGISTRY:
            raise KeyError(f"Loss '{key}' is already registered.")
        LOSS_REGISTRY[key] = cls
        return cls
    return decorator


def list_losses():
    return sorted(LOSS_REGISTRY)


class MaskAwareLoss(nn.Module):
    def elementwise(self, prediction, target):
        raise NotImplementedError

    def forward(self, prediction, target, valid_mask=None):
        loss = self.elementwise(prediction, target)
        finite = torch.isfinite(prediction) & torch.isfinite(target) & torch.isfinite(loss)
        if valid_mask is not None:
            finite = finite & valid_mask.bool()
        if not torch.any(finite):
            return None
        return loss[finite].mean()


@register_loss("mse")
class MSELoss(MaskAwareLoss):
    def elementwise(self, prediction, target):
        return (prediction - target) ** 2


@register_loss("mae")
class MAELoss(MaskAwareLoss):
    def elementwise(self, prediction, target):
        return torch.abs(prediction - target)


@register_loss("huber")
class HuberLoss(MaskAwareLoss):
    def __init__(self, delta=1.0):
        super().__init__()
        self.delta = float(delta)

    def elementwise(self, prediction, target):
        return F.huber_loss(prediction, target, reduction="none", delta=self.delta)


@register_loss("smoothl1")
class SmoothL1Loss(MaskAwareLoss):
    def __init__(self, beta=1.0):
        super().__init__()
        self.beta = float(beta)

    def elementwise(self, prediction, target):
        return F.smooth_l1_loss(prediction, target, reduction="none", beta=self.beta)


@register_loss("logcosh")
class LogCoshLoss(MaskAwareLoss):
    def elementwise(self, prediction, target):
        x = prediction - target
        return x + F.softplus(-2.0 * x) - math.log(2.0)


@register_loss("mse_mae")
class MSEMAELoss(MaskAwareLoss):
    def __init__(self, alpha=0.5):
        super().__init__()
        self.alpha = float(alpha)
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("loss_alpha must be in [0, 1].")

    def elementwise(self, prediction, target):
        error = prediction - target
        return self.alpha * error.pow(2) + (1.0 - self.alpha) * error.abs()


def build_loss(args):
    name = str(args.loss).lower()
    if name not in LOSS_REGISTRY:
        raise KeyError(f"Unknown loss '{args.loss}'. Available: {list_losses()}")
    cls = LOSS_REGISTRY[name]
    if name == "huber":
        return cls(delta=args.huber_delta)
    if name == "smoothl1":
        return cls(beta=args.huber_delta)
    if name == "mse_mae":
        return cls(alpha=args.loss_alpha)
    return cls()

import os

from utils.tools import load_checkpoint, save_checkpoint


class CheckpointManager:
    """Own all checkpoint paths for one run."""

    def __init__(self, checkpoint_dir):
        self.checkpoint_dir = os.path.abspath(checkpoint_dir)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.best_path = os.path.join(self.checkpoint_dir, "best.pt")
        self.last_path = os.path.join(self.checkpoint_dir, "last.pt")

    def save_last(self, model, optimizer=None, scheduler=None, epoch=None,
                  val_loss=None, config=None):
        save_checkpoint(
            self.last_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            val_loss=val_loss,
            config=config,
        )
        return self.last_path

    def load_best(self, model, device, optimizer=None, scheduler=None, strict=True):
        if not os.path.exists(self.best_path):
            raise FileNotFoundError(f"Best checkpoint not found: {self.best_path}")
        return load_checkpoint(
            self.best_path,
            model,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
            strict=strict,
        )

    def load_last(self, model, device, optimizer=None, scheduler=None, strict=True):
        if not os.path.exists(self.last_path):
            raise FileNotFoundError(f"Last checkpoint not found: {self.last_path}")
        return load_checkpoint(
            self.last_path,
            model,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
            strict=strict,
        )

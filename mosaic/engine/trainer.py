"""Training loop.

Deliberately a plain loop rather than Lightning/Accelerate: the team needs to be
able to read every line of what produces their thesis numbers, and the failure
modes of a framework's implicit behaviour are much harder to debug than 300
lines of explicit code.

Includes the things that actually cost a research project time when missing:
resume-from-checkpoint, a CSV history that survives a crashed notebook, gradient
clipping on by default (transformer decoders spike early), AMP, and a
deterministic validation split.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mosaic.engine.checkpoint import load_checkpoint, save_checkpoint
from mosaic.engine.evaluator import Evaluator, evaluate_model
from mosaic.losses.completion import CompletionLoss, build_loss
from mosaic.utils.logging import get_logger

logger = get_logger("engine.trainer")

__all__ = ["Trainer", "build_optimizer", "build_scheduler", "resolve_device"]


def resolve_device(device: Union[str, torch.device, None] = "auto") -> torch.device:
    """Resolve ``'auto'`` to CUDA when available, else CPU."""
    if isinstance(device, torch.device):
        return device
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def build_optimizer(model: nn.Module, cfg: Optional[Mapping] = None) -> torch.optim.Optimizer:
    """Build an optimizer, excluding norms and biases from weight decay.

    Applying weight decay to LayerNorm gains and biases measurably hurts
    transformer training; every modern ViT recipe splits these groups and it is
    a one-line win we should not leave on the table.
    """
    cfg = dict(cfg or {})
    name = str(cfg.pop("name", "adamw")).lower()
    lr = float(cfg.pop("lr", 1e-4))
    weight_decay = float(cfg.pop("weight_decay", 0.05))

    decay, no_decay = [], []
    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or param_name.endswith(".bias") or "gamma" in param_name:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, **cfg)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr, **cfg)
    if name == "sgd":
        cfg.setdefault("momentum", 0.9)
        return torch.optim.SGD(groups, lr=lr, **cfg)
    raise ValueError(f"Unknown optimizer '{name}' (adamw|adam|sgd)")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: Optional[Mapping] = None,
    steps_per_epoch: int = 1,
    epochs: int = 1,
):
    """Build an LR scheduler that steps once per *epoch*."""
    cfg = dict(cfg or {})
    name = str(cfg.pop("name", "cosine")).lower()
    if name in ("none", "constant"):
        return None

    warmup_epochs = int(cfg.pop("warmup_epochs", 0))
    min_lr_ratio = float(cfg.pop("min_lr_ratio", 0.01))

    if name == "cosine":
        def lr_lambda(epoch: int) -> float:
            if warmup_epochs > 0 and epoch < warmup_epochs:
                # Linear warmup; +1 so epoch 0 is not a zero-LR dead epoch.
                return (epoch + 1) / (warmup_epochs + 1)
            progress = (epoch - warmup_epochs) / max(epochs - warmup_epochs, 1)
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=int(cfg.pop("step_size", 30)), gamma=float(cfg.pop("gamma", 0.5))
        )
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=float(cfg.pop("factor", 0.5)),
            patience=int(cfg.pop("patience", 5)),
        )
    raise ValueError(f"Unknown scheduler '{name}' (cosine|step|plateau|none)")


class Trainer:
    """Trains a completion model and records everything the thesis needs."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        loss_fn: Optional[CompletionLoss] = None,
        config: Optional[Mapping] = None,
        output_dir: Union[str, Path] = "runs/default",
        device: Union[str, torch.device] = "auto",
        epochs: int = 100,
        optimizer: Optional[Mapping] = None,
        scheduler: Optional[Mapping] = None,
        grad_clip: float = 1.0,
        amp: bool = False,
        log_interval: int = 10,
        val_interval: int = 1,
        save_interval: int = 0,
        early_stopping_patience: int = 0,
        monitor: str = "cd_l1_x1000",
        monitor_mode: str = "min",
        use_images: bool = True,
        wandb_config: Optional[Mapping] = None,
        evaluator: Optional[Evaluator] = None,
        max_steps_per_epoch: Optional[int] = None,
    ) -> None:
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn or build_loss()
        self.config = config or {}

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.epochs = int(epochs)
        self.optimizer = build_optimizer(self.model, optimizer)
        self.scheduler = build_scheduler(
            self.optimizer, scheduler, len(train_loader), self.epochs
        )
        self.grad_clip = float(grad_clip)
        # AMP only helps on CUDA; enabling it on CPU is slower, not faster.
        self.amp = bool(amp) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)

        self.log_interval = int(log_interval)
        self.val_interval = max(1, int(val_interval))
        self.save_interval = int(save_interval)
        self.early_stopping_patience = int(early_stopping_patience)
        self.monitor = monitor
        if monitor_mode not in ("min", "max"):
            raise ValueError("monitor_mode must be 'min' or 'max'")
        self.monitor_mode = monitor_mode
        self.use_images = bool(use_images)
        self.evaluator = evaluator or Evaluator()
        self.max_steps_per_epoch = max_steps_per_epoch

        self.epoch = 0
        self.global_step = 0
        self.best_metric = math.inf if monitor_mode == "min" else -math.inf
        self.history: List[Dict[str, Any]] = []
        self._epochs_without_improvement = 0

        self._wandb = self._init_wandb(wandb_config)

    # ------------------------------------------------------------------
    def _init_wandb(self, wandb_config: Optional[Mapping]):
        if not wandb_config or not wandb_config.get("enabled", False):
            return None
        try:
            import wandb
        except ImportError:  # pragma: no cover - optional dep
            logger.warning("wandb requested but not installed; skipping.")
            return None
        wandb.init(
            project=wandb_config.get("project", "mosaic"),
            entity=wandb_config.get("entity"),
            name=wandb_config.get("run_name") or self.output_dir.name,
            config=dict(self.config) if self.config else None,
            tags=list(wandb_config.get("tags", [])),
            mode=wandb_config.get("mode", "online"),
        )
        return wandb

    # ------------------------------------------------------------------
    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        totals: Dict[str, float] = {}
        n_batches = 0
        start = time.time()

        for step, batch in enumerate(self.train_loader):
            if self.max_steps_per_epoch is not None and step >= self.max_steps_per_epoch:
                break

            partial = batch["partial"].to(self.device, non_blocking=True)
            complete = batch["complete"].to(self.device, non_blocking=True)
            images = batch.get("images")
            images = (
                images.to(self.device, non_blocking=True)
                if images is not None and self.use_images
                else None
            )

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.amp):
                outputs = self.model(partial, images=images, target=complete)
                loss, logs = self.loss_fn(outputs, complete)

            if not torch.isfinite(loss):
                # Skip rather than crash: one bad batch should not end a run
                # that has been going for six hours.
                logger.warning(
                    "Non-finite loss at step %d (epoch %d); skipping batch.",
                    self.global_step,
                    self.epoch,
                )
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip
                )
                logs["grad_norm"] = float(grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            self.global_step += 1
            n_batches += 1
            for key, value in logs.items():
                totals[key] = totals.get(key, 0.0) + value

            if self.log_interval and step % self.log_interval == 0:
                logger.info(
                    "epoch %d | step %d/%d | %s",
                    self.epoch,
                    step,
                    len(self.train_loader),
                    " | ".join(f"{k}={v:.4f}" for k, v in logs.items()),
                )
                if self._wandb:
                    self._wandb.log(
                        {f"train/{k}": v for k, v in logs.items()},
                        step=self.global_step,
                    )

        if n_batches == 0:
            raise RuntimeError(
                "Training epoch processed zero batches. Check that the dataset "
                "is non-empty and that drop_last is not discarding everything."
            )

        averaged = {key: value / n_batches for key, value in totals.items()}
        averaged["epoch_time_s"] = time.time() - start
        averaged["lr"] = self.optimizer.param_groups[0]["lr"]
        return averaged

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        if self.val_loader is None:
            return {}
        return evaluate_model(
            self.model,
            self.val_loader,
            device=self.device,
            evaluator=self.evaluator,
            use_images=self.use_images,
        )

    # ------------------------------------------------------------------
    def fit(self, resume_from: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """Run the full training loop. Returns the run summary."""
        if resume_from:
            payload = load_checkpoint(
                resume_from,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler if self.amp else None,
                map_location=self.device,
            )
            self.epoch = int(payload.get("epoch", 0)) + 1
            self.global_step = int(payload.get("global_step", 0))
            if payload.get("best_metric") is not None:
                self.best_metric = float(payload["best_metric"])

        logger.info(
            "Training on %s for %d epochs (%d train batches, %s val batches)",
            self.device,
            self.epochs,
            len(self.train_loader),
            len(self.val_loader) if self.val_loader else 0,
        )

        start_epoch = self.epoch
        for epoch in range(start_epoch, self.epochs):
            self.epoch = epoch
            train_metrics = self.train_epoch()

            val_metrics: Dict[str, float] = {}
            if self.val_loader is not None and epoch % self.val_interval == 0:
                val_metrics = self.validate()

            if self.scheduler is not None:
                if isinstance(
                    self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    if self.monitor in val_metrics:
                        self.scheduler.step(val_metrics[self.monitor])
                else:
                    self.scheduler.step()

            record = {
                "epoch": epoch,
                "global_step": self.global_step,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{
                    f"val_{k}": v
                    for k, v in val_metrics.items()
                    if not isinstance(v, dict)
                },
            }
            self.history.append(record)
            self._write_history()

            logger.info(
                "epoch %d done | train_total=%.4f | %s",
                epoch,
                train_metrics.get("total", float("nan")),
                " | ".join(
                    f"val_{k}={v:.4f}"
                    for k, v in val_metrics.items()
                    if not isinstance(v, dict)
                )
                or "no validation",
            )
            if self._wandb:
                self._wandb.log(record, step=self.global_step)

            improved = self._update_best(val_metrics, train_metrics)
            self._save_checkpoints(epoch, improved)

            if (
                self.early_stopping_patience > 0
                and self._epochs_without_improvement >= self.early_stopping_patience
            ):
                logger.info(
                    "Early stopping at epoch %d: no improvement in %s for %d epochs.",
                    epoch,
                    self.monitor,
                    self._epochs_without_improvement,
                )
                break

        summary = {
            "best_metric": self.best_metric,
            "monitor": self.monitor,
            "epochs_run": self.epoch + 1,
            "global_step": self.global_step,
            "output_dir": str(self.output_dir),
            "history": self.history,
        }
        with open(self.output_dir / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, default=str)
        if self._wandb:
            self._wandb.finish()
        return summary

    # ------------------------------------------------------------------
    def _update_best(
        self, val_metrics: Mapping[str, Any], train_metrics: Mapping[str, Any]
    ) -> bool:
        # Fall back to the training loss when there is no validation set, so
        # "best.pt" always means something.
        source = val_metrics if self.monitor in val_metrics else train_metrics
        key = self.monitor if self.monitor in source else "total"
        if key not in source:
            return False

        value = float(source[key])
        better = (
            value < self.best_metric
            if self.monitor_mode == "min"
            else value > self.best_metric
        )
        if better:
            self.best_metric = value
            self._epochs_without_improvement = 0
        else:
            self._epochs_without_improvement += 1
        return better

    def _save_checkpoints(self, epoch: int, improved: bool) -> None:
        common = dict(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler if self.amp else None,
            epoch=epoch,
            global_step=self.global_step,
            best_metric=self.best_metric,
            config=self.config,
        )
        save_checkpoint(self.checkpoint_dir / "last.pt", **common)
        if improved:
            save_checkpoint(self.checkpoint_dir / "best.pt", **common)
            logger.info(
                "New best %s = %.4f (epoch %d)", self.monitor, self.best_metric, epoch
            )
        if self.save_interval and (epoch + 1) % self.save_interval == 0:
            save_checkpoint(self.checkpoint_dir / f"epoch_{epoch:04d}.pt", **common)

    def _write_history(self) -> None:
        """Rewrite history.csv every epoch.

        Rewriting rather than appending keeps the columns consistent when a
        later epoch introduces a new metric key, and the file is tiny.
        """
        if not self.history:
            return
        columns: List[str] = []
        for record in self.history:
            for key in record:
                if key not in columns:
                    columns.append(key)
        with open(self.output_dir / "history.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.history)

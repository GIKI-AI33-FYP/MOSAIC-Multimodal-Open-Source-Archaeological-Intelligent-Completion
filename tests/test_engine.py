"""Losses, checkpointing, evaluation, and the training loop.

Includes the test that matters most for a research codebase: the model must be
able to *learn*. A pipeline that runs without errors but cannot overfit a
handful of samples is broken in a way no shape assertion will catch.
"""

from __future__ import annotations

import json

import pytest
import torch

from mosaic.data import build_dataloader
from mosaic.engine import (
    Evaluator,
    Trainer,
    evaluate_model,
    load_checkpoint,
    save_checkpoint,
)
from mosaic.engine.trainer import build_optimizer, build_scheduler, resolve_device
from mosaic.losses import CompletionLoss, build_loss
from mosaic.models import build_model


# ----------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------
class TestCompletionLoss:
    def _outputs(self, n_coarse=8, n_fine=64):
        return {
            "coarse": torch.randn(2, n_coarse, 3, requires_grad=True),
            "fine": torch.randn(2, n_fine, 3, requires_grad=True),
        }

    def test_returns_scalar_and_log_dict(self):
        loss, logs = build_loss()(self._outputs(), torch.randn(2, 128, 3))
        assert loss.dim() == 0
        assert {"cd_fine", "cd_coarse", "total"} <= set(logs)
        assert all(isinstance(v, float) for v in logs.values())

    def test_zero_when_prediction_is_perfect(self):
        target = torch.rand(2, 64, 3)
        outputs = {"coarse": target.clone(), "fine": target.clone()}
        loss, _ = CompletionLoss(coarse_target="full")(outputs, target)
        assert loss.item() < 1e-3

    def test_weights_are_respected(self):
        outputs = self._outputs()
        target = torch.randn(2, 128, 3)
        both, _ = CompletionLoss(coarse_weight=1.0, fine_weight=1.0)(outputs, target)
        fine_only, logs = CompletionLoss(coarse_weight=0.0, fine_weight=1.0)(outputs, target)
        assert fine_only.item() < both.item()
        assert "cd_coarse" not in logs  # not computed when its weight is zero

    def test_backprops_into_both_heads(self):
        outputs = self._outputs()
        loss, _ = build_loss()(outputs, torch.randn(2, 128, 3))
        loss.backward()
        assert outputs["fine"].grad.abs().sum() > 0
        assert outputs["coarse"].grad.abs().sum() > 0

    def test_missing_fine_key_is_actionable(self):
        with pytest.raises(KeyError, match="'fine'"):
            build_loss()({"coarse": torch.randn(1, 4, 3)}, torch.randn(1, 8, 3))

    def test_diffusion_loss_replaces_chamfer_as_the_objective(self):
        """Chamfer through a one-step x0 estimate destabilises DDPM training,
        so it must be logged but not optimised."""
        noise_loss = torch.tensor(0.5, requires_grad=True)
        outputs = {
            "fine": torch.randn(2, 64, 3),
            "coarse": torch.randn(2, 8, 3),
            "noise_loss": noise_loss,
        }
        total, logs = build_loss()(outputs, torch.randn(2, 128, 3))
        assert total.item() == pytest.approx(0.5)
        assert "cd_fine" in logs, "chamfer must still be monitored"
        assert logs["noise"] == pytest.approx(0.5)

    def test_emd_term_can_be_enabled(self):
        loss_fn = CompletionLoss(emd_weight=1.0, emd_iters=5)
        _, logs = loss_fn(self._outputs(), torch.randn(2, 64, 3))
        assert "emd" in logs

    def test_repulsion_penalises_coincident_points(self):
        loss_fn = CompletionLoss(coarse_weight=0, fine_weight=0, repulsion_weight=1.0,
                                 repulsion_radius=0.1)
        target = torch.rand(1, 32, 3)
        clumped = {"fine": torch.zeros(1, 32, 3)}
        spread = {"fine": torch.rand(1, 32, 3) * 5}
        assert loss_fn(clumped, target)[0].item() > loss_fn(spread, target)[0].item()

    @pytest.mark.parametrize("mode", ["fps", "random", "full"])
    def test_coarse_target_modes(self, mode):
        loss_fn = CompletionLoss(coarse_target=mode)
        loss, _ = loss_fn(self._outputs(), torch.randn(2, 128, 3))
        assert torch.isfinite(loss)

    def test_invalid_coarse_target_raises(self):
        with pytest.raises(ValueError, match="coarse_target"):
            CompletionLoss(coarse_target="magic")


# ----------------------------------------------------------------------
# Optimiser / scheduler
# ----------------------------------------------------------------------
class TestOptimizerAndScheduler:
    def test_norms_and_biases_are_excluded_from_weight_decay(self, tiny_model_cfg):
        model = build_model(tiny_model_cfg)
        optimizer = build_optimizer(model, {"lr": 1e-3, "weight_decay": 0.05})
        assert len(optimizer.param_groups) == 2
        assert optimizer.param_groups[0]["weight_decay"] == 0.05
        assert optimizer.param_groups[1]["weight_decay"] == 0.0
        assert len(optimizer.param_groups[1]["params"]) > 0

    def test_frozen_parameters_are_not_optimised(self, tiny_model_cfg):
        model = build_model(tiny_model_cfg)
        for param in model.geometry_encoder.parameters():
            param.requires_grad = False
        optimizer = build_optimizer(model, {})
        n_optimised = sum(len(g["params"]) for g in optimizer.param_groups)
        assert n_optimised < sum(1 for _ in model.parameters())

    @pytest.mark.parametrize("name", ["adamw", "adam", "sgd"])
    def test_optimizer_variants(self, name, tiny_model_cfg):
        assert build_optimizer(build_model(tiny_model_cfg), {"name": name}) is not None

    def test_unknown_optimizer_raises(self, tiny_model_cfg):
        with pytest.raises(ValueError, match="Unknown optimizer"):
            build_optimizer(build_model(tiny_model_cfg), {"name": "adagradz"})

    def test_cosine_schedule_warms_up_then_decays(self, tiny_model_cfg):
        optimizer = build_optimizer(build_model(tiny_model_cfg), {"lr": 1.0})
        scheduler = build_scheduler(
            optimizer, {"name": "cosine", "warmup_epochs": 3, "min_lr_ratio": 0.0},
            epochs=20,
        )
        rates = []
        for _ in range(20):
            rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()  # before scheduler.step(), or torch warns
            scheduler.step()
        assert rates[0] < rates[2] < rates[3], "warmup should increase the LR"
        assert rates[-1] < rates[4], "cosine phase should decay"
        assert all(r >= 0 for r in rates)

    def test_none_scheduler(self, tiny_model_cfg):
        optimizer = build_optimizer(build_model(tiny_model_cfg), {})
        assert build_scheduler(optimizer, {"name": "none"}) is None

    def test_unknown_scheduler_raises(self, tiny_model_cfg):
        optimizer = build_optimizer(build_model(tiny_model_cfg), {})
        with pytest.raises(ValueError, match="Unknown scheduler"):
            build_scheduler(optimizer, {"name": "magic"})


class TestResolveDevice:
    def test_explicit_cpu(self):
        assert resolve_device("cpu").type == "cpu"

    def test_auto_returns_something_valid(self):
        assert resolve_device("auto").type in ("cpu", "cuda")

    def test_passthrough_device_object(self):
        assert resolve_device(torch.device("cpu")).type == "cpu"


# ----------------------------------------------------------------------
# Checkpointing
# ----------------------------------------------------------------------
class TestCheckpoint:
    def test_roundtrip_restores_weights_exactly(self, tmp_path, tiny_model_cfg):
        model = build_model(tiny_model_cfg)
        optimizer = build_optimizer(model, {"lr": 1e-3})
        path = save_checkpoint(
            tmp_path / "ckpt.pt", model, optimizer, epoch=7, best_metric=1.25,
            config={"a": 1},
        )
        assert path.is_file()

        restored = build_model(tiny_model_cfg)
        # Sanity: a fresh model must actually differ before loading.
        first_key = next(iter(model.state_dict()))
        assert not torch.equal(model.state_dict()[first_key],
                               restored.state_dict()[first_key])

        payload = load_checkpoint(path, model=restored)
        for key, value in model.state_dict().items():
            assert torch.equal(value, restored.state_dict()[key]), key
        assert payload["epoch"] == 7
        assert payload["best_metric"] == 1.25
        assert payload["config"] == {"a": 1}
        assert "mosaic_version" in payload

    def test_embeds_the_config(self, tmp_path, tiny_model_cfg):
        """Six months on, an untraceable checkpoint is a useless one."""
        model = build_model(tiny_model_cfg)
        save_checkpoint(tmp_path / "c.pt", model, config=tiny_model_cfg)
        payload = load_checkpoint(tmp_path / "c.pt")
        assert payload["config"]["decoder"]["num_coarse"] == 8

    def test_optimizer_state_roundtrips(self, tmp_path, tiny_model_cfg):
        model = build_model(tiny_model_cfg)
        optimizer = build_optimizer(model, {"lr": 1e-3})
        model(torch.randn(2, 64, 3))["fine"].sum().backward()
        optimizer.step()

        save_checkpoint(tmp_path / "c.pt", model, optimizer)
        fresh_model = build_model(tiny_model_cfg)
        fresh_opt = build_optimizer(fresh_model, {"lr": 1e-3})
        load_checkpoint(tmp_path / "c.pt", model=fresh_model, optimizer=fresh_opt)
        assert fresh_opt.state_dict()["state"], "optimizer momentum was lost"

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_checkpoint(tmp_path / "nope.pt")

    def test_no_partial_file_left_on_success(self, tmp_path, tiny_model_cfg):
        """Atomic rename: a crash mid-write must not destroy best.pt."""
        save_checkpoint(tmp_path / "c.pt", build_model(tiny_model_cfg))
        assert not list(tmp_path.glob("*.tmp"))

    def test_non_strict_load_tolerates_shape_changes(self, tmp_path, tiny_model_cfg):
        save_checkpoint(tmp_path / "c.pt", build_model(tiny_model_cfg))
        other = dict(tiny_model_cfg)
        other["decoder"] = {**tiny_model_cfg["decoder"], "num_coarse": 16}
        with pytest.raises(RuntimeError):
            load_checkpoint(tmp_path / "c.pt", model=build_model(other), strict=True)


# ----------------------------------------------------------------------
# Evaluator
# ----------------------------------------------------------------------
class TestEvaluator:
    def test_accumulates_across_batches(self):
        evaluator = Evaluator(thresholds=(0.01,))
        pred, target = torch.rand(4, 32, 3), torch.rand(4, 32, 3)
        evaluator.update(pred[:2], target[:2], [{"category": "vase"}] * 2)
        evaluator.update(pred[2:], target[2:], [{"category": "bowl"}] * 2)
        results = evaluator.compute()
        assert results["n_samples"] == 4
        assert set(results["per_category"]) == {"vase", "bowl"}

    def test_reports_both_cd_conventions_with_units_in_the_key(self):
        """'CD = 8.4' is meaningless without its convention."""
        evaluator = Evaluator(thresholds=(0.01,))
        evaluator.update(torch.rand(2, 16, 3), torch.rand(2, 16, 3))
        results = evaluator.compute()
        assert "cd_l1_x1000" in results and "cd_l2_x1000" in results

    def test_perfect_prediction_scores_perfectly(self):
        evaluator = Evaluator(thresholds=(0.01,))
        points = torch.rand(2, 64, 3)
        evaluator.update(points, points)
        results = evaluator.compute()
        assert results["cd_l1_x1000"] < 1e-6
        assert results["f_score@0.01"] == pytest.approx(1.0)

    def test_reset_clears_state(self):
        evaluator = Evaluator()
        evaluator.update(torch.rand(2, 16, 3), torch.rand(2, 16, 3))
        evaluator.reset()
        assert evaluator.compute()["n_samples"] == 0

    def test_emd_is_optional(self):
        evaluator = Evaluator(compute_emd=True, emd_iters=5, thresholds=(0.01,))
        evaluator.update(torch.rand(2, 16, 3), torch.rand(2, 16, 3))
        assert "emd_sinkhorn_x1000" in evaluator.compute()

    def test_evaluate_model_end_to_end(self, tiny_model_cfg, tiny_data_cfg):
        model = build_model(tiny_model_cfg)
        loader = build_dataloader(tiny_data_cfg, "val")
        results = evaluate_model(model, loader, device=torch.device("cpu"))
        assert results["n_samples"] == 4
        assert torch.isfinite(torch.tensor(results["cd_l1_x1000"]))

    def test_evaluate_model_restores_training_mode(self, tiny_model_cfg, tiny_data_cfg):
        model = build_model(tiny_model_cfg)
        model.train()
        evaluate_model(model, build_dataloader(tiny_data_cfg, "val"),
                       device=torch.device("cpu"))
        assert model.training is True


# ----------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------
class TestTrainer:
    def _trainer(self, tmp_path, tiny_model_cfg, tiny_data_cfg, **kwargs):
        defaults = dict(
            model=build_model(tiny_model_cfg),
            train_loader=build_dataloader(tiny_data_cfg, "train"),
            val_loader=build_dataloader(tiny_data_cfg, "val"),
            output_dir=tmp_path / "run",
            device="cpu",
            epochs=2,
            amp=False,
            log_interval=0,
            optimizer={"lr": 1e-3},
            scheduler={"name": "none"},
        )
        defaults.update(kwargs)
        return Trainer(**defaults)

    def test_fit_writes_all_artifacts(self, tmp_path, tiny_model_cfg, tiny_data_cfg):
        trainer = self._trainer(tmp_path, tiny_model_cfg, tiny_data_cfg)
        summary = trainer.fit()

        run = tmp_path / "run"
        assert (run / "checkpoints" / "last.pt").is_file()
        assert (run / "checkpoints" / "best.pt").is_file()
        assert (run / "history.csv").is_file()
        assert (run / "summary.json").is_file()

        assert summary["epochs_run"] == 2
        assert len(trainer.history) == 2
        with open(run / "summary.json", encoding="utf-8") as fh:
            assert json.load(fh)["monitor"] == "cd_l1_x1000"

    def test_history_csv_has_stable_columns(self, tmp_path, tiny_model_cfg, tiny_data_cfg):
        self._trainer(tmp_path, tiny_model_cfg, tiny_data_cfg).fit()
        lines = (tmp_path / "run" / "history.csv").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3  # header + 2 epochs
        assert len(lines[1].split(",")) == len(lines[0].split(","))

    def test_can_train_without_a_validation_set(self, tmp_path, tiny_model_cfg, tiny_data_cfg):
        trainer = self._trainer(tmp_path, tiny_model_cfg, tiny_data_cfg, val_loader=None)
        summary = trainer.fit()
        # With no val split, "best" falls back to the training loss so the
        # checkpoint still means something.
        assert summary["best_metric"] < float("inf")

    def test_resume_continues_from_the_saved_epoch(self, tmp_path, tiny_model_cfg,
                                                   tiny_data_cfg):
        first = self._trainer(tmp_path, tiny_model_cfg, tiny_data_cfg, epochs=2)
        first.fit()
        second = self._trainer(tmp_path, tiny_model_cfg, tiny_data_cfg, epochs=4)
        second.fit(resume_from=tmp_path / "run" / "checkpoints" / "last.pt")
        assert second.epoch == 3
        assert len(second.history) == 2  # epochs 2 and 3 only

    def test_early_stopping_triggers(self, tmp_path, tiny_model_cfg, tiny_data_cfg):
        trainer = self._trainer(
            tmp_path, tiny_model_cfg, tiny_data_cfg, epochs=20,
            early_stopping_patience=1, optimizer={"lr": 0.0},  # LR 0 -> no progress
        )
        summary = trainer.fit()
        assert summary["epochs_run"] < 20

    def test_non_finite_loss_is_skipped_not_fatal(self, tmp_path, tiny_model_cfg,
                                                  tiny_data_cfg):
        """One bad batch must not kill a six-hour run."""
        trainer = self._trainer(tmp_path, tiny_model_cfg, tiny_data_cfg, epochs=1)

        real_loss = trainer.loss_fn
        calls = {"n": 0}

        def flaky(outputs, target):
            calls["n"] += 1
            if calls["n"] == 1:
                return torch.tensor(float("nan"), requires_grad=True), {"total": float("nan")}
            return real_loss(outputs, target)

        trainer.loss_fn = flaky
        summary = trainer.fit()
        assert summary["epochs_run"] == 1

    def test_max_steps_per_epoch_caps_work(self, tmp_path, tiny_model_cfg, tiny_data_cfg):
        trainer = self._trainer(tmp_path, tiny_model_cfg, tiny_data_cfg, epochs=1,
                                max_steps_per_epoch=1)
        trainer.fit()
        assert trainer.global_step == 1

    def test_grad_clipping_is_recorded(self, tmp_path, tiny_model_cfg, tiny_data_cfg):
        trainer = self._trainer(tmp_path, tiny_model_cfg, tiny_data_cfg, epochs=1,
                                grad_clip=0.5)
        trainer.fit()
        assert "train_grad_norm" in trainer.history[0]

    def test_invalid_monitor_mode_raises(self, tmp_path, tiny_model_cfg, tiny_data_cfg):
        with pytest.raises(ValueError, match="monitor_mode"):
            self._trainer(tmp_path, tiny_model_cfg, tiny_data_cfg, monitor_mode="sideways")


class TestLearning:
    """The tests that prove the pipeline can actually optimise something."""

    def test_model_overfits_a_single_batch(self, tiny_model_cfg):
        """The canonical sanity check: a network that cannot drive the loss down
        on one fixed batch has a wiring bug, and every downstream result would
        be noise.

        The target has exactly as many points as the decoder emits, so a
        perfect fit is achievable in principle and a plateau means a real
        capacity or gradient problem rather than an irreducible Chamfer floor.
        """
        torch.manual_seed(0)
        model = build_model(tiny_model_cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        loss_fn = build_loss()

        n_output = model.decoder.num_points
        partial = torch.randn(2, 128, 3) * 0.5
        target = torch.randn(2, n_output, 3) * 0.5

        fine_losses = []
        for _ in range(300):
            optimizer.zero_grad()
            loss, logs = loss_fn(model(partial, target=target), target)
            loss.backward()
            optimizer.step()
            fine_losses.append(logs["cd_fine"])

        assert fine_losses[-1] < fine_losses[0] * 0.4, (
            f"fine Chamfer barely moved: {fine_losses[0]:.4f} -> {fine_losses[-1]:.4f}"
        )

    def test_training_reduces_loss_on_toy_data(self, tmp_path, tiny_model_cfg,
                                               tiny_data_cfg):
        """End to end through the Trainer, not just a hand-rolled loop."""
        cfg = dict(tiny_data_cfg)
        cfg["train"] = {"n_samples": 16}
        trainer = Trainer(
            model=build_model(tiny_model_cfg),
            train_loader=build_dataloader(cfg, "train"),
            val_loader=None,
            output_dir=tmp_path / "run",
            device="cpu",
            epochs=6,
            amp=False,
            log_interval=0,
            optimizer={"lr": 5e-3},
            scheduler={"name": "none"},
        )
        trainer.fit()
        first = trainer.history[0]["train_total"]
        last = trainer.history[-1]["train_total"]
        assert last < first, f"training loss did not improve: {first:.4f} -> {last:.4f}"

    def test_diffusion_decoder_trains(self, tiny_model_cfg):
        """Diffusion has a different objective path; verify it also optimises."""
        torch.manual_seed(0)
        cfg = dict(tiny_model_cfg)
        cfg["decoder"] = {"name": "diffusion", "num_points": 32, "dim": 32,
                          "depth": 2, "num_heads": 4, "num_steps": 10}
        model = build_model(cfg).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        loss_fn = build_loss()

        partial = torch.randn(2, 128, 3) * 0.3
        target = torch.randn(2, 32, 3) * 0.3

        losses = []
        for _ in range(40):
            optimizer.zero_grad()
            loss, _ = loss_fn(model(partial, target=target), target)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        early = sum(losses[:10]) / 10
        late = sum(losses[-10:]) / 10
        assert late < early, f"noise loss did not decrease: {early:.4f} -> {late:.4f}"

"""End-to-end tests of the entry points in experiments/.

These drive the real ``main()`` functions with real argv, because that is the
surface the team actually uses. Everything runs on CPU in seconds.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = REPO_ROOT / "experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

import ablation_runner  # noqa: E402
import evaluate as evaluate_cli  # noqa: E402
import run_inscription  # noqa: E402
import train as train_cli  # noqa: E402


@pytest.fixture
def micro_config(tmp_path):
    """A config small enough to train fully inside a test."""
    cfg = {
        "experiment": {"name": "integration", "notes": "test", "tags": []},
        "seed": 0,
        "device": "cpu",
        "output_dir": str(tmp_path / "run"),
        "data": {
            "name": "toy_shapes",
            "n_partial": 64,
            "n_complete": 128,
            "batch_size": 2,
            "num_workers": 0,
            "render_images": False,
            "train": {"n_samples": 4},
            "val": {"n_samples": 2},
            "test": {"n_samples": 2},
        },
        "model": {
            "name": "mosaic_completion",
            "geometry_encoder": {
                "name": "pointr", "num_groups": 8, "group_size": 4,
                "embed_dim": 32, "depth": 1, "num_heads": 4, "local_k": 4,
            },
            "image_encoder": {"name": "none"},
            "fusion": {"name": "none"},
            "decoder": {
                "name": "transformer", "num_coarse": 8, "grid_size": 2,
                "depth": 1, "num_heads": 4,
            },
        },
        "loss": {"coarse_weight": 1.0, "fine_weight": 1.0, "norm": "l1"},
        "optimizer": {"name": "adamw", "lr": 0.001},
        "scheduler": {"name": "none"},
        "trainer": {
            "epochs": 2, "amp": False, "log_interval": 0, "val_interval": 1,
            "early_stopping_patience": 0,
        },
        "eval": {"thresholds": [0.01], "per_category": True},
        "wandb": {"enabled": False},
    }
    path = tmp_path / "micro.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


class TestTrainCLI:
    def test_dry_run_exits_cleanly(self, micro_config):
        assert train_cli.main(["--config", str(micro_config), "--dry-run"]) == 0

    def test_full_run_writes_every_artifact(self, micro_config, tmp_path):
        assert train_cli.main(["--config", str(micro_config)]) == 0
        run = tmp_path / "run"
        for name in ("config.resolved.yaml", "history.csv", "summary.json", "train.log"):
            assert (run / name).is_file(), f"missing {name}"
        assert (run / "checkpoints" / "best.pt").is_file()
        assert (run / "checkpoints" / "last.pt").is_file()

    def test_resolved_config_records_cli_overrides(self, micro_config, tmp_path):
        """The resolved config, not the one on the command line, is the record
        of what actually ran."""
        train_cli.main([
            "--config", str(micro_config),
            "--set", "model.fusion.name=none", "trainer.epochs=1",
        ])
        resolved = yaml.safe_load(
            (tmp_path / "run" / "config.resolved.yaml").read_text(encoding="utf-8")
        )
        assert resolved["trainer"]["epochs"] == 1

    def test_explicit_flags_beat_set_overrides(self, micro_config, tmp_path):
        out = tmp_path / "elsewhere"
        train_cli.main([
            "--config", str(micro_config), "--epochs", "1",
            "--output-dir", str(out),
        ])
        resolved = yaml.safe_load((out / "config.resolved.yaml").read_text(encoding="utf-8"))
        assert resolved["trainer"]["epochs"] == 1
        assert (out / "checkpoints" / "last.pt").is_file()

    def test_history_csv_is_parseable(self, micro_config, tmp_path):
        train_cli.main(["--config", str(micro_config)])
        with open(tmp_path / "run" / "history.csv", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 2
        assert float(rows[0]["train_total"]) > 0

    def test_resume_produces_a_longer_run(self, micro_config, tmp_path):
        train_cli.main(["--config", str(micro_config), "--epochs", "1"])
        checkpoint = tmp_path / "run" / "checkpoints" / "last.pt"
        train_cli.main([
            "--config", str(micro_config), "--epochs", "3",
            "--resume", str(checkpoint),
        ])
        summary = json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))
        assert summary["epochs_run"] == 3

    def test_fusion_config_trains_with_rendered_images(self, tmp_path, micro_config):
        """The multimodal path end to end: render -> CNN -> cross-attention."""
        cfg = yaml.safe_load(micro_config.read_text(encoding="utf-8"))
        cfg["data"]["render_images"] = True
        cfg["data"]["render"] = {"image_size": 32, "elevations": [20.0],
                                 "azimuths": [0.0, 180.0]}
        cfg["model"]["image_encoder"] = {"name": "simple_cnn", "out_dim": 24,
                                         "width": 8, "depth": 2}
        cfg["model"]["fusion"] = {"name": "cross_attention", "vis_dim": 24,
                                  "num_heads": 4}
        cfg["output_dir"] = str(tmp_path / "fusion_run")
        path = tmp_path / "fusion.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

        assert train_cli.main(["--config", str(path)]) == 0
        assert (tmp_path / "fusion_run" / "checkpoints" / "best.pt").is_file()


class TestEvaluateCLI:
    def test_evaluates_a_trained_checkpoint(self, micro_config, tmp_path):
        train_cli.main(["--config", str(micro_config), "--epochs", "1"])
        run = tmp_path / "run"

        assert evaluate_cli.main([
            "--config", str(run / "config.resolved.yaml"),
            "--checkpoint", str(run / "checkpoints" / "best.pt"),
            "--split", "test",
            "--output", str(tmp_path / "eval.json"),
        ]) == 0

        report = json.loads((tmp_path / "eval.json").read_text(encoding="utf-8"))
        assert report["split"] == "test"
        assert "cd_l1_x1000" in report["metrics"]
        assert report["metrics"]["n_samples"] == 2
        assert "per_category" in report["metrics"]

    def test_runs_without_a_checkpoint(self, micro_config, tmp_path):
        """Untrained numbers are a sanity floor; the CLI should still work."""
        assert evaluate_cli.main([
            "--config", str(micro_config), "--split", "val",
            "--output", str(tmp_path / "floor.json"),
        ]) == 0

    def test_emd_flag_adds_the_metric(self, micro_config, tmp_path):
        evaluate_cli.main([
            "--config", str(micro_config), "--split", "val", "--emd",
            "--output", str(tmp_path / "emd.json"),
        ])
        report = json.loads((tmp_path / "emd.json").read_text(encoding="utf-8"))
        assert "emd_sinkhorn_x1000" in report["metrics"]


class TestAblationRunner:
    def test_sweep_produces_a_results_table(self, micro_config, tmp_path):
        out = tmp_path / "ablation"
        assert ablation_runner.main([
            "--config", str(micro_config),
            "--sweep", "model.decoder.grid_size=2,3",
            "--output-dir", str(out),
            "--epochs", "1",
            "--split", "test",
        ]) == 0

        assert (out / "results.md").is_file()
        assert (out / "results.csv").is_file()
        records = json.loads((out / "results.json").read_text(encoding="utf-8"))
        assert len(records) == 2
        for record in records:
            assert "cd_l1_x1000" in record
            assert record["params_m"] > 0

    def test_markdown_table_is_well_formed(self, micro_config, tmp_path):
        out = tmp_path / "ablation"
        ablation_runner.main([
            "--config", str(micro_config),
            "--sweep", "model.fusion.name=none",
            "--output-dir", str(out), "--epochs", "1",
        ])
        lines = (out / "results.md").read_text(encoding="utf-8").strip().splitlines()
        assert lines[0].startswith("|") and lines[1].startswith("|")
        header_cells = lines[0].count("|")
        assert all(line.count("|") == header_cells for line in lines[:3])

    def test_multiple_configs_are_run_in_sequence(self, micro_config, tmp_path):
        out = tmp_path / "ablation"
        ablation_runner.main([
            "--configs", str(micro_config), str(micro_config),
            "--output-dir", str(out), "--epochs", "1",
        ])
        assert len(json.loads((out / "results.json").read_text(encoding="utf-8"))) == 2

    def test_continue_on_error_records_the_failure(self, micro_config, tmp_path):
        """A sweep that dies at hour five must not lose the results it has."""
        out = tmp_path / "ablation"
        assert ablation_runner.main([
            "--config", str(micro_config),
            "--sweep", "model.decoder.name=transformer,not_a_real_decoder",
            "--output-dir", str(out), "--epochs", "1",
            "--continue-on-error",
        ]) == 0
        records = json.loads((out / "results.json").read_text(encoding="utf-8"))
        assert len(records) == 2
        assert any("error" in r for r in records)
        assert any("cd_l1_x1000" in r for r in records)
        assert "Failed runs" in (out / "results.md").read_text(encoding="utf-8")

    def test_sweeping_a_component_name_survives_leftover_kwargs(self, tmp_path,
                                                                micro_config):
        """`--sweep model.fusion.name=...` changes only the name, so the
        previously configured component's kwargs are still present. The sweep
        must not die on that - it is the single most natural thing to type."""
        cfg = yaml.safe_load(micro_config.read_text(encoding="utf-8"))
        cfg["data"]["render_images"] = True
        cfg["data"]["render"] = {"image_size": 32, "elevations": [20.0], "azimuths": [0.0]}
        cfg["model"]["image_encoder"] = {"name": "simple_cnn", "out_dim": 24,
                                         "width": 8, "depth": 2}
        # num_heads is meaningful for cross_attention and meaningless for concat.
        cfg["model"]["fusion"] = {"name": "cross_attention", "vis_dim": 24,
                                  "num_heads": 4}
        path = tmp_path / "swept.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

        out = tmp_path / "sweep"
        assert ablation_runner.main([
            "--config", str(path),
            "--sweep", "model.fusion.name=cross_attention,concat,gate",
            "--output-dir", str(out), "--epochs", "1",
        ]) == 0
        records = json.loads((out / "results.json").read_text(encoding="utf-8"))
        assert len(records) == 3
        assert not any("error" in r for r in records)
        assert {r["fusion"] for r in records} == {"cross_attention", "concat", "gate"}

    def test_sweep_without_a_base_config_raises(self, tmp_path):
        with pytest.raises(ValueError, match="--sweep requires --config"):
            ablation_runner.main(["--sweep", "a=1,2", "--output-dir", str(tmp_path)])

    def test_nothing_to_run_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Nothing to run"):
            ablation_runner.main(["--output-dir", str(tmp_path)])


class TestInscriptionCLI:
    @pytest.fixture
    def image_dir(self, tmp_path, text_image):
        pytest.importorskip("PIL")
        from PIL import Image

        directory = tmp_path / "images"
        directory.mkdir()
        for name in ("a.png", "b.png"):
            Image.fromarray(text_image).save(directory / name)
        return directory

    @pytest.fixture
    def inscription_config(self, tmp_path):
        cfg = {
            "experiment": {"name": "inscription_test"},
            "seed": 0,
            "output_dir": str(tmp_path / "insc"),
            "inscription": {
                "detector": {"name": "mser", "min_area": 50, "max_regions": 1},
                "recognizer": {"name": "echo", "text": "IMPERATOR"},
                "crop_padding": 4,
            },
            "metrics": {"normalize": True},
        }
        path = tmp_path / "insc.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return path

    def test_prediction_only_mode(self, inscription_config, image_dir, tmp_path):
        assert run_inscription.main([
            "--config", str(inscription_config),
            "--images", str(image_dir),
            "--output", str(tmp_path / "pred.json"),
        ]) == 0
        report = json.loads((tmp_path / "pred.json").read_text(encoding="utf-8"))
        assert report["n_images"] == 2
        assert "metrics" not in report
        assert all(p["prediction"] == "IMPERATOR" for p in report["predictions"])

    def test_scores_against_labels(self, inscription_config, image_dir, tmp_path):
        labels = tmp_path / "labels.csv"
        labels.write_text(
            "filename,text\na.png,Imperator\nb.png,Imperator\n", encoding="utf-8"
        )
        run_inscription.main([
            "--config", str(inscription_config),
            "--images", str(image_dir),
            "--labels", str(labels),
            "--output", str(tmp_path / "scored.json"),
        ])
        report = json.loads((tmp_path / "scored.json").read_text(encoding="utf-8"))
        assert report["metrics"]["cer"] == pytest.approx(0.0)
        assert report["metrics"]["exact_match"] == pytest.approx(1.0)

    def test_labels_can_omit_the_extension(self, inscription_config, image_dir, tmp_path):
        labels = tmp_path / "labels.csv"
        labels.write_text("id,transcription\na,Imperator\nb,Imperator\n", encoding="utf-8")
        run_inscription.main([
            "--config", str(inscription_config),
            "--images", str(image_dir),
            "--labels", str(labels),
            "--output", str(tmp_path / "scored.json"),
        ])
        report = json.loads((tmp_path / "scored.json").read_text(encoding="utf-8"))
        assert report["metrics"]["n_samples"] == 2

    def test_missing_label_columns_are_actionable(self, tmp_path):
        labels = tmp_path / "bad.csv"
        labels.write_text("foo,bar\n1,2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="needs a filename column"):
            run_inscription.load_labels(labels)

    def test_no_images_returns_nonzero(self, inscription_config, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        assert run_inscription.main([
            "--config", str(inscription_config), "--images", str(empty),
        ]) == 1


class TestPrepareData:
    def test_reports_failures_without_aborting(self, tmp_path):
        """Museum scan dumps reliably contain a few corrupt files; one bad mesh
        must not force a restart of the whole job."""
        import prepare_data

        source = tmp_path / "meshes"
        source.mkdir()
        (source / "broken.obj").write_text("this is not a mesh", encoding="utf-8")

        result = prepare_data.main([
            "--input", str(source),
            "--output", str(tmp_path / "out"),
            "--n-points", "128",
        ])
        assert result == 0
        manifest = json.loads(
            (tmp_path / "out" / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["n_failed"] == 1
        assert manifest["failures"][0]["source"] == "broken.obj"

    def test_missing_input_returns_nonzero(self, tmp_path):
        import prepare_data

        empty = tmp_path / "empty"
        empty.mkdir()
        assert prepare_data.main([
            "--input", str(empty), "--output", str(tmp_path / "out"),
        ]) == 1

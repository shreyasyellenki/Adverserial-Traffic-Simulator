"""Tests for separate training and validation splits.

The mini settings leave validation unset, so both splits stay on nusc_mini.
CTG is not imported.
"""

import copy
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_fm_train import (  # noqa: E402
    FIXED_CHECKPOINT_FILENAME,
    FIXED_CHECKPOINT_INTERVAL,
    MINI_TRAIN,
    TRAINVAL,
    MiniTrainSettings,
    apply_mini_overrides,
    build_train_argv,
    install_checkpoint_interval,
    install_resume,
    main,
    select_settings,
    take_resume,
)
from tests.test_fm_train_config import stock_config  # noqa: E402


def test_an_unset_validation_split_follows_training():
    config = apply_mini_overrides(stock_config())

    assert MINI_TRAIN.valid_sources is None
    assert config.train.trajdata_source_train == ["nusc_mini"]
    assert config.train.trajdata_source_valid == ["nusc_mini"]
    assert config.train.trajdata_source_train is not config.train.trajdata_source_valid


def test_different_splits_land_on_their_own_fields():
    settings = replace(
        MINI_TRAIN,
        train_sources=("nusc_trainval-train",),
        valid_sources=("nusc_trainval-val",),
        data_dir="data/nuscenes-trainval",
    )
    config = apply_mini_overrides(stock_config(), settings)

    assert config.train.trajdata_source_train == ["nusc_trainval-train"]
    assert config.train.trajdata_source_valid == ["nusc_trainval-val"]
    assert config.train.trajdata_data_dirs == {
        "nusc_trainval": "data/nuscenes-trainval",
    }
    assert MINI_TRAIN.train_sources == ("nusc_mini",)
    assert MINI_TRAIN.valid_sources is None


def test_data_dir_keys_come_from_both_lists():
    settings = replace(
        MINI_TRAIN,
        train_sources=("nusc_mini",),
        valid_sources=("nusc_trainval-val",),
    )
    config = apply_mini_overrides(stock_config(), settings)

    assert config.train.trajdata_data_dirs == {
        "nusc_mini": MINI_TRAIN.data_dir,
        "nusc_trainval": MINI_TRAIN.data_dir,
    }


def test_changing_only_the_training_split_still_updates_validation():
    settings = replace(MINI_TRAIN, train_sources=("nusc_mini-holdout",))
    config = apply_mini_overrides(stock_config(), settings)

    assert settings.valid_sources is None
    assert config.train.trajdata_source_train == ["nusc_mini-holdout"]
    assert config.train.trajdata_source_valid == ["nusc_mini-holdout"]


def test_changing_only_validation_leaves_training_on_mini():
    settings = replace(MINI_TRAIN, valid_sources=("nusc_trainval-val",))
    config = apply_mini_overrides(stock_config(), settings)

    assert config.train.trajdata_source_train == ["nusc_mini"]
    assert config.train.trajdata_source_valid == ["nusc_trainval-val"]
    assert config.train.trajdata_data_dirs == {
        "nusc_mini": MINI_TRAIN.data_dir,
        "nusc_trainval": MINI_TRAIN.data_dir,
    }


def test_a_validation_list_is_stored_as_a_tuple():
    settings = MiniTrainSettings(valid_sources=["nusc_trainval-val"])
    assert settings.train_sources == ("nusc_mini",)
    assert settings.valid_sources == ("nusc_trainval-val",)


def test_applied_split_lists_are_copies():
    settings = replace(
        MINI_TRAIN,
        train_sources=("nusc_trainval-train",),
        valid_sources=("nusc_trainval-val",),
    )
    first = apply_mini_overrides(stock_config(), settings)
    first.train.trajdata_source_train.append("extra")
    first.train.trajdata_source_valid.append("extra")
    second = apply_mini_overrides(stock_config(), settings)

    assert settings.train_sources == ("nusc_trainval-train",)
    assert settings.valid_sources == ("nusc_trainval-val",)
    assert second.train.trajdata_source_train == ["nusc_trainval-train"]
    assert second.train.trajdata_source_valid == ["nusc_trainval-val"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"valid_sources": ()}, "at least one"),
        ({"valid_sources": ("",)}, "at least one"),
        ({"valid_sources": ("  ",)}, "at least one"),
        ({"valid_sources": "nusc_trainval-val"}, "sequence"),
    ],
)
def test_invalid_validation_splits_are_rejected(kwargs, message):
    with pytest.raises((TypeError, ValueError), match=message):
        replace(MINI_TRAIN, **kwargs)


def _mini_snapshot():
    return (
        MINI_TRAIN.train_sources,
        MINI_TRAIN.valid_sources,
        MINI_TRAIN.data_dir,
        MINI_TRAIN.num_steps,
        MINI_TRAIN.log_wandb,
        MINI_TRAIN.experiment_name,
        MINI_TRAIN.output_dir,
        MINI_TRAIN.save_every_n_steps,
    )


def test_trainval_uses_separate_splits_and_leaves_mini_unchanged():
    before = _mini_snapshot()
    config = apply_mini_overrides(stock_config(), TRAINVAL)

    assert TRAINVAL.train_sources == ("nusc_trainval-train",)
    assert TRAINVAL.valid_sources == ("nusc_trainval-val",)
    assert TRAINVAL.train_sources != TRAINVAL.valid_sources
    assert config.train.trajdata_source_train == ["nusc_trainval-train"]
    assert config.train.trajdata_source_valid == ["nusc_trainval-val"]
    assert config.train.trajdata_data_dirs == {"nusc_trainval": TRAINVAL.data_dir}
    assert TRAINVAL.data_dir != MINI_TRAIN.data_dir
    assert "nusc_mini" not in config.train.trajdata_data_dirs
    assert config.algo.horizon == 52
    assert config.algo.history_num_frames == 30
    assert config.algo.history_num_frames_ego == 30
    assert config.algo.history_num_frames_agents == 30
    assert config.algo.future_num_frames == 52
    assert config.algo.step_time == 0.1
    assert config.train.rollout.enabled is False
    assert TRAINVAL.debug is False
    assert TRAINVAL.log_wandb is False
    assert config.train.logging.log_wandb is False
    assert config.train.logging.log_tb is False
    assert TRAINVAL.num_steps < 70000
    assert TRAINVAL.num_steps != MINI_TRAIN.num_steps
    assert config.train.training.num_steps == TRAINVAL.num_steps
    assert config.train.training.batch_size == TRAINVAL.batch_size
    assert _mini_snapshot() == before


def test_mini_apply_still_turns_wandb_on():
    config = stock_config()
    config.train.logging.log_wandb = False
    apply_mini_overrides(config)
    assert config.train.logging.log_wandb is True


def test_replacing_the_trainval_step_cap_is_the_only_change():
    settings = replace(TRAINVAL, num_steps=1200)
    config = apply_mini_overrides(stock_config(), settings)

    assert config.train.training.num_steps == 1200
    assert config.train.trajdata_source_train == ["nusc_trainval-train"]
    assert config.train.trajdata_source_valid == ["nusc_trainval-val"]
    assert config.train.save.every_n_steps == TRAINVAL.save_every_n_steps
    assert TRAINVAL.num_steps != 1200


def factory_module():
    def algo_factory(experiment, modality_shapes):
        return ("original", experiment.algo.name, modality_shapes)

    return SimpleNamespace(algo_factory=algo_factory)


def registry_of(stored):
    def get_registered_experiment_config(name):
        return copy.deepcopy(stored)

    return SimpleNamespace(get_registered_experiment_config=get_registered_experiment_config)


class RecordingCheckpoint:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = dict(kwargs)


def _fixed_checkpoint_call():
    return {
        "dirpath": "ckpt",
        "filename": FIXED_CHECKPOINT_FILENAME,
        "auto_insert_metric_name": False,
        "save_top_k": -1,
        "monitor": None,
        "every_n_train_steps": FIXED_CHECKPOINT_INTERVAL,
        "verbose": True,
    }


def test_trainval_checkpoint_interval_is_inside_the_step_cap():
    before = _mini_snapshot()
    config = apply_mini_overrides(stock_config(), TRAINVAL)

    assert FIXED_CHECKPOINT_INTERVAL == 10000
    assert TRAINVAL.save_every_n_steps < TRAINVAL.num_steps
    assert config.train.save.every_n_steps == TRAINVAL.save_every_n_steps
    assert config.train.save.every_n_steps > config.train.validation.every_n_steps
    assert config.train.training.num_steps == TRAINVAL.num_steps
    assert MINI_TRAIN.save_every_n_steps is None
    assert _mini_snapshot() == before


def test_a_checkpoint_interval_past_the_step_cap_is_rejected():
    with pytest.raises(ValueError, match="shorter than num_steps"):
        replace(TRAINVAL, save_every_n_steps=TRAINVAL.num_steps)
    with pytest.raises(ValueError, match="shorter than num_steps"):
        replace(TRAINVAL, num_steps=TRAINVAL.save_every_n_steps)


def test_trainval_argv_does_not_enable_debug():
    argv = build_train_argv([], TRAINVAL, train_script="train.py")
    assert "--debug" not in argv
    assert argv[argv.index("--name") + 1] == TRAINVAL.experiment_name
    assert argv[argv.index("--output_dir") + 1] == TRAINVAL.output_dir


def test_the_fixed_callback_uses_the_trainval_interval_and_keeps_a_last_file():
    callbacks = SimpleNamespace(ModelCheckpoint=RecordingCheckpoint)
    restore = install_checkpoint_interval(callbacks, TRAINVAL)
    try:
        fixed = callbacks.ModelCheckpoint(**_fixed_checkpoint_call())
        monitored = callbacks.ModelCheckpoint(
            dirpath="ckpt",
            filename="iter{step}_ep{epoch}_loss{val/loss:.2f}",
            every_n_train_steps=FIXED_CHECKPOINT_INTERVAL,
            monitor="val/loss",
            save_top_k=10,
        )
        already_set = callbacks.ModelCheckpoint(
            filename=FIXED_CHECKPOINT_FILENAME,
            every_n_train_steps=TRAINVAL.checkpoint_every,
        )
    finally:
        restore()

    assert fixed.kwargs["every_n_train_steps"] == TRAINVAL.checkpoint_every
    assert fixed.kwargs["save_last"] is True
    assert fixed.kwargs["filename"] == FIXED_CHECKPOINT_FILENAME
    assert fixed.kwargs["save_top_k"] == -1
    assert monitored.kwargs["every_n_train_steps"] == FIXED_CHECKPOINT_INTERVAL
    assert "save_last" not in monitored.kwargs
    assert already_set.kwargs["every_n_train_steps"] == TRAINVAL.checkpoint_every
    assert "save_last" not in already_set.kwargs
    assert callbacks.ModelCheckpoint is RecordingCheckpoint


def test_replacing_the_checkpoint_interval_changes_only_that_callback():
    settings = replace(TRAINVAL, save_every_n_steps=800)
    callbacks = SimpleNamespace(ModelCheckpoint=RecordingCheckpoint)
    install_checkpoint_interval(callbacks, replace(TRAINVAL, save_every_n_steps=700))
    restore = install_checkpoint_interval(callbacks, settings)
    try:
        fixed = callbacks.ModelCheckpoint(**_fixed_checkpoint_call())
    finally:
        restore()

    assert settings.checkpoint_every == 800
    assert fixed.kwargs["every_n_train_steps"] == 800
    assert fixed.kwargs["save_last"] is True
    assert TRAINVAL.save_every_n_steps != 800
    assert callbacks.ModelCheckpoint is RecordingCheckpoint


def test_launch_patches_the_checkpoint_callback_before_the_runner(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    package = tmp_path / "flow_probe_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "wrapper.py").write_text(
        "class FlowTrafficModel:\n    def __init__(self, **kwargs):\n        pass\n"
    )
    script = tmp_path / "train.py"
    script.write_text("# stand-in\n")
    callbacks = SimpleNamespace(ModelCheckpoint=RecordingCheckpoint)
    seen = {}

    def runner(argv):
        seen["patched"] = callbacks.ModelCheckpoint is not RecordingCheckpoint
        fixed = callbacks.ModelCheckpoint(**_fixed_checkpoint_call())
        seen["interval"] = fixed.kwargs["every_n_train_steps"]
        seen["save_last"] = fixed.kwargs["save_last"]
        seen["argv"] = argv

    settings = replace(
        MINI_TRAIN,
        wrapper_module="flow_probe_pkg.wrapper",
        num_steps=40,
        save_every_n_steps=25,
    )
    code = main(
        argv=[],
        settings=settings,
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
        callbacks_module=callbacks,
        runner=runner,
        train_script=script,
    )

    assert code == 0
    assert seen["patched"] is True
    assert seen["interval"] == 25
    assert seen["save_last"] is True
    assert "--debug" not in seen["argv"]
    assert callbacks.ModelCheckpoint is RecordingCheckpoint


def test_a_failed_launch_restores_the_checkpoint_callback(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    package = tmp_path / "flow_probe_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "wrapper.py").write_text(
        "class FlowTrafficModel:\n    def __init__(self, **kwargs):\n        pass\n"
    )
    script = tmp_path / "train.py"
    script.write_text("# stand-in\n")
    callbacks = SimpleNamespace(ModelCheckpoint=RecordingCheckpoint)
    factory = factory_module()
    registry = registry_of(stock_config())
    original_factory = factory.algo_factory
    original_registry = registry.get_registered_experiment_config

    def runner(argv):
        raise RuntimeError("stopped")

    settings = replace(
        MINI_TRAIN,
        wrapper_module="flow_probe_pkg.wrapper",
        num_steps=40,
        save_every_n_steps=25,
    )
    with pytest.raises(RuntimeError, match="stopped"):
        main(
            argv=[],
            settings=settings,
            factory_module=factory,
            registry_module=registry,
            callbacks_module=callbacks,
            runner=runner,
            train_script=script,
        )

    assert callbacks.ModelCheckpoint is RecordingCheckpoint
    assert factory.algo_factory is original_factory
    assert registry.get_registered_experiment_config is original_registry


def stand_in(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    package = tmp_path / "flow_probe_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "wrapper.py").write_text(
        "class FlowTrafficModel:\n    def __init__(self, **kwargs):\n        pass\n"
    )
    script = tmp_path / "train.py"
    script.write_text("# stand-in\n")
    return script


def launch_settings(**changes):
    return replace(
        MINI_TRAIN,
        wrapper_module="flow_probe_pkg.wrapper",
        num_steps=40,
        save_every_n_steps=25,
        **changes,
    )


class RecordingTrainer:
    def fit(self, *args, **kwargs):
        self.args = args
        self.kwargs = dict(kwargs)


def test_resume_flag_is_removed_and_the_settings_path_is_kept():
    args = ["--resume", "runs/fm_trainval/last.ckpt", "--name", "kept"]
    original = list(args)
    stripped, path = take_resume(args, MINI_TRAIN)

    assert args == original
    assert stripped == ["--name", "kept"]
    assert path == "runs/fm_trainval/last.ckpt"
    assert take_resume(["--name", "kept"], MINI_TRAIN) == (["--name", "kept"], None)
    settings = replace(MINI_TRAIN, resume_from="runs/fm_trainval/last.ckpt")
    assert take_resume(["--resume=other.ckpt"], settings)[1] == "other.ckpt"
    assert TRAINVAL.resume_from is None


def test_a_launch_without_resume_does_not_pass_ckpt_path(tmp_path, monkeypatch):
    script = stand_in(tmp_path, monkeypatch)
    seen = {}

    def runner(argv):
        trainer = RecordingTrainer()
        trainer.fit(model="model", datamodule="data")
        seen["kwargs"] = trainer.kwargs
        seen["argv"] = argv

    code = main(
        argv=["--dataset_path", "somewhere"],
        settings=replace(TRAINVAL, wrapper_module="flow_probe_pkg.wrapper"),
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
        callbacks_module=SimpleNamespace(ModelCheckpoint=RecordingCheckpoint),
        trainer_module=SimpleNamespace(Trainer=RecordingTrainer),
        runner=runner,
        train_script=script,
    )

    assert code == 0
    assert seen["kwargs"] == {"model": "model", "datamodule": "data"}
    assert "ckpt_path" not in seen["kwargs"]
    assert "--resume" not in seen["argv"]
    assert "--debug" not in seen["argv"]


def test_a_real_checkpoint_is_passed_to_fit(tmp_path, monkeypatch):
    script = stand_in(tmp_path, monkeypatch)
    checkpoint = tmp_path / "last.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    other = tmp_path / "other.ckpt"
    other.write_bytes(b"other")
    seen = {}

    def runner(argv):
        trainer = RecordingTrainer()
        trainer.fit(model="model", datamodule="data")
        seen["kwargs"] = trainer.kwargs
        seen["argv"] = argv

    code = main(
        argv=["--name", "kept", "--resume", str(checkpoint), "--dataset_path", "somewhere"],
        settings=launch_settings(resume_from=str(other)),
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
        callbacks_module=SimpleNamespace(ModelCheckpoint=RecordingCheckpoint),
        trainer_module=SimpleNamespace(Trainer=RecordingTrainer),
        runner=runner,
        train_script=script,
    )

    assert code == 0
    assert seen["kwargs"]["ckpt_path"] == str(checkpoint)
    assert seen["kwargs"]["model"] == "model"
    assert seen["kwargs"]["datamodule"] == "data"
    assert "--resume" not in seen["argv"]
    assert seen["argv"][seen["argv"].index("--name") + 1] == "kept"
    assert seen["argv"][seen["argv"].index("--dataset_path") + 1] == "somewhere"
    assert RecordingTrainer.fit.__name__ == "fit"


def test_the_settings_resume_path_is_used_when_the_flag_is_absent(tmp_path, monkeypatch):
    script = stand_in(tmp_path, monkeypatch)
    checkpoint = tmp_path / "iter1000.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    seen = {}

    def runner(argv):
        trainer = RecordingTrainer()
        trainer.fit(model="model", datamodule="data")
        seen["kwargs"] = trainer.kwargs

    code = main(
        argv=[f"--output_dir={TRAINVAL.output_dir}"],
        settings=replace(TRAINVAL, wrapper_module="flow_probe_pkg.wrapper", resume_from=str(checkpoint)),
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
        callbacks_module=SimpleNamespace(ModelCheckpoint=RecordingCheckpoint),
        trainer_module=SimpleNamespace(Trainer=RecordingTrainer),
        runner=runner,
        train_script=script,
    )

    assert code == 0
    assert seen["kwargs"]["ckpt_path"] == str(checkpoint)
    assert TRAINVAL.resume_from is None


def test_a_missing_checkpoint_exits_before_the_runner(tmp_path, monkeypatch, capsys):
    script = stand_in(tmp_path, monkeypatch)
    missing = tmp_path / "gone.ckpt"
    called = []
    factory = factory_module()
    registry = registry_of(stock_config())
    original_factory = factory.algo_factory
    original_registry = registry.get_registered_experiment_config
    original_fit = RecordingTrainer.fit

    code = main(
        argv=["--resume", str(missing)],
        settings=launch_settings(),
        factory_module=factory,
        registry_module=registry,
        callbacks_module=SimpleNamespace(ModelCheckpoint=RecordingCheckpoint),
        trainer_module=SimpleNamespace(Trainer=RecordingTrainer),
        runner=called.append,
        train_script=script,
    )

    assert code == 1
    assert called == []
    assert str(missing) in capsys.readouterr().err
    assert factory.algo_factory is original_factory
    assert registry.get_registered_experiment_config is original_registry
    assert RecordingTrainer.fit is original_fit


def test_a_resume_directory_exits_before_the_runner(tmp_path, monkeypatch):
    script = stand_in(tmp_path, monkeypatch)
    called = []
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    code = main(
        argv=[f"--resume={folder}"],
        settings=launch_settings(),
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
        callbacks_module=SimpleNamespace(ModelCheckpoint=RecordingCheckpoint),
        trainer_module=SimpleNamespace(Trainer=RecordingTrainer),
        runner=called.append,
        train_script=script,
    )
    assert code == 1
    assert called == []


def test_a_failed_resume_restores_the_factory_and_registry(tmp_path, monkeypatch):
    script = stand_in(tmp_path, monkeypatch)
    checkpoint = tmp_path / "last.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    factory = factory_module()
    registry = registry_of(stock_config())
    original_factory = factory.algo_factory
    original_registry = registry.get_registered_experiment_config
    original_fit = RecordingTrainer.fit

    def runner(argv):
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError, match="stopped"):
        main(
            argv=["--resume", str(checkpoint)],
            settings=launch_settings(),
            factory_module=factory,
            registry_module=registry,
            callbacks_module=SimpleNamespace(ModelCheckpoint=RecordingCheckpoint),
            trainer_module=SimpleNamespace(Trainer=RecordingTrainer),
            runner=runner,
            train_script=script,
        )

    assert factory.algo_factory is original_factory
    assert registry.get_registered_experiment_config is original_registry
    assert RecordingTrainer.fit is original_fit


@pytest.mark.parametrize("argv", [["--resume"], ["--resume="], ["--resume", "  "], ["--resume", "a.ckpt", "--resume", "b.ckpt"]])
def test_a_bad_resume_flag_exits_before_the_runner(tmp_path, monkeypatch, capsys, argv):
    script = stand_in(tmp_path, monkeypatch)
    called = []
    factory = factory_module()
    original_factory = factory.algo_factory
    code = main(
        argv=argv,
        settings=launch_settings(),
        factory_module=factory,
        registry_module=registry_of(stock_config()),
        callbacks_module=SimpleNamespace(ModelCheckpoint=RecordingCheckpoint),
        trainer_module=SimpleNamespace(Trainer=RecordingTrainer),
        runner=called.append,
        train_script=script,
    )
    assert code == 1
    assert called == []
    assert capsys.readouterr().err
    assert factory.algo_factory is original_factory


def test_a_later_resume_install_replaces_the_previous_path():
    class LocalTrainer:
        def fit(self, *args, **kwargs):
            self.kwargs = dict(kwargs)

    module = SimpleNamespace(Trainer=LocalTrainer)
    original = LocalTrainer.fit
    install_resume(module, "first.ckpt")
    restore = install_resume(module, None)
    trainer = LocalTrainer()
    trainer.fit(model="model", datamodule="data")
    assert "ckpt_path" not in trainer.kwargs

    module.Trainer.fit = original
    install_resume(module, "first.ckpt")
    restore = install_resume(module, "second.ckpt")
    trainer = LocalTrainer()
    trainer.fit(model="model", datamodule="data", ckpt_path="kept")
    assert trainer.kwargs["ckpt_path"] == "kept"
    trainer.fit(model="model", datamodule="data")
    assert trainer.kwargs == {
        "model": "model",
        "datamodule": "data",
        "ckpt_path": "second.ckpt",
    }
    restore()
    assert LocalTrainer.fit is original


def fake_flow_class(monkeypatch):
    import scripts.flow_wrapper as flow_wrapper

    class FlowTrafficModel:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setitem(flow_wrapper.__dict__, "FlowTrafficModel", FlowTrafficModel)


def test_trainval_argv_comes_from_trainval():
    argv = build_train_argv([], TRAINVAL, train_script="train.py")
    assert argv == [
        "train.py",
        "--config_name",
        TRAINVAL.config_name,
        "--name",
        TRAINVAL.experiment_name,
        "--output_dir",
        TRAINVAL.output_dir,
    ]
    assert "--debug" not in argv
    assert "--trainval" not in argv


@pytest.mark.parametrize(
    ("field", "flag", "value"),
    [
        ("experiment_name", "--name", "fm_other"),
        ("output_dir", "--output_dir", "runs/other"),
        ("config_name", "--config_name", "other_config"),
    ],
)
def test_replacing_one_trainval_field_changes_only_that_argument(field, flag, value):
    settings = replace(TRAINVAL, **{field: value})
    argv = build_train_argv([], settings, train_script="train.py")
    baseline = build_train_argv([], TRAINVAL, train_script="train.py")

    assert argv[argv.index(flag) + 1] == value
    for other in ("--name", "--output_dir", "--config_name"):
        if other == flag:
            continue
        assert argv[argv.index(other) + 1] == baseline[baseline.index(other) + 1]
    assert "--debug" not in argv


def test_trainval_command_line_values_win():
    argv = build_train_argv(
        ["--name", "from_cli", "--output_dir=other/out", "--config_file", "cfg.json"],
        TRAINVAL,
        train_script="train.py",
    )
    assert argv[argv.index("--name") + 1] == "from_cli"
    assert "--output_dir=other/out" in argv
    assert TRAINVAL.output_dir not in argv
    assert "--config_name" not in argv
    assert argv[argv.index("--config_file") + 1] == "cfg.json"
    assert "--debug" not in argv


def test_trainval_flag_selects_trainval_and_leaves_mini_as_the_default():
    args = ["--name", "kept", "--trainval", "--dataset_path", "somewhere"]
    original = list(args)
    stripped, settings = select_settings(args)
    assert args == original
    assert stripped == ["--name", "kept", "--dataset_path", "somewhere"]
    assert settings is TRAINVAL
    assert select_settings([])[1] is MINI_TRAIN


def test_trainval_flag_launches_trainval_and_command_line_name_wins(tmp_path, monkeypatch):
    script = stand_in(tmp_path, monkeypatch)
    fake_flow_class(monkeypatch)
    registry = registry_of(stock_config())
    seen = {}

    def runner(argv):
        seen["argv"] = argv
        seen["config"] = registry.get_registered_experiment_config(TRAINVAL.config_name)

    code = main(
        argv=["--trainval", "--name", "from_cli"],
        factory_module=factory_module(),
        registry_module=registry,
        callbacks_module=SimpleNamespace(ModelCheckpoint=RecordingCheckpoint),
        trainer_module=SimpleNamespace(Trainer=RecordingTrainer),
        runner=runner,
        train_script=script,
    )

    assert code == 0
    assert "--trainval" not in seen["argv"]
    assert "--debug" not in seen["argv"]
    assert seen["argv"][seen["argv"].index("--name") + 1] == "from_cli"
    assert seen["argv"][seen["argv"].index("--output_dir") + 1] == TRAINVAL.output_dir
    assert seen["argv"][seen["argv"].index("--config_name") + 1] == TRAINVAL.config_name
    config = seen["config"]
    assert config.train.trajdata_source_train == ["nusc_trainval-train"]
    assert config.train.trajdata_source_valid == ["nusc_trainval-val"]
    assert config.train.trajdata_data_dirs == {"nusc_trainval": TRAINVAL.data_dir}
    assert config.train.training.num_steps == TRAINVAL.num_steps
    assert config.train.logging.log_wandb is False
    assert config.algo.name == TRAINVAL.algo_name
    assert MINI_TRAIN.experiment_name == "fm_mini_smoke"


def test_trainval_resume_uses_the_trainval_arguments(tmp_path, monkeypatch):
    script = stand_in(tmp_path, monkeypatch)
    fake_flow_class(monkeypatch)
    checkpoint = tmp_path / "last.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    seen = {}

    def runner(argv):
        trainer = RecordingTrainer()
        trainer.fit(model="model", datamodule="data")
        seen["kwargs"] = trainer.kwargs
        seen["argv"] = argv

    code = main(
        argv=["--trainval", "--resume", str(checkpoint)],
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
        callbacks_module=SimpleNamespace(ModelCheckpoint=RecordingCheckpoint),
        trainer_module=SimpleNamespace(Trainer=RecordingTrainer),
        runner=runner,
        train_script=script,
    )

    assert code == 0
    assert seen["kwargs"]["ckpt_path"] == str(checkpoint)
    assert "--resume" not in seen["argv"]
    assert "--trainval" not in seen["argv"]
    assert seen["argv"][seen["argv"].index("--name") + 1] == TRAINVAL.experiment_name
    assert seen["argv"][seen["argv"].index("--output_dir") + 1] == TRAINVAL.output_dir


@pytest.mark.parametrize(
    "argv",
    [["--trainval", "--trainval"], ["--trainval=1"]],
)
def test_a_bad_trainval_flag_exits_before_the_runner(tmp_path, monkeypatch, capsys, argv):
    script = stand_in(tmp_path, monkeypatch)
    called = []
    code = main(
        argv=argv,
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
        callbacks_module=SimpleNamespace(ModelCheckpoint=RecordingCheckpoint),
        trainer_module=SimpleNamespace(Trainer=RecordingTrainer),
        runner=called.append,
        train_script=script,
    )
    assert code == 1
    assert called == []
    assert capsys.readouterr().err


def test_trainval_flag_rejects_a_second_settings_object(tmp_path, monkeypatch, capsys):
    script = stand_in(tmp_path, monkeypatch)
    called = []
    code = main(
        argv=["--trainval"],
        settings=launch_settings(),
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
        callbacks_module=SimpleNamespace(ModelCheckpoint=RecordingCheckpoint),
        trainer_module=SimpleNamespace(Trainer=RecordingTrainer),
        runner=called.append,
        train_script=script,
    )
    assert code == 1
    assert called == []
    assert "another settings object" in capsys.readouterr().err


def test_trainval_launch_does_not_import_tbsim(tmp_path):
    code = "\n".join(
        [
            "import sys",
            "from pathlib import Path",
            "from types import SimpleNamespace",
            "directory = Path(sys.argv[1])",
            "script = directory / 'train.py'",
            "script.write_text('# stand-in\\n')",
            "factory = SimpleNamespace(algo_factory=lambda config, shapes: None)",
            "def get_config(name):",
            "    return SimpleNamespace(",
            "        train=SimpleNamespace(",
            "            trajdata_source_train=['nusc_trainval-train'],",
            "            trajdata_source_valid=['nusc_trainval-val'],",
            "            trajdata_data_dirs={},",
            "            trajdata_cache_location='cache',",
            "            training=SimpleNamespace(batch_size=1, num_steps=1, num_data_workers=0),",
            "            validation=SimpleNamespace(batch_size=1, num_data_workers=0, every_n_steps=500),",
            "            rollout=SimpleNamespace(enabled=True),",
            "            save=SimpleNamespace(every_n_steps=1),",
            "            logging=SimpleNamespace(log_wandb=True),",
            "        ),",
            "        algo=SimpleNamespace(",
            "            name='diffuser', horizon=1, future_num_frames=1,",
            "            history_num_frames=1, history_num_frames_ego=1,",
            "            history_num_frames_agents=1, step_time=0.1,",
            "        ),",
            "    )",
            "registry = SimpleNamespace(get_registered_experiment_config=get_config)",
            "class ModelCheckpoint:",
            "    def __init__(self, *args, **kwargs):",
            "        pass",
            "class Trainer:",
            "    def fit(self, *args, **kwargs):",
            "        pass",
            "import scripts.flow_wrapper as flow_wrapper",
            "class FlowTrafficModel:",
            "    def __init__(self, **kwargs):",
            "        pass",
            "flow_wrapper.FlowTrafficModel = FlowTrafficModel",
            "from scripts.run_fm_train import TRAINVAL, main",
            "seen = {}",
            "def runner(argv):",
            "    seen['argv'] = argv",
            "    config = registry.get_registered_experiment_config(TRAINVAL.config_name)",
            "    seen['train'] = list(config.train.trajdata_source_train)",
            "    seen['valid'] = list(config.train.trajdata_source_valid)",
            "    seen['steps'] = config.train.training.num_steps",
            "    seen['wandb'] = config.train.logging.log_wandb",
            "status = main(",
            "    argv=['--trainval', '--dataset_path', 'ignored'],",
            "    factory_module=factory,",
            "    registry_module=registry,",
            "    callbacks_module=SimpleNamespace(ModelCheckpoint=ModelCheckpoint),",
            "    trainer_module=SimpleNamespace(Trainer=Trainer),",
            "    runner=runner,",
            "    train_script=script,",
            ")",
            "if status != 0:",
            "    raise SystemExit(status)",
            "argv = seen['argv']",
            "if '--trainval' in argv or '--debug' in argv:",
            "    raise SystemExit('flag leaked')",
            "if argv[argv.index('--name') + 1] != TRAINVAL.experiment_name:",
            "    raise SystemExit('name')",
            "if argv[argv.index('--output_dir') + 1] != TRAINVAL.output_dir:",
            "    raise SystemExit('output')",
            "if argv[argv.index('--config_name') + 1] != TRAINVAL.config_name:",
            "    raise SystemExit('config')",
            "if argv[argv.index('--dataset_path') + 1] != 'ignored':",
            "    raise SystemExit('dataset')",
            "if seen['train'] != ['nusc_trainval-train'] or seen['valid'] != ['nusc_trainval-val']:",
            "    raise SystemExit('splits')",
            "if seen['steps'] != TRAINVAL.num_steps or seen['wandb'] is not False:",
            "    raise SystemExit('training')",
            "raise SystemExit(1 if 'tbsim' in sys.modules else 0)",
        ]
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout

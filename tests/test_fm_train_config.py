"""Tests for the mini training override.

The settings object is applied to a stand-in config. CTG is not imported.
"""

import os
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_fm_train import (  # noqa: E402
    MINI_TRAIN,
    MiniTrainSettings,
    apply_mini_overrides,
    dataset_id,
)


def stock_config():
    """The registered trajdata_nusc_diff values this override has to replace."""
    return SimpleNamespace(
        train=SimpleNamespace(
            trajdata_source_train=["nusc_trainval-train", "nusc_trainval-train_val"],
            trajdata_source_valid=["nusc_trainval-val"],
            trajdata_data_dirs={
                "nusc_trainval": "../behavior-generation-dataset/nuscenes",
                "nusc_test": "../behavior-generation-dataset/nuscenes",
                "nusc_mini": "../behavior-generation-dataset/nuscenes",
            },
            trajdata_cache_location="~/.unified_data_cache",
            datamodule_class="PassUnifiedDataModule",
            training=SimpleNamespace(batch_size=100, num_steps=100000, num_data_workers=8),
            validation=SimpleNamespace(
                batch_size=32,
                num_data_workers=6,
                every_n_steps=500,
            ),
            rollout=SimpleNamespace(enabled=True, every_n_steps=10000),
            save=SimpleNamespace(every_n_steps=10000),
            logging=SimpleNamespace(log_wandb=True, log_tb=False),
        ),
        algo=SimpleNamespace(
            name="diffuser",
            horizon=10,
            future_num_frames=10,
            history_num_frames=5,
            history_num_frames_ego=5,
            history_num_frames_agents=5,
            step_time=0.5,
            diffuser_model_arch="TemporalMapUnet",
        ),
    )


def test_importing_the_module_does_not_import_tbsim():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, scripts.run_fm_train; raise SystemExit('tbsim' in sys.modules)",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_default_settings_match_the_mini_scene_editor_layout():
    assert MINI_TRAIN.train_sources == ("nusc_mini",)
    assert MINI_TRAIN.valid_sources is None
    assert MINI_TRAIN.data_dir == "data/nuscenes"
    assert MINI_TRAIN.cache_location == "data/cache"
    assert MINI_TRAIN.horizon == 52
    assert MINI_TRAIN.history_num_frames == 30
    assert MINI_TRAIN.step_time == 0.1
    assert MINI_TRAIN.rollout_enabled is False
    assert MINI_TRAIN.num_data_workers == 1
    assert MINI_TRAIN.batch_size < 100
    assert 100 <= MINI_TRAIN.num_steps < 1000
    assert MINI_TRAIN.algo_name == "flow"
    assert MINI_TRAIN.wrapper_module == "scripts.flow_wrapper"
    assert MINI_TRAIN.wrapper_class == "FlowTrafficModel"
    assert MINI_TRAIN.config_name == "trajdata_nusc_diff"
    assert MINI_TRAIN.experiment_name == "fm_mini_smoke"
    assert MINI_TRAIN.output_dir == "runs/fm_mini"
    assert MINI_TRAIN.debug is False
    assert MINI_TRAIN.log_wandb is True
    assert MINI_TRAIN.resume_from is None
    assert MINI_TRAIN.data_dirs == {"nusc_mini": "data/nuscenes"}


def test_default_override_replaces_the_trainval_splits():
    config = apply_mini_overrides(stock_config())

    assert config.train.trajdata_source_train == ["nusc_mini"]
    assert config.train.trajdata_source_valid == ["nusc_mini"]
    assert config.train.trajdata_data_dirs == {"nusc_mini": "data/nuscenes"}
    assert "nusc_trainval" not in config.train.trajdata_data_dirs
    assert config.train.trajdata_cache_location == "data/cache"
    assert config.train.rollout.enabled is False
    assert config.train.training.num_steps == MINI_TRAIN.num_steps
    assert config.train.training.batch_size == MINI_TRAIN.batch_size
    assert config.train.training.num_data_workers == 1
    assert config.train.validation.batch_size == MINI_TRAIN.batch_size
    assert config.train.validation.num_data_workers == 1
    assert config.train.validation.every_n_steps == 500
    assert config.train.save.every_n_steps == MINI_TRAIN.num_steps
    assert config.algo.name == "flow"
    assert config.algo.horizon == 52
    assert config.algo.future_num_frames == 52
    assert config.algo.history_num_frames == 30
    assert config.algo.history_num_frames_ego == 30
    assert config.algo.history_num_frames_agents == 30
    assert config.algo.step_time == 0.1
    assert config.train.datamodule_class == "PassUnifiedDataModule"
    assert config.algo.diffuser_model_arch == "TemporalMapUnet"
    assert config.train.rollout.every_n_steps == 10000


def test_one_changed_field_leaves_the_other_defaults():
    config = apply_mini_overrides(stock_config(), replace(MINI_TRAIN, horizon=8))

    assert config.algo.horizon == 8
    assert config.algo.future_num_frames == 8
    assert config.train.trajdata_source_train == ["nusc_mini"]
    assert config.algo.history_num_frames == MINI_TRAIN.history_num_frames
    assert config.train.training.num_steps == MINI_TRAIN.num_steps
    assert MINI_TRAIN.horizon == 52


def test_a_replaced_settings_object_is_applied_verbatim():
    settings = replace(
        MINI_TRAIN,
        train_sources=("nusc_mini-holdout", "nusc_trainval-train"),
        data_dir="data/other",
        cache_location="data/other_cache",
        horizon=20,
        history_num_frames=10,
        step_time=0.2,
        num_steps=50,
        batch_size=2,
        num_data_workers=0,
        rollout_enabled=True,
        algo_name="flow_trial",
        save_every_n_steps=10,
    )
    config = apply_mini_overrides(stock_config(), settings)

    assert config.train.trajdata_source_train == [
        "nusc_mini-holdout",
        "nusc_trainval-train",
    ]
    assert config.train.trajdata_source_valid == config.train.trajdata_source_train
    assert config.train.trajdata_data_dirs == {
        "nusc_mini": "data/other",
        "nusc_trainval": "data/other",
    }
    assert config.train.trajdata_cache_location == "data/other_cache"
    assert config.train.training.num_steps == 50
    assert config.train.training.batch_size == 2
    assert config.train.training.num_data_workers == 0
    assert config.train.validation.batch_size == 2
    assert config.train.validation.num_data_workers == 0
    assert config.train.rollout.enabled is True
    assert config.train.save.every_n_steps == 10
    assert config.algo.name == "flow_trial"
    assert config.algo.horizon == 20
    assert config.algo.future_num_frames == 20
    assert config.algo.history_num_frames == 10
    assert config.algo.history_num_frames_ego == 10
    assert config.algo.history_num_frames_agents == 10
    assert config.algo.step_time == 0.2


def test_omitted_checkpoint_interval_follows_the_step_cap():
    settings = replace(MINI_TRAIN, num_steps=40, save_every_n_steps=None)
    config = apply_mini_overrides(stock_config(), settings)
    assert config.train.save.every_n_steps == 40
    assert settings.checkpoint_every == 40


def test_applied_lists_and_dicts_are_not_shared_with_the_settings():
    settings = replace(MINI_TRAIN, train_sources=("nusc_mini",))
    first = apply_mini_overrides(stock_config(), settings)
    first.train.trajdata_source_train.append("nusc_trainval-train")
    first.train.trajdata_data_dirs["nusc_test"] = "somewhere"
    second = apply_mini_overrides(stock_config(), settings)

    assert settings.train_sources == ("nusc_mini",)
    assert second.train.trajdata_source_train == ["nusc_mini"]
    assert second.train.trajdata_data_dirs == {"nusc_mini": settings.data_dir}
    assert first.train.trajdata_source_train is not second.train.trajdata_source_train


def test_apply_returns_the_same_config():
    config = stock_config()
    assert apply_mini_overrides(config) is config


def test_applying_twice_matches_applying_once():
    once = apply_mini_overrides(stock_config())
    twice = apply_mini_overrides(apply_mini_overrides(stock_config()))
    assert once.train.trajdata_source_train == twice.train.trajdata_source_train
    assert once.train.trajdata_data_dirs == twice.train.trajdata_data_dirs
    assert once.algo.horizon == twice.algo.horizon
    assert once.train.training.num_steps == twice.train.training.num_steps


def test_a_list_of_sources_is_stored_as_a_tuple():
    settings = MiniTrainSettings(train_sources=["nusc_mini", "nusc_trainval-val"])
    config = apply_mini_overrides(stock_config(), settings)

    assert settings.train_sources == ("nusc_mini", "nusc_trainval-val")
    assert config.train.trajdata_source_train == ["nusc_mini", "nusc_trainval-val"]
    assert config.train.trajdata_data_dirs == {
        "nusc_mini": MINI_TRAIN.data_dir,
        "nusc_trainval": MINI_TRAIN.data_dir,
    }


def test_dataset_id_strips_the_split_suffix():
    assert dataset_id("nusc_mini") == "nusc_mini"
    assert dataset_id("nusc_trainval-train") == "nusc_trainval"
    assert dataset_id("nusc_trainval-train_val") == "nusc_trainval"


def test_settings_cannot_be_mutated():
    with pytest.raises(FrozenInstanceError):
        MINI_TRAIN.horizon = 8


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"train_sources": ()}, "at least one"),
        ({"train_sources": ("",)}, "at least one"),
        ({"train_sources": "nusc_mini"}, "sequence"),
        ({"data_dir": "  "}, "data_dir"),
        ({"cache_location": ""}, "cache_location"),
        ({"algo_name": ""}, "algo_name"),
        ({"wrapper_module": " "}, "wrapper_module"),
        ({"wrapper_class": ""}, "wrapper_class"),
        ({"config_name": ""}, "config_name"),
        ({"experiment_name": " "}, "experiment_name"),
        ({"output_dir": ""}, "output_dir"),
        ({"debug": 0}, "bool"),
        ({"horizon": 0}, "horizon"),
        ({"horizon": True}, "horizon"),
        ({"history_num_frames": -1}, "history_num_frames"),
        ({"num_steps": 0}, "num_steps"),
        ({"batch_size": 0}, "batch_size"),
        ({"num_data_workers": -1}, "num_data_workers"),
        ({"num_data_workers": True}, "num_data_workers"),
        ({"step_time": 0}, "step_time"),
        ({"step_time": -0.1}, "step_time"),
        ({"rollout_enabled": 0}, "bool"),
        ({"save_every_n_steps": 0}, "save_every_n_steps"),
        ({"resume_from": ""}, "resume_from"),
        ({"resume_from": "  "}, "resume_from"),
        ({"resume_from": 1}, "resume_from"),
    ],
)
def test_invalid_settings_are_rejected(kwargs, message):
    with pytest.raises((TypeError, ValueError), match=message):
        MiniTrainSettings(**{**_defaults(), **kwargs})


def test_a_plain_dict_is_not_accepted_as_settings():
    with pytest.raises(TypeError, match="MiniTrainSettings"):
        apply_mini_overrides(stock_config(), {"horizon": 8})


def _defaults():
    return {
        "train_sources": MINI_TRAIN.train_sources,
        "valid_sources": MINI_TRAIN.valid_sources,
        "data_dir": MINI_TRAIN.data_dir,
        "cache_location": MINI_TRAIN.cache_location,
        "horizon": MINI_TRAIN.horizon,
        "history_num_frames": MINI_TRAIN.history_num_frames,
        "step_time": MINI_TRAIN.step_time,
        "num_steps": MINI_TRAIN.num_steps,
        "batch_size": MINI_TRAIN.batch_size,
        "num_data_workers": MINI_TRAIN.num_data_workers,
        "rollout_enabled": MINI_TRAIN.rollout_enabled,
        "algo_name": MINI_TRAIN.algo_name,
        "wrapper_module": MINI_TRAIN.wrapper_module,
        "wrapper_class": MINI_TRAIN.wrapper_class,
        "config_name": MINI_TRAIN.config_name,
        "experiment_name": MINI_TRAIN.experiment_name,
        "output_dir": MINI_TRAIN.output_dir,
        "debug": MINI_TRAIN.debug,
    }

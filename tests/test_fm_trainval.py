"""Tests for separate training and validation splits.

The mini settings leave validation unset, so both splits stay on nusc_mini.
CTG is not imported.
"""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_fm_train import (  # noqa: E402
    MINI_TRAIN,
    TRAINVAL,
    MiniTrainSettings,
    apply_mini_overrides,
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
    assert TRAINVAL.num_steps != 1200

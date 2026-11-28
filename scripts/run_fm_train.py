"""Smoke-training settings for the flow matching model.

``MINI_TRAIN`` is the only place to change a mini test run. Build a variant
with ``dataclasses.replace`` and pass it to ``apply_mini_overrides``. The
registered ``trajdata_nusc_diff`` config points both splits at nuScenes
trainval and stores the dataset root outside ``trajdata_data_dirs``, so
``train.py --dataset_path`` does not select the mini split.

This module does not import CTG. Later launch code has to import ``tbsim``
inside the function that starts training, not at import time.
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


def dataset_id(source):
    """Return the trajdata dataset key for one split name."""
    return source.split("-", 1)[0]


def _blank(value):
    return not isinstance(value, str) or value.strip() == ""


def _nonempty(name, value):
    if _blank(value):
        raise ValueError(f"{name} must be a non-empty string")


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _nonnegative_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _positive_number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{name} must be a positive number")


@dataclass(frozen=True)
class MiniTrainSettings:
    """Parameters applied onto one CTG experiment config.

    ``batch_size`` and ``num_data_workers`` are written to both the training
    and validation loaders. ``horizon`` is also written to
    ``future_num_frames``. ``history_num_frames`` is also written to the ego
    and neighbor history lengths. A checkpoint is saved every
    ``save_every_n_steps`` steps, or every ``num_steps`` when that field is
    left unset. ``sources`` names the trajdata splits. The dataset-directory
    key is the split name before the first hyphen, which is how trajdata
    names ``nusc_mini`` and ``nusc_trainval-train``.
    """

    sources: Tuple[str, ...] = ("nusc_mini",)
    data_dir: str = "data/nuscenes"
    cache_location: str = "data/cache"
    horizon: int = 52
    history_num_frames: int = 30
    step_time: float = 0.1
    num_steps: int = 300
    batch_size: int = 4
    num_data_workers: int = 1
    rollout_enabled: bool = False
    algo_name: str = "flow"
    save_every_n_steps: Optional[int] = None

    def __post_init__(self):
        sources = self.sources
        if isinstance(sources, str) or not isinstance(sources, Sequence):
            raise TypeError("sources must be a sequence of trajdata split names")
        sources = tuple(sources)
        if not sources or any(_blank(source) for source in sources):
            raise ValueError("sources must contain at least one split name")
        object.__setattr__(self, "sources", sources)

        _nonempty("data_dir", self.data_dir)
        _nonempty("cache_location", self.cache_location)
        _nonempty("algo_name", self.algo_name)
        _positive_int("horizon", self.horizon)
        _positive_int("history_num_frames", self.history_num_frames)
        _positive_int("num_steps", self.num_steps)
        _positive_int("batch_size", self.batch_size)
        _nonnegative_int("num_data_workers", self.num_data_workers)
        _positive_number("step_time", self.step_time)
        if not isinstance(self.rollout_enabled, bool):
            raise TypeError("rollout_enabled must be a bool")
        if self.save_every_n_steps is not None:
            _positive_int("save_every_n_steps", self.save_every_n_steps)

    @property
    def checkpoint_every(self):
        if self.save_every_n_steps is None:
            return self.num_steps
        return self.save_every_n_steps

    @property
    def data_dirs(self):
        return {dataset_id(source): self.data_dir for source in self.sources}


MINI_TRAIN = MiniTrainSettings()


def apply_mini_overrides(config, settings=None):
    """Write ``settings`` onto ``config`` and return the same object.

    The registered config is left untouched until this runs. Fields this
    function does not own, including the map encoder and the datamodule
    class, stay as they are.
    """
    if settings is None:
        settings = MINI_TRAIN
    if not isinstance(settings, MiniTrainSettings):
        raise TypeError("settings must be MiniTrainSettings")

    train = config.train
    algo = config.algo
    train.trajdata_source_train = list(settings.sources)
    train.trajdata_source_valid = list(settings.sources)
    train.trajdata_data_dirs = dict(settings.data_dirs)
    train.trajdata_cache_location = settings.cache_location
    train.training.batch_size = settings.batch_size
    train.training.num_steps = settings.num_steps
    train.training.num_data_workers = settings.num_data_workers
    train.validation.batch_size = settings.batch_size
    train.validation.num_data_workers = settings.num_data_workers
    train.rollout.enabled = settings.rollout_enabled
    train.save.every_n_steps = settings.checkpoint_every

    algo.name = settings.algo_name
    algo.horizon = settings.horizon
    algo.future_num_frames = settings.horizon
    algo.history_num_frames = settings.history_num_frames
    algo.history_num_frames_ego = settings.history_num_frames
    algo.history_num_frames_agents = settings.history_num_frames
    algo.step_time = settings.step_time
    return config

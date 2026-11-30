"""Smoke-training settings for the flow matching model.

``MINI_TRAIN`` is the only place to change a mini test run. Build a variant
with ``dataclasses.replace`` and pass it to ``apply_mini_overrides``. The
registered ``trajdata_nusc_diff`` config points both splits at nuScenes
trainval and stores the dataset root outside ``trajdata_data_dirs``, so
``train.py --dataset_path`` does not select the mini split.

``install_flow_factory`` patches CTG's algorithm factory before ``train.py``
runs. The class named by ``wrapper_class`` in ``wrapper_module`` is built when
the config's algorithm name matches ``algo_name``. That class has to accept
``algo_config``, ``modality_shapes``, and ``registered_name``.
``install_checkpoint_interval`` patches ``ModelCheckpoint`` before
``train.py`` loads. CTG's fixed callback is hardcoded at
``FIXED_CHECKPOINT_INTERVAL`` steps and does not keep a last file. The patch
points that callback at ``checkpoint_every`` and sets ``save_last``.
``install_resume`` patches ``Trainer.fit`` before ``train.py`` loads.
``resume_from`` is passed as ``ckpt_path`` when it names a checkpoint file.
An unset resume leaves ``fit`` unchanged. ``train.py`` does not accept
``--resume``, so that flag is removed before the training script sees it.

``main`` loads the wrapper, installs those patches, and points the registered
experiment config through ``apply_mini_overrides`` before it runs
``third_party/CTG/scripts/train.py``. ``config_name``, ``experiment_name``,
``output_dir``, and ``debug`` are the launch values. A command-line
``--config_name``, ``--config_file``, ``--name``, ``--output_dir``, or
``--debug`` replaces the matching default. ``--resume`` replaces
``resume_from``. ``--trainval`` selects ``TRAINVAL`` instead of
``MINI_TRAIN`` and is removed before ``train.py`` sees the arguments.

This module does not import CTG. The CTG factory and registry are imported
only when a launch does not pass those modules in.
"""

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

FACTORY_MODULE = "tbsim.algos.factory"
REGISTRY_MODULE = "tbsim.configs.registry"
TRAIN_SCRIPT = (
    Path(__file__).resolve().parents[1] / "third_party" / "CTG" / "scripts" / "train.py"
)
# The fixed callback in CTG's train.py. Other checkpoints already read the config.
FIXED_CHECKPOINT_INTERVAL = 10000
FIXED_CHECKPOINT_FILENAME = "iter{step}"
_MISSING = object()


def dataset_id(source):
    """Return the trajdata dataset key for one split name."""
    return source.split("-", 1)[0]


def _split_names(name, value):
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of trajdata split names")
    names = tuple(value)
    if not names or any(_blank(source) for source in names):
        raise ValueError(f"{name} must contain at least one split name")
    return names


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
    left unset. A set interval has to be shorter than ``num_steps``.
    ``train_sources`` names the trajdata training splits.
    ``valid_sources`` names the validation splits when it is set, and
    otherwise repeats ``train_sources``. The dataset-directory key is the
    split name before the first hyphen, which is how trajdata names
    ``nusc_mini`` and ``nusc_trainval-train``. ``wrapper_module`` and
    ``wrapper_class`` name the flow model the factory builds for ``algo_name``.
    ``config_name`` is the registered CTG experiment. ``experiment_name`` and
    ``output_dir`` are the smoke-run directory. ``debug`` adds ``--debug``
    when the command line does not already pass it. ``log_wandb`` is written
    onto the cloned training config. ``resume_from`` is a checkpoint file
    passed to ``Trainer.fit`` as ``ckpt_path``. Leave it unset to start
    a new run.
    """

    train_sources: Tuple[str, ...] = ("nusc_mini",)
    valid_sources: Optional[Tuple[str, ...]] = None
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
    wrapper_module: str = "scripts.flow_wrapper"
    wrapper_class: str = "FlowTrafficModel"
    config_name: str = "trajdata_nusc_diff"
    experiment_name: str = "fm_mini_smoke"
    output_dir: str = "runs/fm_mini"
    debug: bool = False
    log_wandb: bool = True
    save_every_n_steps: Optional[int] = None
    resume_from: Optional[str] = None

    def __post_init__(self):
        object.__setattr__(self, "train_sources", _split_names("train_sources", self.train_sources))
        if self.valid_sources is not None:
            object.__setattr__(
                self, "valid_sources", _split_names("valid_sources", self.valid_sources)
            )

        _nonempty("data_dir", self.data_dir)
        _nonempty("cache_location", self.cache_location)
        _nonempty("algo_name", self.algo_name)
        _nonempty("wrapper_module", self.wrapper_module)
        _nonempty("wrapper_class", self.wrapper_class)
        _nonempty("config_name", self.config_name)
        _nonempty("experiment_name", self.experiment_name)
        _nonempty("output_dir", self.output_dir)
        _positive_int("horizon", self.horizon)
        _positive_int("history_num_frames", self.history_num_frames)
        _positive_int("num_steps", self.num_steps)
        _positive_int("batch_size", self.batch_size)
        _nonnegative_int("num_data_workers", self.num_data_workers)
        _positive_number("step_time", self.step_time)
        if not isinstance(self.rollout_enabled, bool):
            raise TypeError("rollout_enabled must be a bool")
        if not isinstance(self.debug, bool):
            raise TypeError("debug must be a bool")
        if not isinstance(self.log_wandb, bool):
            raise TypeError("log_wandb must be a bool")
        if self.save_every_n_steps is not None:
            _positive_int("save_every_n_steps", self.save_every_n_steps)
            if self.save_every_n_steps >= self.num_steps:
                raise ValueError("save_every_n_steps must be shorter than num_steps")
        if self.resume_from is not None:
            _nonempty("resume_from", self.resume_from)

    @property
    def checkpoint_every(self):
        if self.save_every_n_steps is None:
            return self.num_steps
        return self.save_every_n_steps

    @property
    def validation_sources(self):
        if self.valid_sources is None:
            return self.train_sources
        return self.valid_sources

    @property
    def data_dirs(self):
        names = self.train_sources + self.validation_sources
        return {dataset_id(source): self.data_dir for source in names}


MINI_TRAIN = MiniTrainSettings()

# The step cap is this object's num_steps. Keep it under the released
# checkpoint's 70,000 iterations until the group raises that one field.
# save_every_n_steps is the checkpoint interval. Keep it shorter than the
# step cap and longer than the registered validation interval of 500.
TRAINVAL = MiniTrainSettings(
    train_sources=("nusc_trainval-train",),
    valid_sources=("nusc_trainval-val",),
    data_dir="data/nuscenes-trainval",
    horizon=52,
    history_num_frames=30,
    step_time=0.1,
    num_steps=5000,
    save_every_n_steps=1000,
    rollout_enabled=False,
    debug=False,
    log_wandb=False,
    experiment_name="fm_trainval",
    output_dir="runs/fm_trainval",
)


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
    train.trajdata_source_train = list(settings.train_sources)
    train.trajdata_source_valid = list(settings.validation_sources)
    train.trajdata_data_dirs = dict(settings.data_dirs)
    train.trajdata_cache_location = settings.cache_location
    train.training.batch_size = settings.batch_size
    train.training.num_steps = settings.num_steps
    train.training.num_data_workers = settings.num_data_workers
    train.validation.batch_size = settings.batch_size
    train.validation.num_data_workers = settings.num_data_workers
    train.rollout.enabled = settings.rollout_enabled
    train.save.every_n_steps = settings.checkpoint_every
    train.logging.log_wandb = settings.log_wandb

    algo.name = settings.algo_name
    algo.horizon = settings.horizon
    algo.future_num_frames = settings.horizon
    algo.history_num_frames = settings.history_num_frames
    algo.history_num_frames_ego = settings.history_num_frames
    algo.history_num_frames_agents = settings.history_num_frames
    algo.step_time = settings.step_time
    return config


class FlowWrapperMissing(ImportError):
    """The flow algorithm cannot be built because its wrapper is not available."""


def load_wrapper(settings=None):
    """Return the wrapper class named by ``settings``.

    A missing wrapper module or class raises ``FlowWrapperMissing`` and the
    message names that module. An import error raised from inside the module
    is left unchanged.
    """
    if settings is None:
        settings = MINI_TRAIN
    if not isinstance(settings, MiniTrainSettings):
        raise TypeError("settings must be MiniTrainSettings")
    try:
        module = importlib.import_module(settings.wrapper_module)
    except ModuleNotFoundError as exc:
        if _wrapper_itself_missing(exc, settings.wrapper_module):
            raise FlowWrapperMissing(_missing_wrapper_message(settings)) from exc
        raise
    try:
        return getattr(module, settings.wrapper_class)
    except AttributeError as exc:
        raise FlowWrapperMissing(_missing_class_message(settings)) from exc


def install_flow_factory(factory_module=None, settings=None):
    """Point ``algo_factory`` at the flow wrapper and return a restore function.

    Pass ``factory_module`` in tests. The default imports CTG's factory, so
    call this before ``train.py`` runs and do not call it at import time.
    Names other than ``settings.algo_name`` keep the factory's original
    behavior. Installing again replaces the previous patch instead of stacking.
    """
    if settings is None:
        settings = MINI_TRAIN
    if not isinstance(settings, MiniTrainSettings):
        raise TypeError("settings must be MiniTrainSettings")
    if factory_module is None:
        factory_module = importlib.import_module(FACTORY_MODULE)

    current = factory_module.algo_factory
    original = getattr(current, "__wrapped_factory__", current)

    def algo_factory(config, modality_shapes):
        if config.algo.name != settings.algo_name:
            return original(config, modality_shapes)
        return build_wrapper(load_wrapper(settings), config, modality_shapes)

    algo_factory.__wrapped_factory__ = original
    factory_module.algo_factory = algo_factory

    def restore():
        factory_module.algo_factory = original

    return restore


def build_wrapper(wrapper_cls, config, modality_shapes):
    """Build the wrapper with the arguments CTG passes to its diffuser."""
    return wrapper_cls(
        algo_config=config.algo,
        modality_shapes=modality_shapes,
        registered_name=config.registered_name,
    )


def _missing_wrapper_message(settings):
    return (
        f"{settings.wrapper_module} is not importable, so the "
        f"{settings.algo_name} algorithm cannot be built. Add "
        f"{settings.wrapper_class} to that module."
    )


def _missing_class_message(settings):
    return (
        f"{settings.wrapper_module} has no {settings.wrapper_class}, so the "
        f"{settings.algo_name} algorithm cannot be built."
    )


def _wrapper_itself_missing(exc, module_name):
    missing = getattr(exc, "name", None)
    if not isinstance(missing, str):
        return False
    return missing == module_name or module_name.startswith(missing + ".")


def install_checkpoint_interval(callbacks_module=None, settings=None):
    """Point CTG's fixed checkpoint callback at ``settings.checkpoint_every``.

    ``train.py`` constructs that callback with ``every_n_train_steps`` of
    ``FIXED_CHECKPOINT_INTERVAL`` and the filename ``iter{step}``. This
    replaces that interval, sets ``save_last``, and leaves every other
    ``ModelCheckpoint`` call unchanged. Installing again replaces the
    previous patch instead of stacking. Pass ``callbacks_module`` in tests.
    The default imports Lightning, so call this before ``train.py`` runs and
    do not call it at import time.
    """
    if settings is None:
        settings = MINI_TRAIN
    if not isinstance(settings, MiniTrainSettings):
        raise TypeError("settings must be MiniTrainSettings")
    if callbacks_module is None:
        import pytorch_lightning as pl

        callbacks_module = pl.callbacks

    current = callbacks_module.ModelCheckpoint
    original = getattr(current, "__wrapped_checkpoint__", current)

    def ModelCheckpoint(*args, **kwargs):
        if _is_fixed_checkpoint(kwargs):
            kwargs = dict(kwargs)
            kwargs["every_n_train_steps"] = settings.checkpoint_every
            kwargs["save_last"] = True
        return original(*args, **kwargs)

    ModelCheckpoint.__wrapped_checkpoint__ = original
    callbacks_module.ModelCheckpoint = ModelCheckpoint

    def restore():
        callbacks_module.ModelCheckpoint = original

    return restore


def _is_fixed_checkpoint(kwargs):
    return (
        kwargs.get("filename") == FIXED_CHECKPOINT_FILENAME
        and kwargs.get("every_n_train_steps") == FIXED_CHECKPOINT_INTERVAL
    )


def install_resume(trainer_module=None, resume_from=None):
    """Pass ``resume_from`` into ``Trainer.fit`` as ``ckpt_path``.

    Lightning 1.8 resumes from ``fit(..., ckpt_path=...)``. CTG calls
    ``fit`` without that argument. An unset resume does not add it. A path
    already passed by the caller is left unchanged. Installing again
    replaces the previous patch instead of stacking. Pass
    ``trainer_module`` in tests. The default imports Lightning, so call
    this before ``train.py`` runs and do not call it at import time.
    """
    if resume_from is not None:
        _nonempty("resume_from", resume_from)
    if trainer_module is None:
        import pytorch_lightning as pl

        trainer_module = pl

    current = trainer_module.Trainer.fit
    original = getattr(current, "__wrapped_fit__", current)

    def fit(self, *args, **kwargs):
        if resume_from is not None and "ckpt_path" not in kwargs:
            kwargs = dict(kwargs)
            kwargs["ckpt_path"] = resume_from
        return original(self, *args, **kwargs)

    fit.__wrapped_fit__ = original
    trainer_module.Trainer.fit = fit

    def restore():
        trainer_module.Trainer.fit = original

    return restore


def select_settings(user_args, settings=None):
    """Return ``user_args`` without ``--trainval``, and the settings to launch.

    The flag selects ``TRAINVAL``. Without it, an omitted settings object is
    ``MINI_TRAIN``. ``train.py`` rejects unknown arguments, so the flag is
    removed here. It does not take a value.
    """
    if settings is not None and not isinstance(settings, MiniTrainSettings):
        raise TypeError("settings must be MiniTrainSettings")
    args = list(user_args)
    if _pop_switch(args, "--trainval"):
        if settings is not None:
            raise ValueError("--trainval cannot be combined with another settings object")
        return args, TRAINVAL
    if settings is None:
        settings = MINI_TRAIN
    return args, settings


def take_resume(user_args, settings):
    """Return ``user_args`` without ``--resume``, and the checkpoint path.

    The command-line path wins. An omitted flag uses ``settings.resume_from``,
    which is ``None`` when the launch is a new run. ``train.py`` rejects
    unknown arguments, so the flag has to be removed here.
    """
    if not isinstance(settings, MiniTrainSettings):
        raise TypeError("settings must be MiniTrainSettings")
    args = list(user_args)
    value = _pop_flag(args, "--resume")
    if value is _MISSING:
        return args, settings.resume_from
    if _blank(value):
        raise ValueError("--resume needs a value")
    if _option_present(args, "--resume"):
        raise ValueError("--resume can be set once")
    return args, value


def install_config_override(registry_module=None, settings=None):
    """Return registered configs with the mini settings applied.

    The registry's own function is called first, which clones the stored
    experiment, and the clone is then overwritten. Installing again replaces
    the previous patch instead of stacking.
    """
    if settings is None:
        settings = MINI_TRAIN
    if not isinstance(settings, MiniTrainSettings):
        raise TypeError("settings must be MiniTrainSettings")
    if registry_module is None:
        registry_module = importlib.import_module(REGISTRY_MODULE)

    current = registry_module.get_registered_experiment_config
    original = getattr(current, "__wrapped_registry__", current)

    def get_registered_experiment_config(registered_name):
        return apply_mini_overrides(original(registered_name), settings)

    get_registered_experiment_config.__wrapped_registry__ = original
    registry_module.get_registered_experiment_config = get_registered_experiment_config

    def restore():
        registry_module.get_registered_experiment_config = original

    return restore


def build_train_argv(user_args, settings=None, train_script=None):
    """Return the argument vector for CTG's ``train.py``.

    Values already present on ``user_args`` are kept. Missing launch values
    come from ``settings``. Other arguments are forwarded unchanged.
    """
    if settings is None:
        settings = MINI_TRAIN
    if not isinstance(settings, MiniTrainSettings):
        raise TypeError("settings must be MiniTrainSettings")
    if train_script is None:
        train_script = TRAIN_SCRIPT
    args = list(user_args)
    additions = []
    has_config = _provided(args, "--config_name") or _provided(args, "--config_file")
    if not has_config:
        additions.extend(["--config_name", settings.config_name])
    if not _provided(args, "--name"):
        additions.extend(["--name", settings.experiment_name])
    if not _provided(args, "--output_dir"):
        additions.extend(["--output_dir", settings.output_dir])
    if settings.debug and not _option_present(args, "--debug"):
        additions.append("--debug")
    return [str(train_script), *args, *additions]


def run_train_script(argv):
    """Run CTG's training script with ``argv`` without importing it here first."""
    import runpy

    previous = sys.argv
    sys.argv = list(argv)
    try:
        runpy.run_path(str(argv[0]), run_name="__main__")
    finally:
        sys.argv = previous


def main(
    argv=None,
    settings=None,
    factory_module=None,
    registry_module=None,
    callbacks_module=None,
    trainer_module=None,
    runner=None,
    train_script=None,
):
    """Launch one smoke training run.

    ``argv`` is the list of arguments after this script's name. The wrapper
    is loaded before the patches, and the patches are installed before the
    training script is loaded. A missing wrapper prints its message and
    returns 1 without starting training. A resume path that is not a file
    returns 1 before the runner. Pass ``runner`` to receive the argument
    vector instead of executing ``train.py``.
    """
    if settings is not None and not isinstance(settings, MiniTrainSettings):
        raise TypeError("settings must be MiniTrainSettings")
    user_args = list(sys.argv[1:] if argv is None else argv)
    script = TRAIN_SCRIPT if train_script is None else Path(train_script)
    if not script.is_file():
        print(
            f"{script} is missing. Run bash scripts/setup.sh from the repo root.",
            file=sys.stderr,
        )
        return 1
    try:
        user_args, settings = select_settings(user_args, settings)
        user_args, resume_from = take_resume(user_args, settings)
        train_argv = build_train_argv(user_args, settings, script)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    restore_factory = None
    restore_registry = None
    restore_checkpoints = None
    restore_trainer = None
    try:
        load_wrapper(settings)
        restore_factory = install_flow_factory(factory_module, settings)
        restore_registry = install_config_override(registry_module, settings)
        restore_checkpoints = install_checkpoint_interval(callbacks_module, settings)
        restore_trainer = install_resume(trainer_module, resume_from)
        if resume_from is not None and not Path(resume_from).is_file():
            print(
                f"{resume_from} is missing. Pass the path to a checkpoint file.",
                file=sys.stderr,
            )
            return 1
        if runner is None:
            run_train_script(train_argv)
        else:
            runner(train_argv)
    except FlowWrapperMissing as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        if restore_trainer is not None:
            restore_trainer()
        if restore_checkpoints is not None:
            restore_checkpoints()
        if restore_registry is not None:
            restore_registry()
        if restore_factory is not None:
            restore_factory()
    return 0


def _pop_switch(args, flag):
    prefix = flag + "="
    found = False
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == flag:
            if found:
                raise ValueError(f"{flag} can be set once")
            del args[index]
            found = True
            continue
        if arg.startswith(prefix):
            raise ValueError(f"{flag} does not take a value")
        index += 1
    return found


def _pop_flag(args, flag):
    prefix = flag + "="
    for index, arg in enumerate(args):
        if arg == flag:
            if index + 1 >= len(args) or str(args[index + 1]).startswith("--"):
                raise ValueError(f"{flag} needs a value")
            value = args[index + 1]
            del args[index:index + 2]
            return value
        if arg.startswith(prefix):
            value = arg[len(prefix):]
            if value == "":
                raise ValueError(f"{flag} needs a value")
            del args[index]
            return value
    return _MISSING


def _option_present(args, option):
    prefix = option + "="
    return any(arg == option or arg.startswith(prefix) for arg in args)


def _flag_value(args, flag):
    prefix = flag + "="
    for index, arg in enumerate(args):
        if arg == flag:
            if index + 1 >= len(args) or str(args[index + 1]).startswith("--"):
                raise ValueError(f"{flag} needs a value")
            return args[index + 1]
        if arg.startswith(prefix):
            value = arg[len(prefix):]
            if value == "":
                raise ValueError(f"{flag} needs a value")
            return value
    return _MISSING


def _provided(args, flag):
    return _flag_value(args, flag) is not _MISSING


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for the smoke-training launcher.

Training is never started. CTG is not imported.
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
    FACTORY_MODULE,
    MINI_TRAIN,
    REGISTRY_MODULE,
    TRAIN_SCRIPT,
    build_train_argv,
    install_config_override,
    main,
    run_train_script,
)
from tests.test_fm_train_config import stock_config  # noqa: E402


def factory_module(known=("diffuser",)):
    def algo_factory(experiment, modality_shapes):
        if experiment.algo.name not in known:
            raise NotImplementedError(experiment.algo.name)
        return ("original", experiment.algo.name, modality_shapes)

    return SimpleNamespace(algo_factory=algo_factory)


def registry_of(stored):
    def get_registered_experiment_config(name):
        get_registered_experiment_config.calls.append(name)
        return copy.deepcopy(stored)

    get_registered_experiment_config.calls = []
    return SimpleNamespace(get_registered_experiment_config=get_registered_experiment_config)


def write_wrapper(directory, source):
    package = directory / "flow_probe_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "wrapper.py").write_text(source)
    return "flow_probe_pkg.wrapper"


def script_file(directory):
    path = directory / "train.py"
    path.write_text("# stand-in\n")
    return path


@pytest.fixture
def probe(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    for name in list(sys.modules):
        if name == "flow_probe_pkg" or name.startswith("flow_probe_pkg."):
            del sys.modules[name]


def wrapper_settings(directory, **changes):
    module_name = write_wrapper(
        directory,
        "\n".join(
            [
                "class FlowTrafficModel:",
                "    def __init__(self, algo_config, modality_shapes, registered_name):",
                "        self.algo_config = algo_config",
                "        self.modality_shapes = modality_shapes",
                "        self.registered_name = registered_name",
            ]
        ),
    )
    return replace(MINI_TRAIN, wrapper_module=module_name, **changes)


def test_train_script_points_at_the_ctg_trainer():
    assert TRAIN_SCRIPT.parts[-4:] == ("third_party", "CTG", "scripts", "train.py")


def test_default_argv_uses_the_smoke_settings():
    argv = build_train_argv([], train_script="train.py")
    assert argv == [
        "train.py",
        "--config_name",
        MINI_TRAIN.config_name,
        "--name",
        MINI_TRAIN.experiment_name,
        "--output_dir",
        MINI_TRAIN.output_dir,
    ]
    assert "--debug" not in argv
    assert MINI_TRAIN.config_name == "trajdata_nusc_diff"
    assert MINI_TRAIN.experiment_name == "fm_mini_smoke"
    assert MINI_TRAIN.output_dir == "runs/fm_mini"


def test_one_settings_change_changes_only_that_argument():
    settings = replace(MINI_TRAIN, experiment_name="fm_short")
    argv = build_train_argv([], settings, train_script="train.py")
    assert argv[argv.index("--name") + 1] == "fm_short"
    assert argv[argv.index("--output_dir") + 1] == MINI_TRAIN.output_dir
    assert argv[argv.index("--config_name") + 1] == MINI_TRAIN.config_name


def test_command_line_values_replace_the_defaults():
    argv = build_train_argv(
        ["--name", "from_cli", "--output_dir=other/out", "--debug", "--wandb_project_name", "demo"],
        train_script="train.py",
    )
    assert argv == [
        "train.py",
        "--name",
        "from_cli",
        "--output_dir=other/out",
        "--debug",
        "--wandb_project_name",
        "demo",
        "--config_name",
        MINI_TRAIN.config_name,
    ]


def test_equals_form_and_debug_are_not_duplicated():
    settings = replace(MINI_TRAIN, debug=True)
    argv = build_train_argv(
        ["--name=from_cli", "--output_dir", "other/out", "--debug"],
        settings,
        train_script="train.py",
    )
    assert argv.count("--debug") == 1
    assert "--name" not in argv
    assert "--name=from_cli" in argv
    assert argv[argv.index("--output_dir") + 1] == "other/out"
    assert "runs/fm_mini" not in argv


def test_debug_from_settings_is_added_once():
    argv = build_train_argv([], replace(MINI_TRAIN, debug=True), train_script="train.py")
    assert argv.count("--debug") == 1


def test_config_file_suppresses_the_default_config_name():
    argv = build_train_argv(
        ["--config_file", "configs/smoke.json", "--dataset_path", "somewhere"],
        train_script="train.py",
    )
    assert "--config_name" not in argv
    assert argv[argv.index("--config_file") + 1] == "configs/smoke.json"
    assert argv[argv.index("--dataset_path") + 1] == "somewhere"
    assert argv[argv.index("--name") + 1] == MINI_TRAIN.experiment_name


@pytest.mark.parametrize(
    "args",
    [
        ["--name"],
        ["--name", "--debug"],
        ["--output_dir="],
        ["--config_file", "--name", "kept"],
        ["--config_name="],
    ],
)
def test_a_flag_without_a_value_is_rejected(args):
    with pytest.raises(ValueError, match="needs a value"):
        build_train_argv(args, train_script="train.py")


def test_a_flag_without_a_value_exits_before_training(tmp_path, capsys):
    called = []
    code = main(
        argv=["--output_dir"],
        runner=called.append,
        train_script=script_file(tmp_path),
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
    )
    assert code == 1
    assert called == []
    assert "needs a value" in capsys.readouterr().err


def test_missing_training_script_exits_before_the_wrapper(capsys):
    called = []
    code = main(
        argv=[],
        settings=replace(MINI_TRAIN, wrapper_module="team.missing_flow"),
        runner=called.append,
        train_script=Path("missing") / "train.py",
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
    )
    assert code == 1
    assert called == []
    error = capsys.readouterr().err
    assert "setup.sh" in error
    assert "team.missing_flow" not in error


def test_missing_wrapper_exits_before_the_runner(tmp_path, capsys):
    factory = factory_module()
    registry = registry_of(stock_config())
    original_factory = factory.algo_factory
    original_registry = registry.get_registered_experiment_config
    called = []
    code = main(
        argv=[],
        settings=replace(MINI_TRAIN, wrapper_module="team.missing_flow", wrapper_class="CustomModel"),
        factory_module=factory,
        registry_module=registry,
        runner=called.append,
        train_script=script_file(tmp_path),
    )
    assert code == 1
    assert called == []
    assert factory.algo_factory is original_factory
    assert registry.get_registered_experiment_config is original_registry
    error = capsys.readouterr().err
    assert "team.missing_flow" in error
    assert "CustomModel" in error
    assert "setup.sh" not in error


def test_missing_class_exits_before_the_runner(probe, capsys):
    module_name = write_wrapper(probe, "VALUE = 1\n")
    called = []
    code = main(
        argv=[],
        settings=replace(MINI_TRAIN, wrapper_module=module_name, wrapper_class="CustomModel"),
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
        runner=called.append,
        train_script=script_file(probe),
    )
    assert code == 1
    assert called == []
    assert "CustomModel" in capsys.readouterr().err


def test_an_import_error_inside_the_wrapper_does_not_start_training(probe):
    module_name = write_wrapper(probe, "import this_dependency_is_not_installed_xyz\n")
    called = []
    factory = factory_module()
    original = factory.algo_factory
    with pytest.raises(ModuleNotFoundError, match="this_dependency_is_not_installed_xyz"):
        main(
            argv=[],
            settings=replace(MINI_TRAIN, wrapper_module=module_name),
            factory_module=factory,
            registry_module=registry_of(stock_config()),
            runner=called.append,
            train_script=script_file(probe),
        )
    assert called == []
    assert factory.algo_factory is original


def test_runner_sees_patches_and_the_mini_config_before_training(probe):
    stored = stock_config()
    factory = factory_module()
    registry = registry_of(stored)
    settings = wrapper_settings(
        probe,
        train_sources=("nusc_mini",),
        horizon=8,
        num_steps=40,
        algo_name="flow_trial",
        config_name="custom_config",
        experiment_name="fm_trial",
        output_dir="runs/trial",
        debug=True,
    )
    seen = {}

    def runner(argv):
        seen["factory_first"] = hasattr(factory.algo_factory, "__wrapped_factory__")
        seen["registry_first"] = hasattr(
            registry.get_registered_experiment_config, "__wrapped_registry__"
        )
        config_name = argv[argv.index("--config_name") + 1]
        seen["config"] = registry.get_registered_experiment_config(config_name)
        seen["argv"] = argv
        seen["flow"] = factory.algo_factory(
            SimpleNamespace(algo=seen["config"].algo, registered_name=config_name),
            {"map": (1,)},
        )
        seen["other"] = factory.algo_factory(
            SimpleNamespace(algo=SimpleNamespace(name="diffuser"), registered_name=config_name),
            {"map": (1,)},
        )

    code = main(
        argv=["--dataset_path", "ignored"],
        settings=settings,
        factory_module=factory,
        registry_module=registry,
        runner=runner,
        train_script=script_file(probe),
    )

    assert code == 0
    assert seen["factory_first"] is True
    assert seen["registry_first"] is True
    assert registry.get_registered_experiment_config.calls == ["custom_config"]
    config = seen["config"]
    assert config.train.trajdata_source_train == ["nusc_mini"]
    assert config.train.trajdata_source_valid == ["nusc_mini"]
    assert config.train.trajdata_data_dirs == {"nusc_mini": settings.data_dir}
    assert config.train.trajdata_cache_location == settings.cache_location
    assert config.train.training.num_steps == 40
    assert config.train.rollout.enabled is False
    assert config.algo.name == "flow_trial"
    assert config.algo.horizon == 8
    assert config.algo.future_num_frames == 8
    assert config.algo.step_time == settings.step_time
    assert config.train.datamodule_class == "PassUnifiedDataModule"
    assert stored.train.trajdata_source_train == [
        "nusc_trainval-train",
        "nusc_trainval-train_val",
    ]
    assert stored.algo.horizon == 10
    assert type(seen["flow"]).__name__ == settings.wrapper_class
    assert seen["flow"].algo_config is config.algo
    assert seen["other"][0] == "original"
    assert seen["argv"][0] == str(script_file(probe))
    assert "--dataset_path" in seen["argv"]
    assert seen["argv"][seen["argv"].index("--name") + 1] == "fm_trial"
    assert seen["argv"][seen["argv"].index("--output_dir") + 1] == "runs/trial"
    assert "--debug" in seen["argv"]
    assert not hasattr(factory.algo_factory, "__wrapped_factory__")
    assert not hasattr(registry.get_registered_experiment_config, "__wrapped_registry__")


def test_a_second_fetch_is_still_the_mini_override(probe):
    stored = stock_config()
    registry = registry_of(stored)
    seen = []

    def runner(argv):
        for _ in range(2):
            seen.append(registry.get_registered_experiment_config(MINI_TRAIN.config_name))

    main(
        argv=[],
        settings=wrapper_settings(probe),
        factory_module=factory_module(),
        registry_module=registry,
        runner=runner,
        train_script=script_file(probe),
    )
    assert seen[0] is not seen[1]
    assert seen[0].train.trajdata_source_train == ["nusc_mini"]
    assert seen[1].algo.horizon == MINI_TRAIN.horizon
    assert stored.algo.name == "diffuser"


def test_user_config_name_is_the_one_requested(probe):
    registry = registry_of(stock_config())

    def runner(argv):
        name = argv[argv.index("--config_name") + 1]
        registry.get_registered_experiment_config(name)

    main(
        argv=["--config_name", "another_experiment"],
        settings=wrapper_settings(probe, config_name="not_used"),
        factory_module=factory_module(),
        registry_module=registry,
        runner=runner,
        train_script=script_file(probe),
    )
    assert registry.get_registered_experiment_config.calls == ["another_experiment"]


def test_unknown_config_name_restores_the_patches(probe):
    factory = factory_module()
    original_factory = factory.algo_factory

    def missing(name):
        raise KeyError(name)

    registry = SimpleNamespace(get_registered_experiment_config=missing)
    original_registry = registry.get_registered_experiment_config

    def runner(argv):
        registry.get_registered_experiment_config("missing_config")

    with pytest.raises(KeyError, match="missing_config"):
        main(
            argv=["--config_name", "missing_config"],
            settings=wrapper_settings(probe),
            factory_module=factory,
            registry_module=registry,
            runner=runner,
            train_script=script_file(probe),
        )
    assert factory.algo_factory is original_factory
    assert registry.get_registered_experiment_config is original_registry


def test_a_runner_failure_restores_the_patches(probe):
    factory = factory_module()
    registry = registry_of(stock_config())
    original_factory = factory.algo_factory
    original_registry = registry.get_registered_experiment_config

    def runner(argv):
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError, match="stopped"):
        main(
            argv=[],
            settings=wrapper_settings(probe),
            factory_module=factory,
            registry_module=registry,
            runner=runner,
            train_script=script_file(probe),
        )
    assert factory.algo_factory is original_factory
    assert registry.get_registered_experiment_config is original_registry


def test_a_failed_registry_patch_restores_the_factory(probe):
    factory = factory_module()
    original = factory.algo_factory
    called = []
    with pytest.raises(AttributeError):
        main(
            argv=[],
            settings=wrapper_settings(probe),
            factory_module=factory,
            registry_module=SimpleNamespace(),
            runner=called.append,
            train_script=script_file(probe),
        )
    assert called == []
    assert factory.algo_factory is original


def test_config_override_uses_the_latest_install():
    stored = stock_config()
    registry = registry_of(stored)
    install_config_override(registry, MINI_TRAIN)
    restore = install_config_override(registry, replace(MINI_TRAIN, horizon=9, num_steps=15))
    config = registry.get_registered_experiment_config("whatever")
    assert config.algo.horizon == 9
    assert config.algo.future_num_frames == 9
    assert config.train.training.num_steps == 15
    assert stored.algo.horizon == 10
    restore()
    assert registry.get_registered_experiment_config("whatever").algo.horizon == 10


def test_default_runner_loads_the_script_after_the_patches(probe, monkeypatch):
    factory = factory_module()
    registry = registry_of(stock_config())
    script = script_file(probe)
    original_factory = factory.algo_factory
    previous_argv = list(sys.argv)
    seen = {}

    def fake_run_path(path, run_name=None):
        seen["path"] = path
        seen["run_name"] = run_name
        seen["argv"] = list(sys.argv)
        seen["patched"] = hasattr(factory.algo_factory, "__wrapped_factory__")
        config = registry.get_registered_experiment_config(MINI_TRAIN.config_name)
        seen["sources"] = list(config.train.trajdata_source_train)

    monkeypatch.setattr("runpy.run_path", fake_run_path)
    code = main(
        argv=[],
        settings=wrapper_settings(probe),
        factory_module=factory,
        registry_module=registry,
        train_script=script,
    )
    assert code == 0
    assert seen["path"] == str(script)
    assert seen["run_name"] == "__main__"
    assert seen["patched"] is True
    assert seen["sources"] == ["nusc_mini"]
    assert seen["argv"][0] == str(script)
    assert seen["argv"][seen["argv"].index("--name") + 1] == MINI_TRAIN.experiment_name
    assert sys.argv == previous_argv
    assert factory.algo_factory is original_factory


def test_run_train_script_restores_argv_when_the_script_fails(monkeypatch):
    previous = list(sys.argv)

    def fake_run_path(path, run_name=None):
        assert sys.argv == ["train.py", "--name", "during"]
        raise RuntimeError("boom")

    monkeypatch.setattr("runpy.run_path", fake_run_path)
    with pytest.raises(RuntimeError, match="boom"):
        run_train_script(["train.py", "--name", "during"])
    assert sys.argv == previous


def test_default_imports_happen_before_the_runner(monkeypatch, probe):
    factory = factory_module()
    registry = registry_of(stock_config())
    settings = wrapper_settings(probe)
    events = []

    def fake_import(name, package=None):
        events.append(name)
        if name == FACTORY_MODULE:
            return factory
        if name == REGISTRY_MODULE:
            return registry
        if name == settings.wrapper_module:
            return SimpleNamespace(FlowTrafficModel=object)
        raise AssertionError(name)

    monkeypatch.setattr("scripts.run_fm_train.importlib.import_module", fake_import)

    def runner(argv):
        events.append("train")
        assert hasattr(factory.algo_factory, "__wrapped_factory__")
        assert hasattr(registry.get_registered_experiment_config, "__wrapped_registry__")

    code = main(
        argv=[],
        settings=settings,
        runner=runner,
        train_script=script_file(probe),
    )
    assert code == 0
    assert events.index(FACTORY_MODULE) < events.index("train")
    assert events.index(REGISTRY_MODULE) < events.index("train")
    assert events.index(settings.wrapper_module) < events.index(FACTORY_MODULE)


def test_passed_modules_skip_the_ctg_imports(monkeypatch, probe):
    events = []
    real_import = __import__("importlib").import_module
    settings = wrapper_settings(probe)

    def selective_import(name, package=None):
        events.append(name)
        if name in (FACTORY_MODULE, REGISTRY_MODULE):
            raise AssertionError(name)
        return real_import(name, package)

    monkeypatch.setattr("scripts.run_fm_train.importlib.import_module", selective_import)
    code = main(
        argv=[],
        settings=settings,
        factory_module=factory_module(),
        registry_module=registry_of(stock_config()),
        runner=lambda argv: None,
        train_script=script_file(probe),
    )
    assert code == 0
    assert events == [settings.wrapper_module]


def test_launch_does_not_import_tbsim(tmp_path):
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
            "            validation=SimpleNamespace(batch_size=1, num_data_workers=0),",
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
            "package = directory / 'flow_probe_pkg'",
            "package.mkdir()",
            "(package / '__init__.py').write_text('')",
            "(package / 'wrapper.py').write_text(",
            "    'class FlowTrafficModel:\\n    def __init__(self, **kwargs):\\n        pass\\n'",
            ")",
            "sys.path.insert(0, str(directory))",
            "from dataclasses import replace",
            "from scripts.run_fm_train import MINI_TRAIN, main",
            "settings = replace(MINI_TRAIN, wrapper_module='flow_probe_pkg.wrapper')",
            "status = main(argv=[], settings=settings, factory_module=factory,",
            "              registry_module=registry, runner=lambda argv: None,",
            "              train_script=script)",
            "if status != 0:",
            "    raise SystemExit(status)",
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


def test_settings_objects_are_required():
    with pytest.raises(TypeError, match="MiniTrainSettings"):
        build_train_argv([], settings={"debug": True}, train_script="train.py")
    with pytest.raises(TypeError, match="MiniTrainSettings"):
        install_config_override(registry_of(stock_config()), {"horizon": 4})
    with pytest.raises(TypeError, match="MiniTrainSettings"):
        main(argv=[], settings={"debug": True}, train_script=TRAIN_SCRIPT)

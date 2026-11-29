"""Tests for the flow algorithm factory hook.

The hook is given a stand-in factory. CTG is not imported.
"""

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
    FlowWrapperMissing,
    build_wrapper,
    install_flow_factory,
    load_wrapper,
)


class RecordingModel:
    def __init__(self, algo_config, modality_shapes, registered_name):
        self.algo_config = algo_config
        self.modality_shapes = modality_shapes
        self.registered_name = registered_name


def config(name, registered="trajdata_nusc_diff"):
    return SimpleNamespace(
        registered_name=registered,
        algo=SimpleNamespace(name=name),
    )


def factory_module(known=("diffuser",)):
    calls = []

    def algo_factory(experiment, modality_shapes):
        calls.append((experiment, modality_shapes))
        if experiment.algo.name not in known:
            raise NotImplementedError(experiment.algo.name)
        return ("original", experiment.algo.name, modality_shapes)

    return SimpleNamespace(algo_factory=algo_factory, calls=calls)


def write_wrapper(directory, source):
    package = directory / "flow_probe_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "wrapper.py").write_text(source)
    return "flow_probe_pkg.wrapper"


@pytest.fixture
def probe(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    for name in list(sys.modules):
        if name == "flow_probe_pkg" or name.startswith("flow_probe_pkg."):
            del sys.modules[name]


def test_installing_the_hook_does_not_import_tbsim():
    code = "\n".join(
        [
            "import sys",
            "from types import SimpleNamespace",
            "from scripts.run_fm_train import install_flow_factory, load_wrapper, FlowWrapperMissing, MINI_TRAIN",
            "from dataclasses import replace",
            "module = SimpleNamespace(algo_factory=lambda config, shapes: None)",
            "install_flow_factory(module)",
            "try:",
            "    load_wrapper(replace(MINI_TRAIN, wrapper_module='no.such.flow.wrapper'))",
            "except FlowWrapperMissing:",
            "    pass",
            "raise SystemExit('tbsim' in sys.modules)",
        ]
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_flow_builds_the_named_wrapper(probe):
    module_name = write_wrapper(
        probe,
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
    settings = replace(MINI_TRAIN, wrapper_module=module_name)
    module = factory_module()
    restore = install_flow_factory(module, settings)
    experiment = config(settings.algo_name, registered="trajdata_nusc_mini")
    shapes = {"map": (3, 224, 224)}

    built = module.algo_factory(experiment, shapes)

    assert type(built).__name__ == settings.wrapper_class
    assert built.algo_config is experiment.algo
    assert built.modality_shapes == shapes
    assert built.registered_name == "trajdata_nusc_mini"
    assert module.calls == []
    restore()


def test_other_algorithm_names_use_the_original_factory(probe):
    module_name = write_wrapper(probe, "class FlowTrafficModel:\n    pass\n")
    module = factory_module()
    install_flow_factory(module, replace(MINI_TRAIN, wrapper_module=module_name))
    shapes = {"image": (1,)}

    built = module.algo_factory(config("diffuser"), shapes)

    assert built == ("original", "diffuser", shapes)
    with pytest.raises(NotImplementedError, match="bc"):
        module.algo_factory(config("bc"), shapes)


def test_a_renamed_algorithm_is_the_only_name_that_builds_the_wrapper():
    module = factory_module(known=("diffuser", "flow"))
    # A missing module, so the test does not depend on scripts/flow_wrapper.py.
    settings = replace(MINI_TRAIN, algo_name="flow_trial", wrapper_module="no.such.flow.wrapper")
    install_flow_factory(module, settings)

    assert module.algo_factory(config("flow"), {}) == ("original", "flow", {})
    with pytest.raises(FlowWrapperMissing, match="flow_trial"):
        module.algo_factory(config("flow_trial"), {})


def test_missing_wrapper_names_the_module_from_the_settings():
    settings = replace(
        MINI_TRAIN,
        algo_name="custom_flow",
        wrapper_module="team.custom_flow",
        wrapper_class="CustomModel",
    )
    with pytest.raises(FlowWrapperMissing, match=r"team\.custom_flow") as caught:
        load_wrapper(settings)
    message = str(caught.value)
    assert settings.wrapper_class in message
    assert settings.algo_name in message


def test_missing_class_names_the_module_and_the_class(probe):
    module_name = write_wrapper(probe, "VALUE = 1\n")
    settings = replace(
        MINI_TRAIN,
        wrapper_module=module_name,
        wrapper_class="CustomModel",
        algo_name="custom_flow",
    )
    with pytest.raises(FlowWrapperMissing, match="CustomModel") as caught:
        load_wrapper(settings)
    assert module_name in str(caught.value)
    assert "custom_flow" in str(caught.value)


def test_an_import_error_inside_the_wrapper_is_not_rewritten(probe):
    module_name = write_wrapper(probe, "import this_dependency_is_not_installed_xyz\n")
    settings = replace(MINI_TRAIN, wrapper_module=module_name)
    with pytest.raises(ModuleNotFoundError, match="this_dependency_is_not_installed_xyz") as caught:
        load_wrapper(settings)
    assert not isinstance(caught.value, FlowWrapperMissing)


def test_a_syntax_error_in_the_wrapper_is_not_rewritten(probe):
    module_name = write_wrapper(probe, "def (\n")
    settings = replace(MINI_TRAIN, wrapper_module=module_name)
    with pytest.raises(SyntaxError):
        load_wrapper(settings)


def test_the_wrapper_is_not_loaded_for_another_algorithm():
    module = factory_module()
    install_flow_factory(module, replace(MINI_TRAIN, wrapper_module="no.such.flow.wrapper"))

    built = module.algo_factory(config("diffuser"), {"map": (1,)})

    assert built == ("original", "diffuser", {"map": (1,)})
    with pytest.raises(FlowWrapperMissing, match=r"no\.such\.flow\.wrapper"):
        module.algo_factory(config(MINI_TRAIN.algo_name), {})


def test_restore_returns_the_original_factory(probe):
    module_name = write_wrapper(
        probe,
        "class FlowTrafficModel:\n    def __init__(self, **kwargs):\n        self.kwargs = kwargs\n",
    )
    module = factory_module(known=("diffuser",))
    original = module.algo_factory
    restore = install_flow_factory(module, replace(MINI_TRAIN, wrapper_module=module_name))
    assert module.algo_factory is not original
    restore()
    assert module.algo_factory is original
    with pytest.raises(NotImplementedError, match="flow"):
        module.algo_factory(config(MINI_TRAIN.algo_name), {})


def test_installing_twice_does_not_stack_the_patch(probe):
    module_name = write_wrapper(
        probe,
        "\n".join(
            [
                "class FlowTrafficModel:",
                "    def __init__(self, algo_config, modality_shapes, registered_name):",
                "        self.algo_config = algo_config",
            ]
        ),
    )
    module = factory_module()
    settings = replace(MINI_TRAIN, wrapper_module=module_name)
    install_flow_factory(module, settings)
    restore = install_flow_factory(module, settings)

    built = module.algo_factory(config("flow"), {})
    diffuser = module.algo_factory(config("diffuser"), {"map": (2,)})

    assert type(built).__name__ == "FlowTrafficModel"
    assert diffuser == ("original", "diffuser", {"map": (2,)})
    restore()
    assert module.algo_factory(config("diffuser"), {})[0] == "original"


def test_default_install_imports_the_factory_module_when_called(monkeypatch):
    imported = []
    module = factory_module()

    def fake_import(name, package=None):
        imported.append(name)
        if name == FACTORY_MODULE:
            return module
        raise AssertionError(name)

    monkeypatch.setattr("scripts.run_fm_train.importlib.import_module", fake_import)
    restore = install_flow_factory()
    assert imported == [FACTORY_MODULE]
    assert module.algo_factory(config("diffuser"), {})[0] == "original"
    restore()


def test_build_wrapper_passes_the_config_objects_through():
    experiment = config("flow", registered="registered-name")
    shapes = {"history": (30, 2)}
    built = build_wrapper(RecordingModel, experiment, shapes)
    assert built.algo_config is experiment.algo
    assert built.modality_shapes is shapes
    assert built.registered_name == "registered-name"


def test_settings_must_be_the_settings_object():
    with pytest.raises(TypeError, match="MiniTrainSettings"):
        load_wrapper({"wrapper_module": "scripts.flow_wrapper"})
    with pytest.raises(TypeError, match="MiniTrainSettings"):
        install_flow_factory(factory_module(), {"algo_name": "flow"})

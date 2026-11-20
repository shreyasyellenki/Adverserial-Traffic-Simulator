#!/usr/bin/env python
"""Launch the IDM ego rollout with one added guidance cost.

The diffuser, the stock guidance already in the scene config, and the IDM ego
replacement all stay as they are in ``scripts/run_ctg_idm.py``. This script
adds ``ego_path_distance`` for one moving vehicle per scene. The weight is
``EGO_PATH_COST_WEIGHT`` when that variable is set, and 1 otherwise.

Run it from the repository root with the same arguments as ``scene_editor.py``.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ego_path_cost import (  # noqa: E402
    DEFAULT_WEIGHT,
    append_cost,
    choose_adversaries,
)
from scripts.run_ctg_idm import SCENE_EDITOR, install_adapter  # noqa: E402


def cost_weight(raw=None):
    if raw is None:
        raw = os.environ.get("EGO_PATH_COST_WEIGHT", "")
    if raw == "":
        return DEFAULT_WEIGHT
    return float(raw)


def _dataset_dt(env):
    dataset = getattr(env, "dataset", None)
    dt = getattr(dataset, "desired_dt", None)
    return 0.1 if dt is None else float(dt)


def apply_cost(env, guidance_config, example_batch, weight, dt):
    """Return the guidance config with this cost appended, and print the choice."""
    names = list(env.current_agent_names)
    choices = choose_adversaries(names, example_batch, dt)
    updated = append_cost(guidance_config, choices, weight, dt)
    for choice in choices:
        if choice.adversary_index is None:
            print(
                f"ego path cost: scene {choice.scene_index} has no moving vehicle, "
                "cost not applied"
            )
            continue
        print(
            f"ego path cost: scene {choice.scene_index} guides "
            f"{names[choice.adversary_index]} toward the ego path, "
            f"weight {float(weight):.3f}, distance {choice.distance_m:.2f} m"
        )
    return updated


def guided_rollout_with_cost(idm_rollout, weight):
    """Wrap the IDM rollout so ``set_guidance`` receives this cost too."""

    def guided_rollout(env, policy, policy_model, n_step_action=1, horizon=None, **kwargs):
        dt = _dataset_dt(env)
        original_set_guidance = policy_model.set_guidance

        def set_guidance(guidance_config, example_batch=None):
            if example_batch is None:
                return original_set_guidance(guidance_config, example_batch)
            updated = apply_cost(env, guidance_config, example_batch, weight, dt)
            return original_set_guidance(updated, example_batch)

        policy_model.set_guidance = set_guidance
        try:
            return idm_rollout(
                env,
                policy,
                policy_model,
                n_step_action=n_step_action,
                horizon=horizon,
                **kwargs,
            )
        finally:
            policy_model.set_guidance = original_set_guidance

    return guided_rollout


def install_guidance(weight):
    import tbsim.utils.scene_edit_utils as scene_edit_utils

    from scripts.ego_path_cost import register_cost

    register_cost()
    install_adapter()
    scene_edit_utils.guided_rollout = guided_rollout_with_cost(
        scene_edit_utils.guided_rollout, weight
    )


def main(argv=None):
    if not SCENE_EDITOR.is_file():
        print("third_party/CTG is missing. Run bash scripts/setup.sh from the repo root.", file=sys.stderr)
        return 1
    try:
        weight = cost_weight()
    except ValueError:
        print("EGO_PATH_COST_WEIGHT must be a number.", file=sys.stderr)
        return 1
    install_guidance(weight)
    print(
        f"IDM ego adapter is on. ego_path_distance weight is {weight:.3f}. "
        "The diffuser still controls every agent except the guided vehicle and the ego."
    )
    import runpy

    sys.argv = [str(SCENE_EDITOR), *(sys.argv[1:] if argv is None else argv[1:])]
    runpy.run_path(str(SCENE_EDITOR), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

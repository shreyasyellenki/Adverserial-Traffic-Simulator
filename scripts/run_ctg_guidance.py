#!/usr/bin/env python
"""Launch the IDM ego rollout with one added guidance cost.

The diffuser, the stock guidance already in the scene config, and the IDM ego
replacement all stay as they are in ``scripts/run_ctg_idm.py``. This script
adds ``ego_path_distance`` for one moving vehicle per scene. The weight is
``EGO_PATH_COST_WEIGHT`` when that variable is set, and 1 otherwise.

Run it from the repository root with the same arguments as ``scene_editor.py``.
Add ``--flow`` to load a Flow Matching checkpoint and profile its sampler.
Use ``--exclude-guided-from-collision`` to omit vehicle pairs involving the
guided car from the stock collision cost or ``--guided-collision-weight`` to
set their weight. Use ``--time-aligned-ego-path`` to
compare the guided car to the current IDM forecast at the same timestamps.
"""

import argparse
import math
import os
import runpy
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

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


def apply_cost(
    env, guidance_config, example_batch, weight, dt, *,
    guided_collision_weight=None, time_aligned=False,
):
    """Return the guidance config with this cost appended, and print the choice."""
    names = list(env.current_agent_names)
    choices = choose_adversaries(names, example_batch, dt)
    updated = append_cost(
        guidance_config, choices, weight, dt,
        guided_collision_weight=guided_collision_weight, time_aligned=time_aligned,
    )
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


def guided_rollout_with_cost(idm_rollout, weight, *, guided_collision_weight=None, time_aligned=False):
    """Wrap the IDM rollout so ``set_guidance`` receives this cost too."""

    def guided_rollout(env, policy, policy_model, n_step_action=1, horizon=None, **kwargs):
        dt = _dataset_dt(env)
        original_set_guidance = policy_model.set_guidance

        def set_guidance(guidance_config, example_batch=None):
            if example_batch is None:
                return original_set_guidance(guidance_config, example_batch)
            updated = apply_cost(
                env, guidance_config, example_batch, weight, dt,
                guided_collision_weight=guided_collision_weight, time_aligned=time_aligned,
            )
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


def profile_flow_rollout(rollout):
    """Log the actual network calls and elapsed time for each rollout batch."""
    def profiled(env, policy, policy_model, **kwargs):
        if policy_model.algo_config.name != "flow":
            raise ValueError("--flow requires a Flow Matching checkpoint and config.json.")
        sampler = policy_model.ema_policy if policy_model.use_ema else policy_model.nets["policy"]
        network_evaluations = 0

        def count_forward(_module, _inputs, _output):
            nonlocal network_evaluations
            network_evaluations += 1

        hook = sampler.model.register_forward_hook(count_forward)
        started = perf_counter()
        try:
            result = rollout(env, policy, policy_model, **kwargs)
        finally:
            hook.remove()
        print(
            f"Flow rollout: scenes={kwargs['scene_indices']}, euler_steps={sampler.num_steps}, "
            f"network_evaluations={network_evaluations}, wall_time_s={perf_counter() - started:.3f}"
        )
        return result

    return profiled


@contextmanager
def flow_model_loader():
    from tbsim.evaluation import policy_composers

    from scripts.flow_wrapper import FlowTrafficModel

    # Keep CTG's Diffuser eval class so its rollout still initializes guidance.
    original = policy_composers.DiffuserTrafficModel
    policy_composers.DiffuserTrafficModel = FlowTrafficModel
    try:
        yield
    finally:
        policy_composers.DiffuserTrafficModel = original


def install_guidance(weight, *, profile_flow=False, guided_collision_weight=None, time_aligned=False):
    import tbsim.utils.scene_edit_utils as scene_edit_utils

    from scripts.ego_path_cost import register_cost

    forecasts = {} if time_aligned else None
    register_cost(exclude_guided=guided_collision_weight is not None, ego_forecasts=forecasts)
    install_adapter(ego_forecasts=forecasts)
    scene_edit_utils.guided_rollout = guided_rollout_with_cost(
        scene_edit_utils.guided_rollout, weight,
        guided_collision_weight=guided_collision_weight, time_aligned=time_aligned,
    )
    if profile_flow:
        scene_edit_utils.guided_rollout = profile_flow_rollout(scene_edit_utils.guided_rollout)


def main(argv=None):
    if not SCENE_EDITOR.is_file():
        print("third_party/CTG is missing. Run bash scripts/setup.sh from the repo root.", file=sys.stderr)
        return 1
    try:
        weight = cost_weight()
    except ValueError:
        print("EGO_PATH_COST_WEIGHT must be a number.", file=sys.stderr)
        return 1
    args = (sys.argv if argv is None else argv)[1:]
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--flow", action="store_true")
    parser.add_argument("--time-aligned-ego-path", action="store_true")
    collision = parser.add_mutually_exclusive_group()
    collision.add_argument(
        "--exclude-guided-from-collision", dest="guided_collision_weight", action="store_const", const=0.0
    )
    collision.add_argument("--guided-collision-weight", type=float)
    options, args = parser.parse_known_args(args)
    flow = options.flow
    time_aligned = options.time_aligned_ego_path
    guided_collision_weight = options.guided_collision_weight
    if guided_collision_weight is not None and (
        not math.isfinite(guided_collision_weight) or guided_collision_weight < 0
    ):
        parser.error("--guided-collision-weight must be a finite nonnegative number")
    if flow:
        args.extend(["--eval_class", "Diffuser"])
        if not any(arg == "--prefix" or arg.startswith("--prefix=") for arg in args):
            args.extend(["--prefix", "flow_"])
    install_guidance(
        weight, profile_flow=flow, guided_collision_weight=guided_collision_weight, time_aligned=time_aligned,
    )
    model_name = "Flow Matching" if flow else "Diffusion"
    print(
        f"IDM ego adapter is on. ego_path_distance weight is {weight:.3f}. "
        f"Traffic model: {model_name}."
    )
    if guided_collision_weight is not None or time_aligned:
        print(f"Guidance options: guided_collision_weight={guided_collision_weight}, time_aligned={time_aligned}.")

    previous_argv = sys.argv
    sys.argv = [str(SCENE_EDITOR), *args]
    try:
        with flow_model_loader() if flow else nullcontext():
            runpy.run_path(str(SCENE_EDITOR), run_name="__main__")
    finally:
        sys.argv = previous_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

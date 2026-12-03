#!/usr/bin/env python
"""Launch CTG's scene editor with the ego driven by IDMEgo.

The diffuser still chooses every other agent. After each ``get_action``, the
ego rows of the executed chunk are replaced with ``IDMEgo.step``. Nothing under
``third_party/`` is edited: this script patches ``guided_rollout`` before
``scene_editor.py`` imports it, then forwards the command line unchanged.

Run it from the repository root with the environment from ``scripts/setup.sh``.
The arguments are the same ones ``scene_editor.py`` accepts.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.idm_ctg_adapter import IDMActionAdapter  # noqa: E402

SCENE_EDITOR = ROOT / "third_party" / "CTG" / "scripts" / "scene_editor.py"


def _logged_future(env, scene_index, dt, horizon_steps):
    """World-frame logged ego future from the rollout start, or None on failure.

    The returned positions start at the next timestep, matching
    ``make_controller``, which prepends the current centroid.
    """
    try:
        from tbsim.utils.scene_edit_utils import get_agents_future

        indices = [int(value) for value in np.asarray(env.current_scene_index).reshape(-1)]
        scene = env._current_scenes[indices.index(int(scene_index))]
        seconds = max(float(horizon_steps) * float(dt), float(dt))
        future, valid = get_agents_future(scene, seconds)
        ego_index = [agent.name for agent in scene.agents].index("ego")
        points = np.asarray(future[ego_index, :, :2], dtype=np.float64)
        available = np.asarray(valid[ego_index], dtype=bool) & np.isfinite(points).all(axis=-1)
        kept = np.flatnonzero(available)
        if kept.size == 0:
            return np.zeros((0, 2)), np.zeros((0,))
        return points[kept], (kept.astype(np.float64) + 1.0) * float(dt)
    except Exception as exc:
        print(f"IDM ego adapter: logged path from the sim scene failed ({exc}). Using the observation future.")
        return None


def install_adapter(*, ego_forecasts=None):
    """Make ``guided_rollout`` overwrite the ego action before the env steps."""
    import tbsim.utils.scene_edit_utils as scene_edit_utils

    original = scene_edit_utils.guided_rollout

    def guided_rollout(env, policy, policy_model, n_step_action=1, horizon=None, **kwargs):
        horizon_steps = horizon if horizon is not None else getattr(env, "horizon", n_step_action)

        def logged_future(scene_index):
            dataset = getattr(env, "dataset", None)
            dt = getattr(dataset, "desired_dt", None)
            dt = 0.1 if dt is None else float(dt)
            return _logged_future(env, scene_index, dt, horizon_steps)

        adapter = IDMActionAdapter(n_execute=n_step_action, logged_future=logged_future)
        original_get_action = policy.get_action

        def get_action(obs, step_index=0):
            dataset = getattr(env, "dataset", None)
            dt = getattr(dataset, "desired_dt", None)
            dt = 0.1 if dt is None else float(dt)
            agents_obs = obs["agents"] if isinstance(obs, dict) and "agents" in obs else obs
            names = list(env.current_agent_names)
            if ego_forecasts is not None:
                ego_forecasts.clear()
                ego_forecasts.update(
                    adapter.preview_ego_futures(agents_obs, names, dt, policy_model.algo_config.horizon)
                )
            action = original_get_action(obs, step_index)
            adapter.apply_action(action, agents_obs, names, dt)
            return action

        policy.get_action = get_action
        try:
            return original(
                env,
                policy,
                policy_model,
                n_step_action=n_step_action,
                horizon=horizon,
                **kwargs,
            )
        finally:
            policy.get_action = original_get_action
            if ego_forecasts is not None:
                ego_forecasts.clear()

    scene_edit_utils.guided_rollout = guided_rollout


def main(argv=None):
    if not SCENE_EDITOR.is_file():
        print("third_party/CTG is missing. Run bash scripts/setup.sh from the repo root.", file=sys.stderr)
        return 1
    install_adapter()
    print("IDM ego adapter is on. The diffuser still controls every agent except ego.")
    import runpy

    sys.argv = [str(SCENE_EDITOR), *(sys.argv[1:] if argv is None else argv[1:])]
    runpy.run_path(str(SCENE_EDITOR), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

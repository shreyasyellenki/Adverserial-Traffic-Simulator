"""Tests for the IDM ego action adapter.

The checks are synthetic. They cover the chunk-start frame CTG executes,
persistence of the driver across chunks, and the rule that a parked logged
ego is left unchanged. No checkpoint or GPU is required.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.idm_ctg_adapter import (  # noqa: E402
    IDMActionAdapter,
    agent_frame,
    future_from_agent_frame,
    world_frame,
    yaw_delta,
)
from scripts.idm_ego import IDMParams  # noqa: E402


def env_world(local, origin, yaw):
    """The transform in EnvUnifiedSimulation._step."""
    rotation = np.array(
        [
            [np.cos(yaw), np.sin(yaw)],
            [-np.sin(yaw), np.cos(yaw)],
        ]
    )
    return np.asarray(local, dtype=np.float64) @ rotation + np.asarray(origin, dtype=np.float64)


def observation(scene_index, centroid, yaw, speed, future_local, names, extent=None):
    count = len(names)
    horizon = future_local.shape[1]
    if extent is None:
        extent = np.tile(np.array([4.0, 2.0, 1.5]), (count, 1))
    return {
        "centroid": np.asarray(centroid, dtype=np.float64),
        "yaw": np.asarray(yaw, dtype=np.float64),
        "curr_speed": np.asarray(speed, dtype=np.float64),
        "extent": np.asarray(extent, dtype=np.float64),
        "target_positions": np.asarray(future_local, dtype=np.float64),
        "target_availabilities": np.ones((count, horizon), dtype=bool),
        "history_speeds": np.asarray(speed, dtype=np.float64)[:, None],
        "history_availabilities": np.ones((count, 1), dtype=bool),
        "scene_index": np.asarray(scene_index, dtype=np.int64),
    }


def straight_future(count, speed, dt, steps=8):
    """Agent-frame positions for driving straight at ``speed``."""
    times = (np.arange(steps) + 1) * dt
    return np.stack([speed * times, np.zeros(steps)], axis=-1)[None].repeat(count, axis=0)


def action(agents, horizon):
    return np.full((agents, horizon, 2), 7.0), np.full((agents, horizon, 1), 0.25)


class CloneAction:
    """Mimics CTG's Action, whose properties return copies."""

    def __init__(self, positions, yaws):
        self._positions = np.array(positions, copy=True)
        self._yaws = np.array(yaws, copy=True)

    @property
    def positions(self):
        return self._positions.copy()

    @positions.setter
    def positions(self, value):
        self._positions = np.array(value, copy=True)

    @property
    def yaws(self):
        return self._yaws.copy()

    @yaws.setter
    def yaws(self, value):
        self._yaws = np.array(value, copy=True)


class Rollout:
    def __init__(self, agents):
        self.agents = agents


def test_preview_starts_one_step_ahead_and_leaves_live_idm_state_alone():
    names = ["ego"]
    dt = 0.1
    obs = observation([9], [[4.0, 3.0]], [0.0], [5.0], straight_future(1, 5.0, dt), names)
    adapter = IDMActionAdapter(n_execute=2)
    first = adapter.preview_ego_futures(obs, names, dt, horizon=52)[9]
    driver = adapter.controllers[(9, "ego")]
    assert driver.s == 0
    assert driver.speed == 5.0
    assert first.shape == (52, 2)
    assert first[0] == pytest.approx([4.5, 3.0])
    ego_positions, _ = adapter.apply(*action(1, 2), obs, names, dt)
    assert ego_positions[0] + obs["centroid"][0] == pytest.approx(first[:2])
    obs["centroid"][0] = first[1]
    second = adapter.preview_ego_futures(obs, names, dt, horizon=52)[9]
    assert second[0] == pytest.approx(first[2])
    assert driver.s == pytest.approx(1.0)


def test_rollout_updates_forecast_before_each_model_call(monkeypatch):
    from scripts import run_ctg_idm

    forecasts = {}
    snapshots = []
    names = ["ego"]
    dt = 0.1
    facts = observation([4], [[0.0, 0.0]], [0.0], [5.0], straight_future(1, 5.0, dt), names)

    def sample(obs, step_index):
        snapshots.append((step_index, forecasts[4].copy()))
        return Rollout(CloneAction(*action(1, 2)))

    def rollout(env, policy, policy_model, **kwargs):
        first = policy.get_action({"agents": facts}, 0)
        facts["centroid"][0] += first.agents.positions[0, 1]
        policy.get_action({"agents": facts}, 2)

    root = ModuleType("tbsim")
    root.utils = ModuleType("tbsim.utils")
    editor = ModuleType("tbsim.utils.scene_edit_utils")
    editor.guided_rollout = rollout
    root.utils.scene_edit_utils = editor
    for module in (root, root.utils, editor):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    run_ctg_idm.install_adapter(ego_forecasts=forecasts)
    env = SimpleNamespace(current_agent_names=names, dataset=SimpleNamespace(desired_dt=dt))
    policy = SimpleNamespace(get_action=sample)
    model = SimpleNamespace(algo_config=SimpleNamespace(horizon=4))
    editor.guided_rollout(env, policy, model, n_step_action=2)

    assert [step for step, _ in snapshots] == [0, 2]
    assert snapshots[0][1][:, 0] == pytest.approx([0.5, 1.0, 1.5, 2.0])
    assert snapshots[1][1][:, 0] == pytest.approx([1.5, 2.0, 2.5, 3.0])
    assert policy.get_action is sample
    assert not forecasts


def test_local_roundtrip_matches_the_env_transform():
    origin = np.array([20.0, -4.0])
    yaw = 0.7
    local = np.array([[3.0, -1.0], [0.0, 2.0], [4.0, 0.5]])
    world = world_frame(local, origin, yaw)
    assert world == pytest.approx(env_world(local, origin, yaw))
    assert agent_frame(world, origin, yaw) == pytest.approx(local)


def test_forward_at_a_quarter_turn_is_world_y():
    origin = np.array([5.0, 8.0])
    world = world_frame(np.array([10.0, 0.0]), origin, np.pi / 2)
    assert world == pytest.approx(np.array([5.0, 18.0]))


def test_yaw_delta_wraps_past_pi():
    origin = 3.0
    delta = yaw_delta(origin + np.pi + 0.2, origin)
    assert delta == pytest.approx(-np.pi + 0.2)


def test_agent_frame_future_lands_on_the_logged_line():
    centroid = np.array([1.0, 2.0])
    points, times = future_from_agent_frame(
        centroid,
        yaw=0.0,
        target_positions=np.array([[4.0, 0.0], [np.nan, 0.0], [8.0, 0.0]]),
        target_mask=np.array([True, True, True]),
        dt=0.5,
    )
    assert points == pytest.approx(np.array([[5.0, 2.0], [9.0, 2.0]]))
    assert times == pytest.approx(np.array([0.5, 1.5]))


def test_only_the_executed_ego_rows_change():
    dt = 0.1
    names = ["ego", "other"]
    obs = observation(
        scene_index=[0, 0],
            centroid=np.array([[0.0, 0.0], [30.0, 20.0]]),
        yaw=np.array([0.0, 0.0]),
        speed=np.array([5.0, 0.0]),
        future_local=np.stack([straight_future(1, 5.0, dt)[0], np.zeros((8, 2))]),
        names=names,
    )
    positions, yaws = action(2, 8)
    original = positions.copy(), yaws.copy()
    adapter = IDMActionAdapter(n_execute=5)
    updated, updated_yaw = adapter.apply(positions, yaws, obs, names, dt)

    assert updated[1] == pytest.approx(original[0][1])
    assert updated_yaw[1] == pytest.approx(original[1][1])
    assert updated[0, 5:] == pytest.approx(original[0][0, 5:])
    assert updated_yaw[0, 5:] == pytest.approx(original[1][0, 5:])
    # Every executed waypoint is an offset from the chunk start, so step k is
    # k * 0.5 m ahead, not 0.5 m ahead of the previous waypoint.
    assert updated[0, 0] == pytest.approx(np.array([0.5, 0.0]))
    assert updated[0, 1] == pytest.approx(np.array([1.0, 0.0]))
    assert updated[0, 4] == pytest.approx(np.array([2.5, 0.0]))
    assert updated_yaw[0, 0, 0] == pytest.approx(0.0)
    world = env_world(updated[0, 0], obs["centroid"][0], obs["yaw"][0])
    assert world == pytest.approx(np.array([0.5, 0.0]))


def test_the_next_chunk_continues_the_same_driver():
    dt = 0.1
    names = ["ego"]
    future = straight_future(1, 5.0, dt, steps=20)
    obs = observation([0], [[0.0, 0.0]], [0.0], [5.0], future, names)
    adapter = IDMActionAdapter(n_execute=2)
    first, first_yaw = adapter.apply(*action(1, 4), obs, names, dt)
    end = env_world(first[0, 1], obs["centroid"][0], obs["yaw"][0])
    obs["centroid"][0] = end
    obs["yaw"][0] = obs["yaw"][0] + first_yaw[0, 1, 0]
    second, _ = adapter.apply(*action(1, 4), obs, names, dt)
    continued = env_world(second[0, 0], obs["centroid"][0], obs["yaw"][0])
    assert end == pytest.approx(np.array([1.0, 0.0]))
    assert continued == pytest.approx(np.array([1.5, 0.0]))


def test_a_lead_in_the_same_scene_slows_the_ego_and_another_scene_does_not():
    dt = 0.1
    names = ["ego", "car"]
    future = np.stack([straight_future(1, 5.0, dt)[0], np.zeros((8, 2))])
    shared = dict(
        centroid=np.array([[0.0, 0.0], [10.0, 0.0]]),
        yaw=np.array([0.0, 0.0]),
        speed=np.array([5.0, 0.0]),
        future_local=future,
        names=names,
    )
    same = observation(scene_index=[0, 0], **shared)
    other = observation(scene_index=[0, 1], **shared)
    braking = IDMActionAdapter(n_execute=1)
    free = IDMActionAdapter(n_execute=1)
    braking.apply(*action(2, 4), same, names, dt)
    free.apply(*action(2, 4), other, names, dt)
    assert braking.controllers[(0, "ego")].speed < 5.0
    assert free.controllers[(0, "ego")].speed == pytest.approx(5.0)


def test_a_parked_logged_ego_keeps_the_diffuser_action():
    names = ["ego"]
    obs = observation(
        scene_index=[0],
        centroid=[[0.0, 0.0]],
        yaw=[0.3],
        speed=[0.0],
        future_local=np.zeros((1, 6, 2)),
        names=names,
    )
    positions, yaws = action(1, 4)
    adapter = IDMActionAdapter(n_execute=5, params=IDMParams(parked_speed=0.5))
    updated, updated_yaw = adapter.apply(positions, yaws, obs, names, dt=0.1)
    assert updated == pytest.approx(positions)
    assert updated_yaw == pytest.approx(yaws)
    assert adapter.controllers[(0, "ego")] is None
    again, _ = adapter.apply(positions, yaws, obs, names, dt=0.1)
    assert again == pytest.approx(positions)


def test_a_world_future_is_used_when_the_observation_future_is_empty():
    dt = 0.1
    names = ["ego"]
    obs = observation(
        scene_index=[4],
        centroid=[[2.0, 0.0]],
        yaw=[0.0],
        speed=[5.0],
        future_local=np.full((1, 4, 2), np.nan),
        names=names,
    )
    obs["target_availabilities"][:] = False
    points = np.array([[2.5, 0.0], [3.0, 0.0], [3.5, 0.0]])
    times = np.array([0.1, 0.2, 0.3])
    adapter = IDMActionAdapter(n_execute=1, logged_future=lambda scene: (points, times))
    updated, _ = adapter.apply(*action(1, 3), obs, names, dt)
    assert updated[0, 0] == pytest.approx(np.array([0.5, 0.0]))


def test_apply_action_writes_through_a_copying_setter():
    dt = 0.1
    names = ["ego", "other"]
    obs = observation(
        scene_index=[0, 0],
        centroid=np.array([[0.0, 0.0], [15.0, 3.0]]),
        yaw=np.zeros(2),
        speed=np.array([5.0, 1.0]),
        future_local=np.stack([straight_future(1, 5.0, dt)[0], np.zeros((8, 2))]),
        names=names,
    )
    positions, yaws = action(2, 4)
    rollout = Rollout(CloneAction(positions, yaws))
    IDMActionAdapter(n_execute=1).apply_action(rollout, obs, names, dt)
    assert rollout.agents._positions[0, 0, 0] == pytest.approx(0.5)
    assert rollout.agents._positions[1, 0, 0] == pytest.approx(7.0)
    assert rollout.agents.positions[1, 0, 0] == pytest.approx(7.0)

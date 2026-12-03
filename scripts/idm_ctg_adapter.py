#!/usr/bin/env python
"""Replace the CTG ego action with IDMEgo.step inside one rollout chunk.

CTG's trajdata environment reads every executed waypoint as an offset from the
pose at the start of the chunk, using

    world = local @ [[cos, sin], [-sin, cos]] + centroid
    heading = yaw + yaw_delta

``IDMActionAdapter`` keeps one IDM driver per scene across chunks. On the first
chunk it builds the reference path from the logged ego future, in world
coordinates. Each later chunk steps that same driver and writes only the ego
rows of the waypoints the environment will actually execute. Every other agent
keeps the diffuser action, including the stationary-vehicle mask.

A logged ego whose speed stays under ``parked_speed`` is left to CTG. That is
the same rule ``rollout_idm_ego`` uses on a recording.
"""

import dataclasses
import sys
from copy import copy
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.idm_ego import AgentState, IDMEgo, IDMParams, ReferencePath  # noqa: E402

# nuScenes car size used when an observation has no positive extent.
FALLBACK_LENGTH_M = 4.084
FALLBACK_WIDTH_M = 1.730
EGO_NAME = "ego"


def as_numpy(value):
    """Copy a numpy array or a torch tensor onto CPU as a numpy array."""
    if value is None:
        return None
    detach = getattr(value, "detach", None)
    if detach is not None:
        return detach().cpu().numpy()
    return np.asarray(value)


def wrap_angle(angle):
    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def world_frame(local_xy, origin_xy, origin_yaw):
    """World points for local offsets, using CTG's chunk-start rotation."""
    local = np.asarray(local_xy, dtype=np.float64)
    origin = np.asarray(origin_xy, dtype=np.float64)
    cosine = np.cos(origin_yaw)
    sine = np.sin(origin_yaw)
    world_x = local[..., 0] * cosine - local[..., 1] * sine + origin[0]
    world_y = local[..., 0] * sine + local[..., 1] * cosine + origin[1]
    return np.stack([world_x, world_y], axis=-1)


def agent_frame(world_xy, origin_xy, origin_yaw):
    """Local offsets that ``world_frame`` turns back into ``world_xy``."""
    delta = np.asarray(world_xy, dtype=np.float64) - np.asarray(origin_xy, dtype=np.float64)
    cosine = np.cos(origin_yaw)
    sine = np.sin(origin_yaw)
    local_x = delta[..., 0] * cosine + delta[..., 1] * sine
    local_y = -delta[..., 0] * sine + delta[..., 1] * cosine
    return np.stack([local_x, local_y], axis=-1)


def yaw_delta(heading, origin_yaw):
    """Yaw action relative to the chunk-start heading."""
    return wrap_angle(np.asarray(heading, dtype=np.float64) - origin_yaw)


def future_from_agent_frame(centroid, yaw, target_positions, target_mask, dt):
    """Logged future in world coordinates.

    ``target_positions`` are in the ego's frame at the current pose, which is
    how CTG stores them when ``trajdata_standardize_data`` is true. Invalid
    steps are dropped. Times are seconds from now, and a step at index ``i``
    is ``(i + 1) * dt`` ahead.
    """
    positions = np.asarray(target_positions, dtype=np.float64).reshape(-1, 2)
    mask = np.ones(positions.shape[0], dtype=bool) if target_mask is None else np.asarray(target_mask, dtype=bool).reshape(-1)
    points = []
    times = []
    count = min(positions.shape[0], mask.shape[0])
    for index in range(count):
        if not mask[index] or not np.isfinite(positions[index]).all():
            continue
        points.append(world_frame(positions[index], centroid, yaw))
        times.append((index + 1) * float(dt))
    if not points:
        return np.zeros((0, 2)), np.zeros((0,))
    return np.stack(points), np.asarray(times, dtype=np.float64)


def _box(extent):
    values = np.asarray(extent, dtype=np.float64).reshape(-1)
    length = float(values[0]) if values.size > 0 and np.isfinite(values[0]) and values[0] > 0 else FALLBACK_LENGTH_M
    width = float(values[1]) if values.size > 1 and np.isfinite(values[1]) and values[1] > 0 else FALLBACK_WIDTH_M
    return length, width


def _scalar(array, index):
    return float(np.reshape(np.asarray(array)[index], -1)[0])


def _history_speeds(obs, index):
    if "history_speeds" not in obs:
        return np.zeros((0,))
    speeds = np.asarray(obs["history_speeds"], dtype=np.float64)[index].reshape(-1)
    if "history_availabilities" in obs:
        mask = np.asarray(obs["history_availabilities"])[index].reshape(-1).astype(bool)
        speeds = speeds[: mask.shape[0]][mask[: speeds.shape[0]]]
    return speeds[np.isfinite(speeds)]


def _segment_speeds(origin_xy, future_xy, future_time):
    future_xy = np.asarray(future_xy, dtype=np.float64).reshape(-1, 2)
    future_time = np.asarray(future_time, dtype=np.float64).reshape(-1)
    if future_xy.shape[0] == 0 or future_time.shape[0] == 0:
        return np.zeros((0,))
    count = min(future_xy.shape[0], future_time.shape[0])
    points = np.vstack([np.asarray(origin_xy, dtype=np.float64), future_xy[:count]])
    times = np.concatenate([[0.0], future_time[:count]])
    elapsed = np.diff(times)
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1)
    ok = np.isfinite(elapsed) & np.isfinite(distance) & (elapsed > 1e-6)
    return distance[ok] / elapsed[ok]


def make_controller(centroid, yaw, speed, length, width, future_xy, future_time, history_speeds, params):
    """An IDMEgo on the logged path, or None when that path never gets moving.

    ``future_xy`` is world positions after the current pose, and ``future_time``
    is seconds from now for each of those positions.
    """
    params = params or IDMParams()
    current = max(float(speed), 0.0) if np.isfinite(speed) else 0.0
    samples = [_segment_speeds(centroid, future_xy, future_time), np.asarray(history_speeds, dtype=np.float64)]
    samples = [sample[np.isfinite(sample)] for sample in samples if sample.size]
    if np.isfinite(current):
        samples.append(np.array([current]))
    if not samples or float(np.max(np.concatenate(samples))) < params.parked_speed:
        return None
    desired = params.desired_speed
    if desired is None:
        desired = float(np.max(np.concatenate(samples)))
    if desired <= 0.0:
        return None
    future_xy = np.asarray(future_xy, dtype=np.float64).reshape(-1, 2)
    points = np.vstack([np.asarray(centroid, dtype=np.float64), future_xy]) if future_xy.size else np.asarray(centroid, dtype=np.float64).reshape(1, 2)
    return IDMEgo(
        ReferencePath(points, float(yaw)),
        speed=current,
        desired_speed=float(desired),
        length=length,
        width=width,
        params=params,
    )


def _neighbors(obs, names, scene_index, skip_index):
    centroid = np.asarray(obs["centroid"], dtype=np.float64)
    yaw = np.asarray(obs["yaw"], dtype=np.float64).reshape(len(names), -1)[:, 0]
    speed = np.asarray(obs["curr_speed"], dtype=np.float64).reshape(len(names), -1)[:, 0]
    extent = np.asarray(obs["extent"], dtype=np.float64)
    scenes = np.asarray(obs["scene_index"]).reshape(len(names), -1)[:, 0]
    neighbors = []
    for index, _name in enumerate(names):
        if index == skip_index or int(scenes[index]) != int(scene_index):
            continue
        if not np.isfinite(centroid[index]).all() or not np.isfinite(yaw[index]):
            continue
        length, width = _box(extent[index])
        velocity_scale = 0.0 if not np.isfinite(speed[index]) else max(float(speed[index]), 0.0)
        heading = float(yaw[index])
        neighbors.append(
            AgentState(
                xy=np.array(centroid[index], dtype=np.float64, copy=True),
                heading=heading,
                velocity=np.array([velocity_scale * np.cos(heading), velocity_scale * np.sin(heading)]),
                length=length,
                width=width,
            )
        )
    return neighbors


def _advance(neighbors, dt):
    return [dataclasses.replace(neighbor, xy=neighbor.xy + neighbor.velocity * dt) for neighbor in neighbors]


def _numpy_obs(obs):
    converted = {}
    for key, value in obs.items():
        if key in ("map_names", "env_name"):
            converted[key] = value
            continue
        try:
            converted[key] = as_numpy(value)
        except (TypeError, ValueError):
            converted[key] = value
    return converted


def _like(original, array):
    if getattr(original, "detach", None) is not None:
        import torch

        return torch.as_tensor(np.asarray(array), dtype=original.dtype, device=original.device)
    return np.asarray(array, dtype=np.asarray(original).dtype)


class IDMActionAdapter:
    """Overwrite the ego rows of a CTG action with one persistent IDM driver."""

    def __init__(self, n_execute, params=None, logged_future=None):
        self.n_execute = int(n_execute)
        self.params = params or IDMParams()
        self.logged_future = logged_future
        # None means the logged ego stays under parked_speed and CTG keeps it.
        self.controllers = {}

    def _ego_controllers(self, obs, names, dt):
        for index, name in enumerate(names):
            if name != EGO_NAME:
                continue
            scene_index = int(_scalar(obs["scene_index"], index))
            key = (scene_index, EGO_NAME)
            if key not in self.controllers:
                self.controllers[key] = self._open(obs, names, index, scene_index, dt)
            yield index, scene_index, self.controllers[key]

    def preview_ego_futures(self, obs, names, dt, horizon):
        """Predict world positions from the next tick without advancing live IDM."""
        centroids = obs["centroid"]
        obs = _numpy_obs(obs)
        if "scene_index" not in obs:
            obs["scene_index"] = np.zeros(len(names))
        forecasts = {}
        for index, scene_index, controller in self._ego_controllers(obs, names, dt):
            if controller is None:
                continue
            preview = copy(controller)
            neighbors = _neighbors(obs, names, scene_index, index)
            points = []
            for _ in range(horizon):
                xy, _ = preview.step(dt, neighbors)
                points.append(xy)
                neighbors = _advance(neighbors, dt)
            forecasts[scene_index] = _like(centroids, np.stack(points))
        return forecasts

    def apply(self, positions, yaws, obs, names, dt):
        """Return positions and yaws with the executed ego waypoints replaced.

        ``positions`` is ``(agents, time, 2)`` and ``yaws`` is ``(agents, time, 1)``,
        both in the chunk-start local frame CTG executes. Only the first
        ``n_execute`` steps of each ego row change.
        """
        names = list(names)
        positions = np.array(as_numpy(positions), dtype=np.float64, copy=True)
        yaws = np.array(as_numpy(yaws), dtype=np.float64, copy=True)
        if len(names) != positions.shape[0]:
            raise ValueError(
                f"agent names ({len(names)}) and action rows ({positions.shape[0]}) differ"
            )
        obs = _numpy_obs(obs)
        if "scene_index" not in obs:
            obs["scene_index"] = np.zeros(len(names))
        steps = min(self.n_execute, positions.shape[1])
        for index, scene_index, controller in self._ego_controllers(obs, names, dt):
            if controller is None or steps == 0:
                continue
            origin = np.asarray(obs["centroid"][index], dtype=np.float64).reshape(-1)[:2]
            origin_yaw = _scalar(obs["yaw"], index)
            neighbors = _neighbors(obs, names, scene_index, index)
            for step_index in range(steps):
                xy, heading = controller.step(dt, neighbors)
                positions[index, step_index] = agent_frame(xy, origin, origin_yaw)
                yaws[index, step_index, 0] = yaw_delta(heading, origin_yaw)
                neighbors = _advance(neighbors, dt)
        return positions, yaws

    def apply_action(self, rollout_action, obs, names, dt):
        """Write the replacement into a CTG ``RolloutAction`` and return it.

        The action's ``positions`` property returns a copy, so the new arrays
        are assigned back through the setter.
        """
        agents = getattr(rollout_action, "agents", None)
        if agents is None:
            return rollout_action
        original_positions = agents.positions
        original_yaws = agents.yaws
        positions, yaws = self.apply(original_positions, original_yaws, obs, names, dt)
        agents.positions = _like(original_positions, positions)
        agents.yaws = _like(original_yaws, yaws)
        return rollout_action

    def _open(self, obs, names, index, scene_index, dt):
        centroid = np.asarray(obs["centroid"][index], dtype=np.float64).reshape(-1)[:2]
        yaw = _scalar(obs["yaw"], index)
        speed = _scalar(obs["curr_speed"], index)
        length, width = _box(obs["extent"][index])
        future = self._future(obs, index, scene_index, centroid, yaw, dt)
        controller = make_controller(
            centroid,
            yaw,
            speed,
            length,
            width,
            future[0],
            future[1],
            _history_speeds(obs, index),
            self.params,
        )
        if controller is None:
            print(
                f"IDM ego adapter: scene {scene_index} logged ego stays under "
                f"{self.params.parked_speed:.1f} m/s, left on the diffuser action"
            )
        else:
            print(
                f"IDM ego adapter: scene {scene_index} ego follows its logged path, "
                f"IDM speed, desired {controller.desired_speed:.2f} m/s"
            )
        return controller

    def _future(self, obs, index, scene_index, centroid, yaw, dt):
        if self.logged_future is not None:
            provided = self.logged_future(scene_index)
            if provided is not None:
                return provided
        if "target_positions" not in obs:
            return np.zeros((0, 2)), np.zeros((0,))
        mask = obs["target_availabilities"][index] if "target_availabilities" in obs else None
        return future_from_agent_frame(centroid, yaw, obs["target_positions"][index], mask, dt)

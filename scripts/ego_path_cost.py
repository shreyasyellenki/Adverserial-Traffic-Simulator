#!/usr/bin/env python
"""Guidance cost: pull one vehicle toward the path the IDM ego will drive.

CTG minimizes whatever loss is registered in ``GUIDANCE_FUNC_MAP`` at each
denoising step. This cost is the minimum distance from one other vehicle's
predicted positions to the ego's logged path, including the straight extension
``ReferencePath`` adds. The path is taken from the logged future at the start
of the rollout and held fixed, because the diffuser's own ego sample is
replaced by ``IDMEgo`` after ``get_action``.

The adversary is the nearest vehicle in the scene whose first logged future
step is faster than the stationary-mask threshold. A stopped vehicle is left
alone: the mask zeros its output, so a gradient on it would not be executed.
"""

import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.idm_ctg_adapter import as_numpy, future_from_agent_frame  # noqa: E402
from scripts.idm_ego import ReferencePath  # noqa: E402

# CTG's nuScenes parser rewrites a vehicle to the lyft type code 3.
LYFT_VEHICLE = 3
MOVING_SPEED_TH = 0.5
COST_NAME = "ego_path_distance"
DEFAULT_WEIGHT = 1.0
EGO_NAME = "ego"


@dataclass(frozen=True)
class AdversaryChoice:
    """One scene's ego row and the vehicle this cost will guide."""

    scene_index: int
    ego_index: int
    adversary_index: Optional[int]
    within_scene: Optional[int]
    distance_m: Optional[float]


def opening_speed(target_positions, target_mask, dt):
    """Speed implied by the first future step, in the agent frame.

    CTG's ``current_speed`` stationary mask uses that same step. A missing or
    non-finite step counts as stopped.
    """
    positions = np.asarray(target_positions, dtype=np.float64).reshape(-1, 2)
    if positions.shape[0] == 0:
        return 0.0
    valid = True if target_mask is None else bool(np.asarray(target_mask, dtype=bool).reshape(-1)[0])
    if not valid or not np.isfinite(positions[0]).all() or dt <= 0.0:
        return 0.0
    return float(np.linalg.norm(positions[0]) / float(dt))


def opening_speeds(target_positions, target_mask, dt):
    positions = np.asarray(as_numpy(target_positions), dtype=np.float64)
    if positions.ndim == 2:
        positions = positions[None, ...]
    mask = None if target_mask is None else np.asarray(as_numpy(target_mask), dtype=bool)
    speeds = []
    for index in range(positions.shape[0]):
        row_mask = None if mask is None else mask[index]
        speeds.append(opening_speed(positions[index], row_mask, dt))
    return np.asarray(speeds, dtype=np.float64)


def _xy_rows(array):
    values = np.asarray(as_numpy(array), dtype=np.float64)
    if values.ndim == 3 and values.shape[1] == 1:
        values = values[:, 0]
    return values.reshape(values.shape[0], -1)[:, :2]


def _flat(array):
    return np.asarray(as_numpy(array)).reshape(np.asarray(as_numpy(array)).shape[0], -1)[:, 0]


def ego_polyline(centroid, yaw, target_positions, target_mask, dt):
    """World polyline of the logged ego path, extended the same way IDM extends it."""
    origin = np.asarray(centroid, dtype=np.float64).reshape(-1)[:2]
    future, _times = future_from_agent_frame(origin, float(yaw), target_positions, target_mask, dt)
    points = origin.reshape(1, 2) if future.shape[0] == 0 else np.vstack([origin, future])
    return ReferencePath(points, float(yaw)).points


def positions_to_world(local_xy, world_from_agent):
    """Agent-frame positions to world, matching CTG's ``transform_points_tensor``.

    ``local_xy`` is ``(..., 2)`` and ``world_from_agent`` is ``(..., 3, 3)``
    with the batch dimensions of the matrix aligned to the leading dimensions
    of the positions.
    """
    if not isinstance(world_from_agent, torch.Tensor):
        world_from_agent = torch.as_tensor(
            np.asarray(world_from_agent), dtype=local_xy.dtype, device=local_xy.device
        )
    else:
        world_from_agent = world_from_agent.to(device=local_xy.device, dtype=local_xy.dtype)
    matrix = world_from_agent.transpose(-1, -2)
    rotation = matrix[..., :2, :2]
    translation = matrix[..., 2, :2]
    while rotation.ndim < local_xy.ndim + 1:
        rotation = rotation.unsqueeze(-3)
        translation = translation.unsqueeze(-2)
    return torch.matmul(local_xy.unsqueeze(-2), rotation).squeeze(-2) + translation


def polyline_distance(points, polyline):
    """Distance from each point to the nearest location on a polyline.

    ``points`` is ``(..., 2)`` and ``polyline`` is ``(P, 2)``. The result has
    the same shape as ``points`` without the last dimension. The minimum over
    segments is what the gradient follows.
    """
    start = polyline[:-1]
    end = polyline[1:]
    segment = end - start
    length_sq = torch.clamp((segment * segment).sum(-1), min=1e-8)
    relative = points.unsqueeze(-2) - start
    progress = torch.clamp((relative * segment).sum(-1) / length_sq, 0.0, 1.0)
    closest = start + progress.unsqueeze(-1) * segment
    return torch.linalg.norm(points.unsqueeze(-2) - closest, dim=-1).min(dim=-1).values


def _scenes_in_order(scene_index, count):
    if scene_index is None:
        return [0], {0: list(range(count))}
    scenes = np.asarray(as_numpy(scene_index)).reshape(count, -1)[:, 0]
    order = []
    grouped = {}
    for index, scene in enumerate(scenes):
        key = int(scene)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(index)
    return order, grouped


def choose_adversaries(names, batch, dt, moving_speed_th=MOVING_SPEED_TH):
    """Pick the adversary in each scene.

    Within a scene the choice is the nearest vehicle, other than the ego,
    whose first future step exceeds ``moving_speed_th``. ``within_scene`` is
    that vehicle's index among the scene's agents in batch order, which is the
    index CTG's guidance config expects.
    """
    names = list(names)
    centroid = _xy_rows(batch["centroid"])
    if len(names) != centroid.shape[0]:
        raise ValueError(f"agent names ({len(names)}) and rows ({centroid.shape[0]}) differ")
    speeds = opening_speeds(batch["target_positions"], batch.get("target_availabilities"), dt)
    types = None if "type" not in batch else np.asarray(as_numpy(batch["type"])).reshape(len(names), -1)[:, 0]
    order, grouped = _scenes_in_order(batch.get("scene_index"), len(names))
    choices = []
    for scene in order:
        indices = grouped[scene]
        ego_index = next((index for index in indices if names[index] == EGO_NAME), None)
        if ego_index is None:
            raise ValueError(f"scene {scene} has no agent named {EGO_NAME}")
        best_index = None
        best_distance = None
        for index in indices:
            if index == ego_index:
                continue
            if types is not None and int(types[index]) != LYFT_VEHICLE:
                continue
            if speeds[index] <= moving_speed_th:
                continue
            distance = float(np.linalg.norm(centroid[index] - centroid[ego_index]))
            if best_distance is None or distance < best_distance:
                best_index = index
                best_distance = distance
        choices.append(
            AdversaryChoice(
                scene_index=scene,
                ego_index=ego_index,
                adversary_index=best_index,
                within_scene=None if best_index is None else indices.index(best_index),
                distance_m=best_distance,
            )
        )
    return choices


def _reweight_collision(scene, guided_row, guided_weight):
    entries = []
    for entry in scene:
        if entry["name"] != "agent_collision":
            entries.append(entry)
            continue
        stock_weight = float(entry["weight"])
        if not 0 <= guided_weight <= stock_weight:
            raise ValueError(f"Guided collision weight must be between 0 and {stock_weight:g}.")
        if guided_weight > 0:
            params = entry["params"]
            if guided_weight < stock_weight:
                # Stock CTG detaches stationary rows in-place. Two terms must
                # use separate tensors so the second preserves the first's gradient.
                params = dict(params, clone_trajectory=True)
            entries.append(dict(entry, weight=guided_weight, params=params))
        if guided_weight < stock_weight:
            # The difference applies only to pairs without the guided car.
            params = dict(entry["params"], guided_row=int(guided_row))
            entries.append(dict(entry, weight=stock_weight - guided_weight, params=params))
    return entries


def append_cost(
    guidance_config, choices: Sequence[AdversaryChoice], weight, dt, *,
    guided_collision_weight=None, time_aligned=False,
):
    """Add one ego-path entry to each scene that has an adversary.

    Stock entries are preserved by default. The input list is not modified.
    """
    if guidance_config is None:
        scenes = [[] for _ in choices]
    else:
        scenes = [list(scene) for scene in guidance_config]
    if len(scenes) != len(choices):
        raise ValueError(
            f"guidance config has {len(scenes)} scenes and the batch has {len(choices)}"
        )
    for scene, choice in zip(scenes, choices):
        if choice.adversary_index is None:
            continue
        if guided_collision_weight is not None:
            scene[:] = _reweight_collision(scene, choice.adversary_index, guided_collision_weight)
        params = {"ego_index": int(choice.ego_index), "dt": float(dt)}
        if time_aligned:
            params["scene_index"] = int(choice.scene_index)
        scene.append(
            {
                "name": COST_NAME,
                "weight": float(weight),
                "params": params,
                "agents": [int(choice.within_scene)],
            }
        )
    return scenes


def _polyline_from_batch(batch, ego_index, dt):
    centroid = _xy_rows(batch["centroid"])[ego_index]
    yaw = float(_flat(batch["yaw"])[ego_index])
    positions = np.asarray(as_numpy(batch["target_positions"]), dtype=np.float64)[ego_index]
    mask = None
    if "target_availabilities" in batch and batch["target_availabilities"] is not None:
        mask = np.asarray(as_numpy(batch["target_availabilities"]))[ego_index]
    return torch.tensor(ego_polyline(centroid, yaw, positions, mask, dt), dtype=torch.float32)


class EgoPathDistance(nn.Module):
    """Minimum distance from the masked vehicle to the cached ego polyline.

    ``forward`` returns ``(masked agents, samples)``, which is the shape CTG
    averages and backpropagates. Rows slower than ``moving_speed_th`` are
    detached so the stationary mask and this cost do not fight.
    """

    def __init__(self, ego_index, dt=0.1, moving_speed_th=MOVING_SPEED_TH):
        super().__init__()
        self.ego_index = int(ego_index)
        self.dt = float(dt)
        self.moving_speed_th = float(moving_speed_th)
        self.polyline = None

    def update(self, **_kwargs):
        return None

    def init_for_batch(self, example_batch):
        self.polyline = _polyline_from_batch(example_batch, self.ego_index, self.dt)

    def _distance(self, world, data_batch):
        if self.polyline is None:
            self.init_for_batch(data_batch)
        polyline = self.polyline.to(device=world.device, dtype=world.dtype)
        return polyline_distance(world, polyline)

    def forward(self, x, data_batch, agt_mask=None):
        local = x[..., :2]
        speeds = opening_speeds(
            data_batch["target_positions"], data_batch.get("target_availabilities"), self.dt
        )
        moving = torch.as_tensor(speeds > self.moving_speed_th, device=local.device)
        moving = moving.view(-1, *([1] * (local.ndim - 1)))
        local = torch.where(moving, local, local.detach())
        world = positions_to_world(local, data_batch["world_from_agent"])
        distance = self._distance(world, data_batch)
        distance = torch.where(
            torch.isfinite(distance), distance, torch.full_like(distance, 1e6)
        )
        loss = distance.min(dim=-1).values
        if agt_mask is None:
            return loss
        mask = torch.as_tensor(agt_mask, device=loss.device, dtype=torch.bool)
        return loss[mask]


class EgoTimeAlignedDistance(EgoPathDistance):
    """Minimum same-timestep distance to the current IDM forecast."""

    def __init__(self, ego_index, scene_index, forecasts, dt=0.1):
        super().__init__(ego_index, dt)
        self.scene_index = scene_index
        self.forecasts = forecasts

    def init_for_batch(self, example_batch):
        pass

    def _distance(self, world, data_batch):
        ego_xy = self.forecasts.get(self.scene_index)
        if ego_xy is None:
            # A parked ego kept by the learned policy has no IDM forecast.
            return world[..., 0] * 0.0
        reference = torch.as_tensor(ego_xy, device=world.device, dtype=world.dtype)
        return torch.linalg.vector_norm(world - reference, dim=-1)


def register_cost(*, exclude_guided=False, ego_forecasts=None):
    """Register these simulation costs under the existing CTG names."""
    from tbsim.utils.guidance_loss import AgentCollisionLoss, GUIDANCE_FUNC_MAP

    class AgentCollisionWithExclusion(AgentCollisionLoss):
        def __init__(self, guided_row=None, clone_trajectory=False, **kwargs):
            super().__init__(**kwargs)
            self.guided_row = guided_row
            self.clone_trajectory = clone_trajectory

        def forward(self, x, data_batch, agt_mask=None):
            if self.clone_trajectory:
                x = x.clone()
            return super().forward(x, data_batch, agt_mask=agt_mask)

        def init_mask(self, batch_scene_index, device):
            mask = super().init_mask(batch_scene_index, device)
            if self.guided_row is not None:
                mask[self.guided_row, :] = False
                mask[:, self.guided_row] = False
            return mask

    GUIDANCE_FUNC_MAP["agent_collision"] = (
        AgentCollisionWithExclusion if exclude_guided else AgentCollisionLoss
    )
    GUIDANCE_FUNC_MAP[COST_NAME] = (
        EgoPathDistance if ego_forecasts is None
        else partial(EgoTimeAlignedDistance, forecasts=ego_forecasts)
    )
    return GUIDANCE_FUNC_MAP

#!/usr/bin/env python
"""Drive the ego with the Intelligent Driver Model and score its criticality.

The ego keeps to a fixed reference path, its logged nuScenes path extended
straight past the last pose, and IDM sets its speed along that path. The lead
is the nearest agent ahead whose footprint overlaps the ego's corridor, so a
car crossing the path counts as well as one in the same lane.

``IDMEgo.step`` advances one control interval from the other agents' current
states. A closed-loop simulator calls it every step and hands the returned
pose back to its own agents. ``rollout_idm_ego`` runs the same policy against
recorded tracks that do not react, which is what the mini scenes allow until a
reactive rollout exists.

A logged ego that stays under ``parked_speed`` for the whole recording is kept
as logged, the same rule as the ``any_speed`` stationary mode. IDM has no
traffic signals, so a logged ego that waits at a light and then drives off
pulls away at once under IDM.
"""

import dataclasses
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.score_scenes import (  # noqa: E402
    AgentTrack,
    _format_block,
    _time_key,
    angle_diff,
    criticality,
    load_mini_scenes,
)

# Logged poses closer than this are treated as the same point on the path.
PATH_DEDUPE_M = 0.05
PATH_EXTENSION_M = 200.0
MIN_IDM_GAP_M = 0.1


@dataclass
class IDMParams:
    """IDM constants. ``desired_speed`` of None uses the logged ego's top speed."""

    desired_speed: Optional[float] = None
    time_headway: float = 1.5
    min_gap: float = 2.0
    max_accel: float = 1.0
    comfort_decel: float = 2.0
    delta: float = 4.0
    max_brake: float = 8.0
    lateral_margin: float = 0.3
    lookahead_m: float = 100.0
    max_substep_s: float = 0.1
    parked_speed: float = 0.5


@dataclass
class AgentState:
    """One other agent at one instant, in world coordinates."""

    xy: np.ndarray
    heading: float
    velocity: np.ndarray
    length: float
    width: float


class ReferencePath:
    """Polyline the ego follows, parameterized by arc length."""

    def __init__(self, xy, fallback_heading, extension_m=PATH_EXTENSION_M):
        xy = np.asarray(xy, dtype=np.float64)
        kept = [xy[0]]
        for point in xy[1:]:
            if np.linalg.norm(point - kept[-1]) > PATH_DEDUPE_M:
                kept.append(point)
        points = np.stack(kept)
        if points.shape[0] < 2:
            direction = np.array([np.cos(fallback_heading), np.sin(fallback_heading)])
        else:
            direction = points[-1] - points[-2]
            direction = direction / np.linalg.norm(direction)
        self.points = np.vstack([points, points[-1] + direction * extension_m])
        segments = np.diff(self.points, axis=0)
        self.segment_length = np.linalg.norm(segments, axis=1)
        self.tangent = segments / self.segment_length[:, None]
        self.start_s = np.concatenate([[0.0], np.cumsum(self.segment_length)[:-1]])
        self.length = float(self.start_s[-1] + self.segment_length[-1])

    def pose(self, s):
        s = float(np.clip(s, 0.0, self.length))
        index = int(np.clip(np.searchsorted(self.start_s, s, side="right") - 1, 0, len(self.start_s) - 1))
        xy = self.points[index] + self.tangent[index] * (s - self.start_s[index])
        heading = float(np.arctan2(self.tangent[index, 1], self.tangent[index, 0]))
        return xy, heading

    def project(self, xy, s_min, s_max):
        """Arc length, signed lateral offset, and tangent of the closest point.

        Only segments that overlap ``[s_min, s_max]`` are searched, so a path
        that doubles back does not report an agent behind as one ahead.
        Returns None when no segment is in the window.
        """
        ends = self.start_s + self.segment_length
        window = np.flatnonzero((ends >= s_min) & (self.start_s <= s_max))
        if window.size == 0:
            return None
        offsets = np.asarray(xy, dtype=np.float64) - self.points[window]
        along = np.clip(np.einsum("ij,ij->i", offsets, self.tangent[window]), 0.0, self.segment_length[window])
        nearest = self.points[window] + self.tangent[window] * along[:, None]
        best = int(np.argmin(np.linalg.norm(xy - nearest, axis=1)))
        index = window[best]
        tangent = self.tangent[index]
        offset = offsets[best]
        lateral = float(tangent[0] * offset[1] - tangent[1] * offset[0])
        return float(self.start_s[index] + along[best]), lateral, tangent


def idm_acceleration(speed, desired_speed, params, gap=None, lead_speed=None):
    """IDM acceleration, clipped to ``[-max_brake, max_accel]``.

    ``gap`` is bumper to bumper in meters and ``lead_speed`` is the lead's
    speed along the ego's path. With no gap the road ahead is free.
    """
    if desired_speed <= 0:
        raise ValueError("desired speed must be positive")
    free = 1.0 - (max(speed, 0.0) / desired_speed) ** params.delta
    if gap is None:
        acceleration = params.max_accel * free
    else:
        closing = speed - lead_speed
        desired_gap = params.min_gap + max(
            0.0,
            speed * params.time_headway
            + speed * closing / (2.0 * math.sqrt(params.max_accel * params.comfort_decel)),
        )
        acceleration = params.max_accel * (free - (desired_gap / max(gap, MIN_IDM_GAP_M)) ** 2)
    return float(np.clip(acceleration, -params.max_brake, params.max_accel))


def _half_extents(heading, path_heading, length, width):
    """Half the agent's footprint along and across the path direction."""
    relative = float(angle_diff(heading, path_heading))
    along = abs(math.cos(relative)) * length / 2 + abs(math.sin(relative)) * width / 2
    across = abs(math.sin(relative)) * length / 2 + abs(math.cos(relative)) * width / 2
    return along, across


def find_lead(path, s_ego, ego_length, ego_width, neighbors, params):
    """Bumper gap and path speed of the nearest agent ahead, or ``(None, None)``."""
    best_gap = None
    best_speed = None
    for neighbor in neighbors:
        projected = path.project(neighbor.xy, s_ego, s_ego + params.lookahead_m)
        if projected is None:
            continue
        s, lateral, tangent = projected
        if s <= s_ego:
            continue
        path_heading = float(np.arctan2(tangent[1], tangent[0]))
        along, across = _half_extents(neighbor.heading, path_heading, neighbor.length, neighbor.width)
        if abs(lateral) > ego_width / 2 + across + params.lateral_margin:
            continue
        gap = s - s_ego - ego_length / 2 - along
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_speed = float(np.dot(neighbor.velocity, tangent))
    return best_gap, best_speed


class IDMEgo:
    """IDM speed control along a fixed path, one control step at a time."""

    def __init__(self, path, speed, desired_speed, length, width, params=None, s=0.0):
        self.path = path
        self.speed = max(float(speed), 0.0)
        self.desired_speed = float(desired_speed)
        self.length = float(length)
        self.width = float(width)
        self.params = params or IDMParams()
        self.s = float(s)
        self.acceleration = 0.0

    def pose(self):
        return self.path.pose(self.s)

    def step(self, dt, neighbors: Sequence[AgentState]):
        """Advance ``dt`` seconds and return the new ``(xy, heading)``.

        The interval is split into substeps. Within it the neighbors move at
        constant velocity from the states given.
        """
        count = max(1, int(math.ceil(dt / self.params.max_substep_s - 1e-9)))
        substep = dt / count
        for index in range(count):
            elapsed = index * substep
            moved = [
                dataclasses.replace(neighbor, xy=neighbor.xy + neighbor.velocity * elapsed)
                for neighbor in neighbors
            ]
            gap, lead_speed = find_lead(self.path, self.s, self.length, self.width, moved, self.params)
            acceleration = idm_acceleration(
                self.speed, self.desired_speed, self.params, gap=gap, lead_speed=lead_speed
            )
            if self.speed + acceleration * substep < 0.0:
                # Stops inside this substep. IDM never reverses.
                travel = self.speed**2 / (-2.0 * acceleration)
                self.speed = 0.0
            else:
                travel = self.speed * substep + 0.5 * acceleration * substep**2
                self.speed += acceleration * substep
            self.s += travel
            self.acceleration = acceleration
        return self.pose()


def _speeds(track):
    return np.linalg.norm(np.diff(track.xy, axis=0), axis=1) / np.diff(track.timestamps)


def is_parked(track, params):
    """True when the track never reaches ``parked_speed``, or has one sample."""
    if track.timestamps.size < 2:
        return True
    return float(_speeds(track).max()) < params.parked_speed


def _ego(scene):
    ego = next((agent for agent in scene.agents if agent.agent_id == scene.ego_id), None)
    if ego is None:
        raise ValueError(f"{scene.scene_id} needs an ego track for the IDM ego")
    return ego


def _states_by_time(tracks):
    """Agent states keyed by timestamp. Velocity is a finite difference."""
    grouped = {}
    for track in tracks:
        count = track.timestamps.size
        for index in range(count):
            if count < 2:
                velocity = np.zeros(2)
            else:
                ahead = min(index + 1, count - 1)
                behind = ahead - 1
                velocity = (track.xy[ahead] - track.xy[behind]) / (
                    track.timestamps[ahead] - track.timestamps[behind]
                )
            grouped.setdefault(_time_key(track.timestamps[index]), []).append(
                AgentState(
                    xy=track.xy[index],
                    heading=float(track.heading[index]),
                    velocity=velocity,
                    length=track.length,
                    width=track.width,
                )
            )
    return grouped


def rollout_idm_ego(scene, params=None):
    """IDM ego track on the logged ego's timestamps, against recorded agents."""
    params = params or IDMParams()
    ego = _ego(scene)
    if is_parked(ego, params):
        return ego
    logged_speed = _speeds(ego)

    desired_speed = params.desired_speed or float(logged_speed.max())
    driver = IDMEgo(
        ReferencePath(ego.xy, float(ego.heading[0])),
        speed=float(logged_speed[0]),
        desired_speed=desired_speed,
        length=ego.length,
        width=ego.width,
        params=params,
    )
    others = _states_by_time(agent for agent in scene.agents if agent.agent_id != ego.agent_id)
    xy = []
    heading = []
    pose = driver.pose()
    for index, timestamp in enumerate(ego.timestamps):
        if index > 0:
            dt = float(timestamp - ego.timestamps[index - 1])
            pose = driver.step(dt, others.get(_time_key(ego.timestamps[index - 1]), []))
        xy.append(pose[0])
        heading.append(pose[1])
    return AgentTrack(
        agent_id=ego.agent_id,
        category=ego.category,
        xy=np.stack(xy),
        heading=np.array(heading),
        timestamps=ego.timestamps.copy(),
        length=ego.length,
        width=ego.width,
    )


def with_idm_ego(scene, params=None):
    """The scene with its logged ego replaced by the IDM ego."""
    idm = rollout_idm_ego(scene, params)
    agents = tuple(idm if agent.agent_id == scene.ego_id else agent for agent in scene.agents)
    return dataclasses.replace(scene, agents=agents)


def main(argv=None):
    repo_root = Path(__file__).resolve().parents[1]
    dataroot = Path(os.environ.get("NUSCENES_DATAROOT", repo_root / "data" / "nuscenes"))
    cache = Path(os.environ.get("TRAJDATA_CACHE", repo_root / "data" / "cache"))
    try:
        scenes = load_mini_scenes(dataroot, cache)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    params = IDMParams()
    idm_scenes = tuple(with_idm_ego(scene, params) for scene in scenes)
    parked = sum(is_parked(_ego(scene), params) for scene in scenes)
    print("the other agents replay their logged tracks and do not react to the IDM ego.")
    print(f"scenes with a parked logged ego kept as logged: {parked} of {len(scenes)}")
    print(_format_block("criticality_logged_ego:", criticality(scenes)))
    print(_format_block("criticality_idm_ego:", criticality(idm_scenes)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

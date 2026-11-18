#!/usr/bin/env python
"""Score nuScenes mini scenes on realism, rule keeping, and criticality.

The three scores stay separate. Realism is a Wasserstein distance on pooled
kinematics. Rule keeping is a set of rates for agents that are not the
designated adversary and not the ego. Criticality compares the ego with the
other agents and is the function the IDM ego will call later.

A scene is a list of tracks in world coordinates. Pass a map query only when
scoring rule keeping. The query's ``classify(xy, heading)`` returns
``("lane", lane_heading)``, ``("drivable", None)``, or ``("offroad", None)``.
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.stats import wasserstein_distance

# nuScenes keyframes are 2 Hz. Used when a track does not carry timestamps.
DEFAULT_DT = 0.5
WRONG_WAY_HEADING = np.pi / 2
NEAR_MISS_M = 1.0
MAP_RULE_CATEGORIES = ("VEHICLE",)

DEFAULT_EXTENT = {
    "VEHICLE": (4.084, 1.73),
    "PEDESTRIAN": (0.7, 0.7),
    "BICYCLE": (1.8, 0.6),
    "MOTORCYCLE": (2.0, 0.7),
    "UNKNOWN": (0.7, 0.7),
}


@dataclass
class AgentTrack:
    agent_id: str
    category: str
    xy: np.ndarray
    heading: np.ndarray
    timestamps: np.ndarray
    length: float
    width: float

    def __post_init__(self):
        self.xy = np.asarray(self.xy, dtype=np.float64)
        self.heading = np.asarray(self.heading, dtype=np.float64)
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
        if self.xy.ndim != 2 or self.xy.shape[1] != 2:
            raise ValueError(f"{self.agent_id} xy must have shape (T, 2)")
        if self.heading.shape != (self.xy.shape[0],):
            raise ValueError(f"{self.agent_id} heading length does not match xy")
        if self.timestamps.shape != (self.xy.shape[0],):
            raise ValueError(f"{self.agent_id} timestamps length does not match xy")
        if self.length <= 0 or self.width <= 0:
            raise ValueError(f"{self.agent_id} extent must be positive")


@dataclass
class Scene:
    scene_id: str
    agents: Tuple[AgentTrack, ...]
    map_query: object = None
    ego_id: Optional[str] = None
    adversary_ids: Tuple[str, ...] = ()


def angle_diff(heading, reference):
    """Smallest signed difference ``heading - reference``, in radians."""
    return (heading - reference + np.pi) % (2 * np.pi) - np.pi


def kinematics(track):
    """Speed, acceleration, jerk, and yaw rate from one track.

    Speed and yaw rate are one step shorter than the track. Acceleration and
    jerk drop one further step each. A track that is too short contributes an
    empty array for the features it cannot support.
    """
    dt = np.diff(track.timestamps)
    if np.any(dt <= 0):
        raise ValueError(f"{track.agent_id} timestamps must be strictly increasing")
    empty = np.zeros((0,), dtype=np.float64)
    if dt.size == 0:
        return {"speed": empty, "acceleration": empty, "jerk": empty, "yaw_rate": empty}

    speed = np.linalg.norm(np.diff(track.xy, axis=0), axis=1) / dt
    yaw_rate = angle_diff(track.heading[1:], track.heading[:-1]) / dt
    if speed.size < 2:
        return {"speed": speed, "acceleration": empty, "jerk": empty, "yaw_rate": yaw_rate}

    # Speeds live halfway between positions. The interval between two speeds
    # is the average of the position intervals on either side.
    accel_dt = 0.5 * (dt[:-1] + dt[1:])
    acceleration = np.diff(speed) / accel_dt
    if acceleration.size < 2:
        return {
            "speed": speed,
            "acceleration": acceleration,
            "jerk": empty,
            "yaw_rate": yaw_rate,
        }
    jerk_dt = 0.5 * (accel_dt[:-1] + accel_dt[1:])
    jerk = np.diff(acceleration) / jerk_dt
    return {
        "speed": speed,
        "acceleration": acceleration,
        "jerk": jerk,
        "yaw_rate": yaw_rate,
    }


def _pooled(scenes, feature):
    parts = []
    for scene in scenes:
        for track in scene.agents:
            values = kinematics(track)[feature]
            values = values[np.isfinite(values)]
            if values.size:
                parts.append(values)
    if not parts:
        return np.zeros((0,), dtype=np.float64)
    return np.concatenate(parts)


def realism(reference, generated):
    """Wasserstein distance between pooled kinematics of two scene sets.

    Distances are in the unit of each feature: m/s, m/s^2, m/s^3, and rad/s.
    An empty feature on either side is reported as NaN.
    """
    distances = {}
    for feature in ("speed", "acceleration", "jerk", "yaw_rate"):
        left = _pooled(reference, feature)
        right = _pooled(generated, feature)
        if left.size == 0 or right.size == 0:
            distances[feature] = float("nan")
        else:
            distances[feature] = float(wasserstein_distance(left, right))
    return distances


def _corners(xy, heading, length, width):
    forward = np.array([np.cos(heading), np.sin(heading)])
    left = np.array([-np.sin(heading), np.cos(heading)])
    dx = forward * (length / 2)
    dy = left * (width / 2)
    return np.stack([xy + dx + dy, xy + dx - dy, xy - dx - dy, xy - dx + dy])


def _axes(corners):
    edges = np.roll(corners, -1, axis=0) - corners
    normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return normals / norms


def rectangles_overlap(first, second):
    for axis in np.concatenate([_axes(first), _axes(second)]):
        proj_a = first @ axis
        proj_b = second @ axis
        if proj_a.max() < proj_b.min() - 1e-8 or proj_b.max() < proj_a.min() - 1e-8:
            return False
    return True


def _point_segment_distance(point, start, end):
    edge = end - start
    denom = np.dot(edge, edge)
    if denom <= 1e-12:
        return float(np.linalg.norm(point - start))
    scale = np.clip(np.dot(point - start, edge) / denom, 0.0, 1.0)
    return float(np.linalg.norm(point - (start + scale * edge)))


def rectangle_gap(first, second):
    """Zero when the rectangles overlap, otherwise the edge-to-edge distance."""
    if rectangles_overlap(first, second):
        return 0.0
    gap = np.inf
    for polygon, other in ((first, second), (second, first)):
        for point in polygon:
            for index in range(len(other)):
                gap = min(
                    gap,
                    _point_segment_distance(point, other[index], other[(index + 1) % len(other)]),
                )
    return float(gap)


def _time_key(timestamp):
    return round(float(timestamp), 6)


def _agents_at_time(agents):
    grouped = {}
    for agent in agents:
        for index, timestamp in enumerate(agent.timestamps):
            grouped.setdefault(_time_key(timestamp), []).append((agent, index))
    return grouped


def _rule_agents(scene):
    excluded = set(scene.adversary_ids)
    if scene.ego_id is not None:
        excluded.add(scene.ego_id)
    return tuple(agent for agent in scene.agents if agent.agent_id not in excluded)


def rule_keeping(scenes):
    """Off-road, wrong-way, and collision rates for background agents.

    Off-road and wrong-way count vehicle timesteps only. A vehicle in a
    drivable area that is not a lane is on the road and is not wrong-way.
    Wrong-way uses lane timesteps as the denominator. Collisions count a
    background agent timestep once if its box overlaps any other background
    agent at that time.
    """
    offroad = 0
    offroad_total = 0
    wrong_way = 0
    lane_total = 0
    colliding_steps = 0
    collision_total = 0

    for scene in scenes:
        if scene.map_query is None:
            raise ValueError(f"{scene.scene_id} needs a map query for rule keeping")
        agents = _rule_agents(scene)
        for agent in agents:
            collision_total += int(agent.timestamps.size)
            if agent.category not in MAP_RULE_CATEGORIES:
                continue
            for xy, heading in zip(agent.xy, agent.heading):
                kind, lane_heading = scene.map_query.classify(xy, float(heading))
                offroad_total += 1
                if kind == "offroad":
                    offroad += 1
                elif kind == "lane":
                    lane_total += 1
                    if abs(float(angle_diff(heading, lane_heading))) > WRONG_WAY_HEADING:
                        wrong_way += 1

        for present in _agents_at_time(agents).values():
            boxes = [
                _corners(agent.xy[index], float(agent.heading[index]), agent.length, agent.width)
                for agent, index in present
            ]
            hit = [False] * len(boxes)
            for left in range(len(boxes)):
                for right in range(left + 1, len(boxes)):
                    if rectangles_overlap(boxes[left], boxes[right]):
                        hit[left] = True
                        hit[right] = True
            colliding_steps += sum(hit)

    def _rate(count, total):
        if total == 0:
            return float("nan")
        return count / total

    return {
        "offroad_rate": _rate(offroad, offroad_total),
        "wrong_way_rate": _rate(wrong_way, lane_total),
        "collision_rate": _rate(colliding_steps, collision_total),
    }


def _closing_ttc(ego, ego_index, other, other_index):
    """Seconds until the boxes meet if both keep their current velocity.

    Zero when the boxes already overlap. Infinite when the centers are not
    closing. Velocity is the forward difference, so the last sample of a track
    has no TTC of its own.
    """
    if ego_index >= ego.timestamps.size - 1 or other_index >= other.timestamps.size - 1:
        return None
    ego_dt = float(ego.timestamps[ego_index + 1] - ego.timestamps[ego_index])
    other_dt = float(other.timestamps[other_index + 1] - other.timestamps[other_index])
    ego_box = _corners(ego.xy[ego_index], float(ego.heading[ego_index]), ego.length, ego.width)
    other_box = _corners(
        other.xy[other_index], float(other.heading[other_index]), other.length, other.width
    )
    gap = rectangle_gap(ego_box, other_box)
    if gap == 0.0:
        return 0.0
    ego_velocity = (ego.xy[ego_index + 1] - ego.xy[ego_index]) / ego_dt
    other_velocity = (other.xy[other_index + 1] - other.xy[other_index]) / other_dt
    relative_position = other.xy[other_index] - ego.xy[ego_index]
    distance = float(np.linalg.norm(relative_position))
    if distance <= 1e-9:
        return 0.0
    relative_velocity = other_velocity - ego_velocity
    closing = -float(np.dot(relative_position, relative_velocity)) / distance
    if closing <= 1e-6:
        return float("inf")
    return gap / closing


def criticality(scenes, near_miss_m=NEAR_MISS_M):
    """Ego collision rate, near-miss rate, and minimum time-to-collision.

    A near miss is a positive box gap at or below ``near_miss_m``. A scene
    with no other agent leaves the collision and near-miss rates at zero and
    the time-to-collision infinite. Every scene must name an ego.
    """
    collisions = 0
    near_misses = 0
    per_scene_ttc = []
    if len(scenes) == 0:
        return {
            "collision_rate": float("nan"),
            "near_miss_rate": float("nan"),
            "min_ttc_s": float("nan"),
            "mean_min_ttc_s": float("nan"),
        }

    for scene in scenes:
        ego = next((agent for agent in scene.agents if agent.agent_id == scene.ego_id), None)
        if ego is None:
            raise ValueError(f"{scene.scene_id} needs an ego track for criticality")
        others = tuple(agent for agent in scene.agents if agent.agent_id != ego.agent_id)
        other_at = {}
        for other in others:
            for index, timestamp in enumerate(other.timestamps):
                other_at.setdefault(_time_key(timestamp), []).append((other, index))

        collided = False
        near = False
        scene_ttc = np.inf
        for ego_index, timestamp in enumerate(ego.timestamps):
            ego_box = _corners(
                ego.xy[ego_index], float(ego.heading[ego_index]), ego.length, ego.width
            )
            for other, other_index in other_at.get(_time_key(timestamp), []):
                other_box = _corners(
                    other.xy[other_index],
                    float(other.heading[other_index]),
                    other.length,
                    other.width,
                )
                gap = rectangle_gap(ego_box, other_box)
                if gap == 0.0:
                    collided = True
                elif gap <= near_miss_m:
                    near = True
                ttc = _closing_ttc(ego, ego_index, other, other_index)
                if ttc is not None:
                    scene_ttc = min(scene_ttc, ttc)
        collisions += int(collided)
        near_misses += int(near)
        per_scene_ttc.append(scene_ttc)

    count = len(scenes)
    return {
        "collision_rate": collisions / count,
        "near_miss_rate": near_misses / count,
        "min_ttc_s": float(np.min(per_scene_ttc)),
        "mean_min_ttc_s": float(np.mean(per_scene_ttc)),
    }


def split_scenes(scenes):
    """Split scenes into two halves ordered by scene id."""
    ordered = tuple(sorted(scenes, key=lambda scene: scene.scene_id))
    mid = len(ordered) // 2
    return ordered[:mid], ordered[mid:]


def score(reference, generated, rule_scenes, include_criticality=False, near_miss_m=NEAR_MISS_M):
    """Compute the scores the report will show.

    ``reference`` and ``generated`` are the two pools compared by realism.
    Rule keeping, and criticality when requested, use ``rule_scenes``.
    """
    result = {
        "realism": realism(reference, generated),
        "rule_keeping": rule_keeping(rule_scenes),
    }
    if include_criticality:
        result["criticality"] = criticality(rule_scenes, near_miss_m=near_miss_m)
    return result


class TrajdataMap:
    """Lane, drivable-area, and off-road labels from a trajdata vector map."""

    def __init__(self, vector_map):
        import matplotlib.path as mpath

        self.vector_map = vector_map
        areas = vector_map.elements.get(_map_element_type().ROAD_AREA, {})
        prepared = []
        for area in areas.values():
            exterior = np.asarray(area.exterior_polygon.xy, dtype=np.float64)
            prepared.append(
                (
                    mpath.Path(exterior),
                    float(exterior[:, 0].min()),
                    float(exterior[:, 1].min()),
                    float(exterior[:, 0].max()),
                    float(exterior[:, 1].max()),
                    tuple(mpath.Path(np.asarray(hole.xy)) for hole in area.interior_holes),
                )
            )
        self._areas = tuple(prepared)

    def classify(self, xy, heading):
        xyzh = np.array([xy[0], xy[1], 0.0, heading], dtype=np.float64)
        # Heading is not a filter here. A vehicle driving against the lane is
        # still in that lane, and the wrong-way rate is what records it.
        lanes = self.vector_map.get_current_lane(xyzh, max_heading_error=np.pi)
        if lanes:
            lane_heading = min(
                (_lane_heading(lane, xy) for lane in lanes),
                key=lambda candidate: abs(angle_diff(heading, candidate)),
            )
            return "lane", lane_heading
        point = (float(xy[0]), float(xy[1]))
        for exterior, min_x, min_y, max_x, max_y, holes in self._areas:
            if point[0] < min_x or point[0] > max_x or point[1] < min_y or point[1] > max_y:
                continue
            if not exterior.contains_point(point, radius=1e-6):
                continue
            if any(hole.contains_point(point, radius=1e-6) for hole in holes):
                continue
            return "drivable", None
        return "offroad", None


def _map_element_type():
    from trajdata.maps.vec_map_elements import MapElementType

    return MapElementType


def _lane_heading(lane, xy):
    projected = lane.center.project_onto(np.array([[xy[0], xy[1], 0.0]], dtype=np.float64))
    return float(projected[0, 3])


def _yaw_from_quaternion(rotation):
    """Heading of a nuScenes ``w, x, y, z`` quaternion."""
    w, x, y, z = rotation
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _category_name(nuscenes_category):
    if nuscenes_category.startswith("vehicle.bicycle"):
        return "BICYCLE"
    if nuscenes_category.startswith("vehicle.motorcycle"):
        return "MOTORCYCLE"
    if nuscenes_category.startswith("vehicle"):
        return "VEHICLE"
    if nuscenes_category.startswith("human"):
        return "PEDESTRIAN"
    return "UNKNOWN"


def _track_from_samples(agent_id, category, samples, length, width):
    samples = sorted(samples, key=lambda item: item[0])
    timestamps = np.array([item[0] for item in samples], dtype=np.float64)
    xy = np.array([item[1] for item in samples], dtype=np.float64)
    heading = np.array([item[2] for item in samples], dtype=np.float64)
    keep = np.ones(timestamps.shape[0], dtype=bool)
    keep[1:] = np.diff(timestamps) > 1e-6
    return AgentTrack(
        agent_id=agent_id,
        category=category,
        xy=xy[keep],
        heading=heading[keep],
        timestamps=timestamps[keep],
        length=length,
        width=width,
    )


def load_mini_scenes(dataroot, cache_location, max_scenes=None):
    """Load nuScenes mini scenes with trajdata vector maps.

    The vector-map cache is the one written by ``scripts/load_one_scene.py``.
    """
    from nuscenes.nuscenes import NuScenes
    from trajdata.maps.map_api import MapAPI

    dataroot = Path(dataroot)
    if not (dataroot / "v1.0-mini").is_dir() or not (dataroot / "maps").is_dir():
        raise FileNotFoundError(f"nuScenes mini data not found at {dataroot}")

    nusc = NuScenes(version="v1.0-mini", dataroot=str(dataroot), verbose=False)
    maps = MapAPI(Path(cache_location))
    map_by_location = {}
    scenes = []
    for scene_record in nusc.scene:
        if max_scenes is not None and len(scenes) >= max_scenes:
            break
        log = nusc.get("log", scene_record["log_token"])
        location = log["location"]
        if location not in map_by_location:
            vector_map = maps.get_map(
                f"nusc_mini:{location}",
                None,
                incl_road_lanes=True,
                incl_road_areas=True,
            )
            map_by_location[location] = TrajdataMap(vector_map)

        series = {}
        token = scene_record["first_sample_token"]
        while token:
            sample = nusc.get("sample", token)
            timestamp = sample["timestamp"] * 1e-6
            lidar = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            ego_pose = nusc.get("ego_pose", lidar["ego_pose_token"])
            series.setdefault(
                "ego",
                {"category": "VEHICLE", "length": 4.084, "width": 1.73, "samples": []},
            )
            series["ego"]["samples"].append(
                (
                    timestamp,
                    (ego_pose["translation"][0], ego_pose["translation"][1]),
                    _yaw_from_quaternion(ego_pose["rotation"]),
                )
            )
            for ann_token in sample["anns"]:
                ann = nusc.get("sample_annotation", ann_token)
                width, length, _height = ann["size"]
                bucket = series.setdefault(
                    ann["instance_token"],
                    {
                        "category": _category_name(ann["category_name"]),
                        "length": max(float(length), 0.2),
                        "width": max(float(width), 0.2),
                        "samples": [],
                    },
                )
                bucket["samples"].append(
                    (
                        timestamp,
                        (ann["translation"][0], ann["translation"][1]),
                        _yaw_from_quaternion(ann["rotation"]),
                    )
                )
            token = sample["next"]

        agents = tuple(
            _track_from_samples(
                agent_id,
                bucket["category"],
                bucket["samples"],
                bucket["length"],
                bucket["width"],
            )
            for agent_id, bucket in series.items()
            if bucket["samples"]
        )
        scenes.append(
            Scene(
                scene_id=scene_record["name"],
                agents=agents,
                map_query=map_by_location[location],
                ego_id="ego",
            )
        )
    return tuple(scenes)


def _format_block(title, values):
    lines = [title]
    for key, value in values.items():
        if np.isnan(value):
            rendered = "nan"
        elif np.isinf(value):
            rendered = "inf"
        else:
            rendered = f"{value:.6f}"
        lines.append(f"  {key}: {rendered}")
    return "\n".join(lines)


def main(argv=None):
    args = argv if argv is not None else sys.argv[1:]
    include_criticality = "--logged-ego" in args
    repo_root = Path(__file__).resolve().parents[1]
    dataroot = Path(os.environ.get("NUSCENES_DATAROOT", repo_root / "data" / "nuscenes"))
    cache = Path(os.environ.get("TRAJDATA_CACHE", repo_root / "data" / "cache"))
    try:
        scenes = load_mini_scenes(dataroot, cache)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    if len(scenes) < 2:
        print("need at least two scenes to compare realism", file=sys.stderr)
        return 1
    reference, generated = split_scenes(scenes)
    result = score(reference, generated, scenes, include_criticality=include_criticality)
    print(
        "realism compares the first half of the mini scenes with the second half, "
        "ordered by scene id."
    )
    print(_format_block("realism_wasserstein:", result["realism"]))
    print(_format_block("rule_keeping:", result["rule_keeping"]))
    if include_criticality:
        print("criticality uses the logged ego. The IDM ego will call the same function.")
        print(_format_block("criticality_logged_ego:", result["criticality"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

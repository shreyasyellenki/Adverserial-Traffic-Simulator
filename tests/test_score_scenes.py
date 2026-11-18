"""Tests for the realism, rule-keeping, and criticality scores.

Synthetic tracks cover the metric math. The last test loads one nuScenes mini
scene when the local data and vector-map cache are present.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.score_scenes import (  # noqa: E402
    AgentTrack,
    Scene,
    angle_diff,
    criticality,
    kinematics,
    load_mini_scenes,
    realism,
    rectangle_gap,
    rectangles_overlap,
    rule_keeping,
    score,
    split_scenes,
)


def track(agent_id, xy, heading, timestamps, category="VEHICLE", length=4.0, width=2.0):
    return AgentTrack(
        agent_id=agent_id,
        category=category,
        xy=np.asarray(xy, dtype=np.float64),
        heading=np.asarray(heading, dtype=np.float64),
        timestamps=np.asarray(timestamps, dtype=np.float64),
        length=length,
        width=width,
    )


def scene(scene_id, agents, map_query=None, ego_id=None, adversary_ids=()):
    return Scene(
        scene_id=scene_id,
        agents=tuple(agents),
        map_query=map_query,
        ego_id=ego_id,
        adversary_ids=tuple(adversary_ids),
    )


class TableMap:
    """Point labels for rule-keeping tests. Keys are rounded xy pairs."""

    def __init__(self, table):
        self.table = table

    def classify(self, xy, heading):
        del heading
        key = (round(float(xy[0]), 3), round(float(xy[1]), 3))
        return self.table[key]


def constant_speed_track(agent_id, speed, steps=4, dt=1.0):
    timestamps = np.arange(steps) * dt
    xy = np.stack([speed * timestamps, np.zeros(steps)], axis=1)
    heading = np.zeros(steps)
    return track(agent_id, xy, heading, timestamps)


class TestKinematics:
    def test_constant_velocity_has_zero_accel_and_jerk(self):
        values = kinematics(constant_speed_track("a", speed=10.0))
        np.testing.assert_allclose(values["speed"], [10, 10, 10])
        np.testing.assert_allclose(values["acceleration"], [0, 0])
        np.testing.assert_allclose(values["jerk"], [0])
        np.testing.assert_allclose(values["yaw_rate"], [0, 0, 0])

    def test_constant_acceleration_has_zero_jerk(self):
        # Positions 0, 0, 1, 3, 6 at 1 second steps: speeds 0, 1, 2, 3.
        agent = track("a", [[0, 0], [0, 0], [1, 0], [3, 0], [6, 0]], [0, 0, 0, 0, 0], [0, 1, 2, 3, 4])
        values = kinematics(agent)
        np.testing.assert_allclose(values["speed"], [0, 1, 2, 3])
        np.testing.assert_allclose(values["acceleration"], [1, 1, 1])
        np.testing.assert_allclose(values["jerk"], [0, 0])

    def test_yaw_rate_uses_the_short_way_around_the_circle(self):
        agent = track("a", [[0, 0], [1, 0]], [0.1, 2 * np.pi - 0.1], [0, 1])
        values = kinematics(agent)
        np.testing.assert_allclose(values["yaw_rate"], [-0.2])

    def test_angle_diff_is_signed_and_wrapped(self):
        assert angle_diff(0.2, 0.0) == pytest.approx(0.2)
        assert angle_diff(0.0, 0.2) == pytest.approx(-0.2)
        assert angle_diff(0.1, 2 * np.pi - 0.1) == pytest.approx(0.2)

    def test_short_track_leaves_higher_derivatives_empty(self):
        agent = track("a", [[0, 0], [1, 0]], [0, 0], [0, 1])
        values = kinematics(agent)
        assert values["speed"].tolist() == [1]
        assert values["acceleration"].size == 0
        assert values["jerk"].size == 0

    def test_timestamps_must_increase(self):
        agent = track("a", [[0, 0], [1, 0]], [0, 0], [0, 0])
        with pytest.raises(ValueError, match="strictly increasing"):
            kinematics(agent)

    def test_rejects_a_bad_extent(self):
        with pytest.raises(ValueError, match="extent"):
            track("a", [[0, 0]], [0], [0], length=0)


class TestRealism:
    def test_identical_pools_have_zero_distance(self):
        fleet = [scene("s", [constant_speed_track("a", 10.0), constant_speed_track("b", 5.0)])]
        distances = realism(fleet, fleet)
        assert distances["speed"] == pytest.approx(0.0)
        assert distances["acceleration"] == pytest.approx(0.0)
        assert distances["jerk"] == pytest.approx(0.0)
        assert distances["yaw_rate"] == pytest.approx(0.0)

    def test_uniform_speed_shift_is_the_wasserstein_distance(self):
        reference = [scene("s", [constant_speed_track("a", 10.0)])]
        generated = [scene("s", [constant_speed_track("a", 12.0)])]
        distances = realism(reference, generated)
        assert distances["speed"] == pytest.approx(2.0)
        assert distances["acceleration"] == pytest.approx(0.0)

    def test_pools_agents_across_scenes(self):
        reference = [
            scene("s1", [constant_speed_track("a", 0.0)]),
            scene("s2", [constant_speed_track("b", 0.0)]),
        ]
        generated = [
            scene("s1", [constant_speed_track("a", 4.0)]),
            scene("s2", [constant_speed_track("b", 0.0)]),
        ]
        # Pooled speeds are {0,0,0} against {4,4,4, 0,0,0}. Each track has 3 speed samples.
        assert realism(reference, generated)["speed"] == pytest.approx(2.0)

    def test_missing_jerk_is_nan_rather_than_zero(self):
        short = [scene("s", [track("a", [[0, 0], [1, 0], [2, 0]], [0, 0, 0], [0, 1, 2])])]
        distances = realism(short, short)
        assert distances["speed"] == pytest.approx(0.0)
        assert np.isnan(distances["jerk"])

    def test_yaw_rate_distance(self):
        straight = [scene("s", [constant_speed_track("a", 1.0)])]
        turning = [
            scene(
                "s",
                [track("a", [[0, 0], [1, 0], [2, 0], [3, 0]], [0, 0.5, 1.0, 1.5], [0, 1, 2, 3])],
            )
        ]
        assert realism(straight, turning)["yaw_rate"] == pytest.approx(0.5)


class TestBoxes:
    def test_overlap_and_gap_for_axis_aligned_vehicles(self):
        # Length 4, width 2. Half-length is 2, so centers 3 m apart overlap and
        # centers 5 m apart leave a 1 m gap.
        left = _box(0.0)
        overlapping = _box(3.0)
        separated = _box(5.0)
        assert rectangles_overlap(left, overlapping)
        assert rectangle_gap(left, overlapping) == pytest.approx(0.0)
        assert not rectangles_overlap(left, separated)
        assert rectangle_gap(left, separated) == pytest.approx(1.0)

    def test_rotated_boxes_that_miss_each_other(self):
        # Two thin boxes cross nearby but their rectangles do not touch.
        horizontal = _box(0.0, heading=0.0, length=4.0, width=0.2)
        # The vertical box starts 0.9 m above the horizontal box.
        vertical = _box_at(0.0, 2.0, heading=np.pi / 2, length=2.0, width=0.2)
        assert not rectangles_overlap(horizontal, vertical)
        assert rectangle_gap(horizontal, vertical) == pytest.approx(0.9)


def _box(center_x, heading=0.0, length=4.0, width=2.0):
    from scripts.score_scenes import _corners

    return _corners(np.array([center_x, 0.0]), heading, length, width)


def _box_at(center_x, center_y, heading, length, width):
    from scripts.score_scenes import _corners

    return _corners(np.array([center_x, center_y]), heading, length, width)


class TestRuleKeeping:
    def test_offroad_wrong_way_and_collision_rates(self):
        labels = {
            (0.0, 0.0): ("lane", 0.0),
            (1.0, 0.0): ("lane", 0.0),
            (-1.0, 0.0): ("offroad", None),
            (2.0, 0.0): ("drivable", None),
            (10.0, 0.0): ("lane", 0.0),
        }
        vehicle = track(
            "car",
            [[0, 0], [1, 0], [-1, 0], [2, 0]],
            [0.0, np.pi, 0.0, np.pi],
            [0, 1, 2, 3],
        )
        other = track(
            "other",
            [[0, 0], [10, 0], [10, 0], [10, 0]],
            [0, 0, 0, 0],
            [0, 1, 2, 3],
            category="PEDESTRIAN",
            length=0.7,
            width=0.7,
        )
        result = rule_keeping([scene("s", [vehicle, other], map_query=TableMap(labels))])
        # One of four vehicle steps is off the road. One of the two lane steps
        # points backward. The cars overlap at the first step only, so one of
        # eight agent-timesteps is colliding for each car: two hits / eight steps.
        assert result["offroad_rate"] == pytest.approx(0.25)
        assert result["wrong_way_rate"] == pytest.approx(0.5)
        assert result["collision_rate"] == pytest.approx(2 / 8)

    def test_drivable_area_is_not_wrong_way(self):
        labels = {(0.0, 0.0): ("drivable", None)}
        vehicle = track("car", [[0, 0]], [np.pi], [0])
        result = rule_keeping([scene("s", [vehicle], map_query=TableMap(labels))])
        assert result["offroad_rate"] == pytest.approx(0.0)
        assert np.isnan(result["wrong_way_rate"])

    def test_pedestrian_off_the_road_does_not_count_as_offroad(self):
        labels = {(0.0, 0.0): ("offroad", None)}
        person = track("ped", [[0, 0]], [0], [0], category="PEDESTRIAN", length=0.7, width=0.7)
        result = rule_keeping([scene("s", [person], map_query=TableMap(labels))])
        assert np.isnan(result["offroad_rate"])
        assert result["collision_rate"] == pytest.approx(0.0)

    def test_adversary_and_ego_are_left_out_of_the_rates(self):
        labels = {(0.0, 0.0): ("offroad", None), (5.0, 0.0): ("lane", 0.0)}
        adversary = track("adv", [[0, 0]], [np.pi], [0])
        ego = track("ego", [[0, 0]], [np.pi], [0])
        background = track("bg", [[5, 0]], [0], [0])
        result = rule_keeping(
            [
                scene(
                    "s",
                    [adversary, ego, background],
                    map_query=TableMap(labels),
                    ego_id="ego",
                    adversary_ids=("adv",),
                )
            ]
        )
        assert result["offroad_rate"] == pytest.approx(0.0)
        assert result["wrong_way_rate"] == pytest.approx(0.0)
        assert result["collision_rate"] == pytest.approx(0.0)

    def test_background_collision_still_counts_when_an_adversary_is_present(self):
        labels = {(0.0, 0.0): ("lane", 0.0)}
        first = track("a", [[0, 0]], [0], [0])
        second = track("b", [[0, 0]], [0], [0])
        adversary = track("adv", [[0, 0]], [0], [0])
        result = rule_keeping(
            [
                scene(
                    "s",
                    [first, second, adversary],
                    map_query=TableMap(labels),
                    adversary_ids=("adv",),
                )
            ]
        )
        assert result["collision_rate"] == pytest.approx(1.0)

    def test_agents_at_different_times_do_not_collide(self):
        labels = {(0.0, 0.0): ("lane", 0.0)}
        first = track("a", [[0, 0]], [0], [0])
        second = track("b", [[0, 0]], [0], [1])
        result = rule_keeping([scene("s", [first, second], map_query=TableMap(labels))])
        assert result["collision_rate"] == pytest.approx(0.0)

    def test_missing_map_raises(self):
        with pytest.raises(ValueError, match="map query"):
            rule_keeping([scene("s", [constant_speed_track("a", 1.0)])])


class TestCriticality:
    def test_closing_vehicles_have_a_known_time_to_collision(self):
        # Boxes are 4 m long, so a 10 m center gap leaves 6 m between bumpers.
        # The ego covers that gap at 5 m/s.
        ego = track("ego", [[0, 0], [2.5, 0]], [0, 0], [0, 0.5])
        other = track("parked", [[10, 0], [10, 0]], [0, 0], [0, 0.5])
        result = criticality([scene("s", [ego, other], ego_id="ego")])
        assert result["collision_rate"] == pytest.approx(0.0)
        assert result["near_miss_rate"] == pytest.approx(0.0)
        assert result["min_ttc_s"] == pytest.approx(1.2)
        assert result["mean_min_ttc_s"] == pytest.approx(1.2)

    def test_overlap_is_a_collision_and_zero_time_to_collision(self):
        ego = track("ego", [[0, 0], [0, 0]], [0, 0], [0, 1])
        other = track("other", [[1, 0], [1, 0]], [0, 0], [0, 1])
        result = criticality([scene("s", [ego, other], ego_id="ego")])
        assert result["collision_rate"] == pytest.approx(1.0)
        assert result["min_ttc_s"] == pytest.approx(0.0)

    def test_one_meter_gap_is_a_near_miss_and_not_a_collision(self):
        # Centers 5 m apart with length 4 leave a 1 m gap, the default threshold.
        ego = track("ego", [[0, 0], [0, 0]], [0, 0], [0, 1])
        other = track("other", [[5, 0], [5, 0]], [0, 0], [0, 1])
        result = criticality([scene("s", [ego, other], ego_id="ego")])
        assert result["collision_rate"] == pytest.approx(0.0)
        assert result["near_miss_rate"] == pytest.approx(1.0)
        assert result["min_ttc_s"] == np.inf

    def test_a_tighter_threshold_drops_the_near_miss(self):
        ego = track("ego", [[0, 0], [0, 0]], [0, 0], [0, 1])
        other = track("other", [[5, 0], [5, 0]], [0, 0], [0, 1])
        result = criticality([scene("s", [ego, other], ego_id="ego")], near_miss_m=0.5)
        assert result["near_miss_rate"] == pytest.approx(0.0)

    def test_diverging_agents_have_infinite_time_to_collision(self):
        ego = track("ego", [[0, 0], [5, 0]], [0, 0], [0, 1])
        other = track("behind", [[-20, 0], [-20, 0]], [0, 0], [0, 1])
        result = criticality([scene("s", [ego, other], ego_id="ego")])
        assert result["min_ttc_s"] == np.inf
        assert result["collision_rate"] == pytest.approx(0.0)

    def test_rates_aggregate_across_scenes(self):
        collision = scene(
            "hit",
            [track("ego", [[0, 0], [0, 0]], [0, 0], [0, 1]), track("car", [[0, 0], [0, 0]], [0, 0], [0, 1])],
            ego_id="ego",
        )
        clear = scene(
            "clear",
            [
                track("ego", [[0, 0], [1, 0]], [0, 0], [0, 1]),
                track("car", [[-30, 0], [-30, 0]], [0, 0], [0, 1]),
            ],
            ego_id="ego",
        )
        result = criticality([collision, clear])
        assert result["collision_rate"] == pytest.approx(0.5)
        assert result["min_ttc_s"] == pytest.approx(0.0)
        assert result["mean_min_ttc_s"] == np.inf

    def test_lone_ego_does_not_collide(self):
        result = criticality([scene("s", [constant_speed_track("ego", 5.0)], ego_id="ego")])
        assert result["collision_rate"] == pytest.approx(0.0)
        assert result["near_miss_rate"] == pytest.approx(0.0)
        assert result["min_ttc_s"] == np.inf

    def test_missing_ego_raises(self):
        with pytest.raises(ValueError, match="ego"):
            criticality([scene("s", [constant_speed_track("a", 1.0)])])

    def test_empty_input_is_nan(self):
        result = criticality([])
        assert np.isnan(result["collision_rate"])
        assert np.isnan(result["min_ttc_s"])


class TestScoreEntry:
    def test_split_is_ordered_and_stable(self):
        scenes = [scene("b", []), scene("a", []), scene("c", [])]
        first, second = split_scenes(scenes)
        assert [item.scene_id for item in first] == ["a"]
        assert [item.scene_id for item in second] == ["b", "c"]

    def test_score_keeps_the_three_metrics_apart(self):
        labels = {(0.0, 0.0): ("lane", 0.0), (10.0, 0.0): ("lane", 0.0)}
        reference = [scene("a", [constant_speed_track("car", 10.0)], map_query=TableMap(labels))]
        generated = [
            scene(
                "b",
                [
                    constant_speed_track("ego", 10.0),
                    track("other", [[10, 0], [20, 0], [30, 0], [40, 0]], [0, 0, 0, 0], [0, 1, 2, 3]),
                ],
                map_query=TableMap({(10.0 * step, 0.0): ("lane", 0.0) for step in range(5)}),
                ego_id="ego",
            )
        ]
        without_ego = score(reference, generated, generated)
        assert set(without_ego) == {"realism", "rule_keeping"}
        with_ego = score(reference, generated, generated, include_criticality=True)
        assert set(with_ego) == {"realism", "rule_keeping", "criticality"}
        assert with_ego["realism"]["speed"] == pytest.approx(0.0)
        assert with_ego["criticality"]["collision_rate"] == pytest.approx(0.0)


class TestMiniScene:
    def test_one_real_scene_is_finite_and_matches_itself(self):
        dataroot = ROOT / "data" / "nuscenes"
        cache = ROOT / "data" / "cache"
        if not (dataroot / "v1.0-mini" / "scene.json").is_file():
            pytest.skip("nuScenes mini annotations are not on disk")
        if not (cache / "nusc_mini" / "maps" / "boston-seaport.pb").is_file():
            pytest.skip("trajdata vector-map cache is not on disk")

        scenes = load_mini_scenes(dataroot, cache, max_scenes=1)
        assert len(scenes) == 1
        loaded = scenes[0]
        assert loaded.ego_id == "ego"
        assert any(agent.agent_id == "ego" for agent in loaded.agents)
        assert len(loaded.agents) > 1

        ego = next(agent for agent in loaded.agents if agent.agent_id == "ego")
        moving = np.linalg.norm(np.diff(ego.xy, axis=0), axis=1) > 0.5
        if np.any(moving):
            step = int(np.flatnonzero(moving)[0])
            displacement = ego.xy[step + 1] - ego.xy[step]
            heading_vector = np.array([np.cos(ego.heading[step]), np.sin(ego.heading[step])])
            assert np.dot(displacement, heading_vector) > 0

        distances = realism(scenes, scenes)
        for feature in ("speed", "acceleration", "yaw_rate"):
            assert distances[feature] == pytest.approx(0.0)
        rules = rule_keeping(scenes)
        for name, rate in rules.items():
            assert 0.0 <= rate <= 1.0, name
        danger = criticality(scenes)
        assert 0.0 <= danger["collision_rate"] <= 1.0
        assert 0.0 <= danger["near_miss_rate"] <= 1.0
        assert danger["min_ttc_s"] >= 0.0

"""Tests for the IDM ego.

Synthetic straight-road scenes cover the controller and lead selection. The
last test runs the IDM ego on one nuScenes mini scene when the local data and
vector-map cache are present.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.idm_ego import (  # noqa: E402
    AgentState,
    IDMEgo,
    IDMParams,
    ReferencePath,
    find_lead,
    idm_acceleration,
    rollout_idm_ego,
    with_idm_ego,
)
from scripts.score_scenes import (  # noqa: E402
    AgentTrack,
    Scene,
    _corners,
    criticality,
    load_mini_scenes,
    rectangle_gap,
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


def straight_track(agent_id, speed, steps=21, dt=0.5, start=(0.0, 0.0), length=4.0, width=2.0):
    times = np.arange(steps) * dt
    xy = np.stack([start[0] + speed * times, np.full(steps, start[1])], axis=1)
    return track(agent_id, xy, np.zeros(steps), times, length=length, width=width)


def state(xy, heading=0.0, velocity=(0.0, 0.0), length=4.0, width=2.0):
    return AgentState(
        xy=np.asarray(xy, dtype=np.float64),
        heading=heading,
        velocity=np.asarray(velocity, dtype=np.float64),
        length=length,
        width=width,
    )


def ego_scene(others, ego_speed=10.0, steps=21):
    ego = straight_track("ego", ego_speed, steps=steps)
    return Scene(scene_id="s", agents=(ego, *others), ego_id="ego")


def min_gap(first, second):
    gaps = []
    for index in range(first.timestamps.size):
        gaps.append(
            rectangle_gap(
                _corners(first.xy[index], float(first.heading[index]), first.length, first.width),
                _corners(second.xy[index], float(second.heading[index]), second.length, second.width),
            )
        )
    return min(gaps)


class TestAcceleration:
    def test_free_road_at_desired_speed_holds_speed(self):
        assert idm_acceleration(10.0, 10.0, IDMParams()) == pytest.approx(0.0)

    def test_free_road_from_rest_uses_max_accel(self):
        params = IDMParams()
        assert idm_acceleration(0.0, 10.0, params) == pytest.approx(params.max_accel)

    def test_equilibrium_gap_gives_no_acceleration_at_low_speed(self):
        params = IDMParams()
        speed = 5.0
        desired_gap = params.min_gap + speed * params.time_headway
        # Free-road term is nearly one at half the desired speed when delta is 4.
        acceleration = idm_acceleration(speed, 100.0, params, gap=desired_gap, lead_speed=speed)
        assert acceleration == pytest.approx(0.0, abs=1e-3)

    def test_closing_on_a_stopped_car_brakes(self):
        assert idm_acceleration(10.0, 10.0, IDMParams(), gap=10.0, lead_speed=0.0) < -2.0

    def test_braking_is_clipped(self):
        params = IDMParams()
        assert idm_acceleration(10.0, 10.0, params, gap=0.0, lead_speed=0.0) == pytest.approx(
            -params.max_brake
        )

    def test_desired_speed_must_be_positive(self):
        with pytest.raises(ValueError, match="desired"):
            idm_acceleration(1.0, 0.0, IDMParams())


class TestPath:
    def test_pose_interpolates_and_extends_past_the_log(self):
        path = ReferencePath([[0, 0], [10, 0], [10, 10]], 0.0)
        xy, heading = path.pose(15.0)
        assert xy == pytest.approx([10.0, 5.0])
        assert heading == pytest.approx(np.pi / 2)
        xy, _ = path.pose(30.0)
        assert xy == pytest.approx([10.0, 20.0])

    def test_stationary_log_extends_along_its_heading(self):
        path = ReferencePath([[0, 0], [0.01, 0], [0.02, 0]], np.pi / 2)
        xy, heading = path.pose(5.0)
        assert xy == pytest.approx([0.0, 5.0])
        assert heading == pytest.approx(np.pi / 2)

    def test_project_signs_the_lateral_offset(self):
        path = ReferencePath([[0, 0], [10, 0]], 0.0)
        s, lateral, _ = path.project(np.array([4.0, 1.5]), 0.0, 100.0)
        assert s == pytest.approx(4.0)
        assert lateral == pytest.approx(1.5)
        _, lateral, _ = path.project(np.array([4.0, -1.5]), 0.0, 100.0)
        assert lateral == pytest.approx(-1.5)


class TestLead:
    path = ReferencePath([[0, 0], [100, 0]], 0.0)

    def test_nearest_car_ahead_in_the_corridor_is_the_lead(self):
        neighbors = [state([30, 0], velocity=(3, 0)), state([20, 0.5], velocity=(5, 0))]
        gap, speed = find_lead(self.path, 0.0, 4.0, 2.0, neighbors, IDMParams())
        assert gap == pytest.approx(16.0)
        assert speed == pytest.approx(5.0)

    def test_adjacent_lane_and_behind_are_ignored(self):
        neighbors = [state([20, 3.7]), state([-10, 0])]
        assert find_lead(self.path, 0.0, 4.0, 2.0, neighbors, IDMParams()) == (None, None)

    def test_crossing_car_uses_its_width_along_the_path(self):
        crossing = state([20, 0], heading=np.pi / 2, velocity=(0, 5))
        gap, speed = find_lead(self.path, 0.0, 4.0, 2.0, [crossing], IDMParams())
        assert gap == pytest.approx(20.0 - 2.0 - 1.0)
        assert speed == pytest.approx(0.0)


class TestRollout:
    def test_free_road_matches_the_logged_ego(self):
        scene = ego_scene([])
        idm = rollout_idm_ego(scene)
        logged = scene.agents[0]
        assert idm.timestamps == pytest.approx(logged.timestamps)
        assert idm.xy == pytest.approx(logged.xy, abs=1e-6)

    def test_stops_behind_a_stopped_car(self):
        # IDM settles toward the minimum gap, so give it 20 s to come to rest.
        parked_car = straight_track("car", 0.0, start=(60.0, 0.0), steps=41)
        scene = ego_scene([parked_car], steps=41)
        idm = rollout_idm_ego(scene)
        assert min_gap(idm, parked_car) >= IDMParams().min_gap * 0.5
        speeds = np.linalg.norm(np.diff(idm.xy, axis=0), axis=1) / 0.5
        assert speeds[-1] == pytest.approx(0.0, abs=0.05)
        # The logged ego drives straight through the parked car.
        assert criticality([scene])["collision_rate"] == pytest.approx(1.0)
        assert criticality([with_idm_ego(scene)])["collision_rate"] == pytest.approx(0.0)

    def test_follows_a_slower_car_without_collision(self):
        slower = straight_track("car", 5.0, start=(30.0, 0.0))
        idm = rollout_idm_ego(ego_scene([slower]))
        assert min_gap(idm, slower) > 1.0
        final_speed = np.linalg.norm(idm.xy[-1] - idm.xy[-2]) / 0.5
        assert final_speed == pytest.approx(5.0, abs=1.0)

    def test_car_in_the_next_lane_does_not_slow_the_ego(self):
        neighbor = straight_track("car", 0.0, start=(30.0, 3.7))
        scene = ego_scene([neighbor])
        assert rollout_idm_ego(scene).xy == pytest.approx(scene.agents[0].xy, abs=1e-6)

    def test_parked_logged_ego_is_kept(self):
        scene = ego_scene([straight_track("car", 5.0, start=(-30.0, 0.0))], ego_speed=0.1)
        assert rollout_idm_ego(scene) is scene.agents[0]

    def test_ego_that_waits_then_drives_is_simulated_from_rest(self):
        times = np.arange(21) * 0.5
        x = np.where(times < 4.0, 0.0, 4.0 * (times - 4.0))
        waiting = track("ego", np.stack([x, np.zeros(21)], axis=1), np.zeros(21), times)
        idm = rollout_idm_ego(Scene(scene_id="s", agents=(waiting,), ego_id="ego"))
        assert idm.xy[1, 0] > 0.0
        speeds = np.linalg.norm(np.diff(idm.xy, axis=0), axis=1) / 0.5
        assert np.all(np.diff(speeds) <= IDMParams().max_accel * 0.5 + 1e-6)

    def test_missing_ego_raises(self):
        scene = Scene(scene_id="s", agents=(straight_track("car", 1.0),), ego_id="ego")
        with pytest.raises(ValueError, match="ego"):
            rollout_idm_ego(scene)


class TestStep:
    def test_step_splits_into_substeps_and_never_reverses(self):
        path = ReferencePath([[0, 0], [100, 0]], 0.0)
        driver = IDMEgo(path, speed=1.0, desired_speed=10.0, length=4.0, width=2.0)
        wall = state([5.0, 0.0])
        for _ in range(20):
            driver.step(0.5, [wall])
        assert driver.speed >= 0.0
        assert driver.s < 5.0 - 2.0 - 2.0


class TestMiniScene:
    def test_idm_ego_on_one_real_scene(self):
        dataroot = ROOT / "data" / "nuscenes"
        cache = ROOT / "data" / "cache"
        if not (dataroot / "v1.0-mini" / "scene.json").is_file():
            pytest.skip("nuScenes mini annotations are not on disk")
        if not (cache / "nusc_mini" / "maps" / "boston-seaport.pb").is_file():
            pytest.skip("trajdata vector-map cache is not on disk")

        loaded = load_mini_scenes(dataroot, cache, max_scenes=1)[0]
        replaced = with_idm_ego(loaded)
        ego = next(agent for agent in replaced.agents if agent.agent_id == "ego")
        logged = next(agent for agent in loaded.agents if agent.agent_id == "ego")
        assert ego.timestamps == pytest.approx(logged.timestamps)
        assert np.all(np.isfinite(ego.xy))
        danger = criticality([replaced])
        assert 0.0 <= danger["collision_rate"] <= 1.0
        assert danger["min_ttc_s"] >= 0.0

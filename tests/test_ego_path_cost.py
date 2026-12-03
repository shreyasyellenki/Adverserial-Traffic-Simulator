"""Tests for the ego-path guidance cost.

The loss, the adversary choice, and the launcher hook are checked with
synthetic batches. No checkpoint or GPU is required.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ego_path_cost import (  # noqa: E402
    COST_NAME,
    LYFT_VEHICLE,
    AdversaryChoice,
    EgoPathDistance,
    append_cost,
    choose_adversaries,
    ego_polyline,
    opening_speed,
    polyline_distance,
    positions_to_world,
)
from scripts.idm_ctg_adapter import world_frame  # noqa: E402
from scripts import run_ctg_guidance  # noqa: E402
from scripts.run_ctg_guidance import (  # noqa: E402
    apply_cost,
    cost_weight,
    guided_rollout_with_cost,
)


@pytest.mark.parametrize("flow", [False, True])
@pytest.mark.parametrize("new_guidance", [False, True])
def test_guidance_runner_selects_flow_only_when_requested(flow, new_guidance, tmp_path, monkeypatch):
    import runpy

    original = object()
    flow_model = object()
    composers = SimpleNamespace(DiffuserTrafficModel=original)
    monkeypatch.setitem(sys.modules, "tbsim.evaluation", SimpleNamespace(policy_composers=composers))
    monkeypatch.setitem(sys.modules, "scripts.flow_wrapper", SimpleNamespace(FlowTrafficModel=flow_model))
    editor = tmp_path / "scene_editor.py"
    editor.touch()
    monkeypatch.setattr(run_ctg_guidance, "SCENE_EDITOR", editor)
    installed = []
    monkeypatch.setattr(
        run_ctg_guidance, "install_guidance", lambda weight, **kwargs: installed.append(kwargs)
    )
    original_argv = sys.argv

    def run_editor(path, run_name):
        assert path == str(editor)
        assert run_name == "__main__"
        assert composers.DiffuserTrafficModel is (flow_model if flow else original)
        assert "--flow" not in sys.argv
        assert "--time-aligned-ego-path" not in sys.argv
        assert "--exclude-guided-from-collision" not in sys.argv
        assert sys.argv[sys.argv.index("--eval_class") + 1] == "Diffuser"
        if flow:
            assert sys.argv[sys.argv.index("--prefix") + 1] == "flow_"
        else:
            assert "--prefix" not in sys.argv

    monkeypatch.setattr(runpy, "run_path", run_editor)
    args = ["runner", "--eval_class", "Diffuser"]
    if flow:
        args.append("--flow")
    if new_guidance:
        args.extend(["--time-aligned-ego-path", "--exclude-guided-from-collision"])
    assert run_ctg_guidance.main(args) == 0
    assert installed[0].get("profile_flow", False) is flow
    assert installed[0].get("time_aligned", False) is new_guidance
    assert installed[0]["guided_collision_weight"] == (0.0 if new_guidance else None)
    assert composers.DiffuserTrafficModel is original
    assert sys.argv is original_argv


def test_flow_profile_counts_network_calls_and_removes_hook(capsys):
    network = torch.nn.Identity()
    sampler = SimpleNamespace(model=network, num_steps=10)
    model = SimpleNamespace(
        algo_config=SimpleNamespace(name="flow"),
        use_ema=False,
        nets={"policy": sampler},
    )

    def rollout(env, policy, policy_model, **kwargs):
        network(torch.zeros(1))
        network(torch.zeros(1))
        return "result"

    profiled = run_ctg_guidance.profile_flow_rollout(rollout)
    assert profiled(None, None, model, scene_indices=[1]) == "result"
    output = capsys.readouterr().out
    assert "euler_steps=10" in output
    assert "network_evaluations=2" in output
    assert "wall_time_s=" in output
    assert not network._forward_hooks


def world_matrix(yaw, origin):
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cosine, -sine, origin[0]],
            [sine, cosine, origin[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def identity_matrices(count):
    return np.repeat(np.eye(3)[None], count, axis=0)


def batch(
    centroid,
    yaw,
    target,
    names,
    types=None,
    scene_index=None,
    mask=None,
    matrices=None,
):
    centroid = np.asarray(centroid, dtype=np.float64)
    count, steps = len(names), np.asarray(target).shape[1]
    if scene_index is None:
        scene_index = np.zeros(count, dtype=np.int64)
    if mask is None:
        mask = np.ones((count, steps), dtype=bool)
    if matrices is None:
        matrices = identity_matrices(count)
    data = {
        "centroid": centroid,
        "yaw": np.asarray(yaw, dtype=np.float64),
        "target_positions": np.asarray(target, dtype=np.float64),
        "target_availabilities": np.asarray(mask, dtype=bool),
        "scene_index": np.asarray(scene_index, dtype=np.int64),
        "world_from_agent": np.asarray(matrices, dtype=np.float64),
    }
    if types is not None:
        data["type"] = np.asarray(types)
    return data


def trajectory(local_positions):
    """(B, T, 2) local positions expanded to CTG's (B, 1, T, 6) state."""
    local = np.asarray(local_positions, dtype=np.float32)
    state = np.zeros((local.shape[0], 1, local.shape[1], 6), dtype=np.float32)
    state[..., :2] = local[:, None, :, :]
    state[..., 2] = 3.0
    return torch.tensor(state, requires_grad=True)


def test_opening_speed_uses_only_the_first_future_step():
    assert opening_speed([[0.2, 0.0], [10.0, 0.0]], [True, True], dt=0.1) == pytest.approx(2.0)
    assert opening_speed([[0.04, 0.0]], [True], dt=0.1) == pytest.approx(0.4)
    assert opening_speed([[5.0, 0.0]], [False], dt=0.1) == pytest.approx(0.0)
    assert opening_speed([[np.nan, 0.0]], [True], dt=0.1) == pytest.approx(0.0)


def test_positions_to_world_matches_the_ctg_matrix():
    origin = np.array([20.0, -4.0])
    yaw = 0.7
    local = torch.tensor([[3.0, -1.0], [0.0, 2.0]], dtype=torch.float32)
    matrix = torch.tensor(world_matrix(yaw, origin), dtype=torch.float32)
    world = positions_to_world(local, matrix).detach().numpy()
    assert world == pytest.approx(world_frame(local.numpy(), origin, yaw))


def test_rotated_matrix_maps_forward_to_world_y():
    local = torch.tensor([[[[5.0, 0.0]]]], dtype=torch.float32)
    matrix = torch.tensor(world_matrix(np.pi / 2, [0.0, 0.0]), dtype=torch.float32)[None]
    world = positions_to_world(local, matrix)
    assert world[0, 0, 0].detach().numpy() == pytest.approx(np.array([0.0, 5.0]))


def test_polyline_distance_is_lateral_and_clamps_to_the_ends():
    polyline = torch.tensor([[0.0, 0.0], [10.0, 0.0]], dtype=torch.float32)
    points = torch.tensor([[4.0, 3.0], [10.0, 0.0], [14.0, 0.0], [0.0, 0.0]], dtype=torch.float32)
    distance = polyline_distance(points, polyline)
    assert distance.detach().numpy() == pytest.approx(np.array([3.0, 0.0, 4.0, 0.0]))


def test_ego_polyline_follows_the_logged_future_and_its_extension():
    points = ego_polyline(
        centroid=[1.0, 2.0],
        yaw=0.0,
        target_positions=[[4.0, 0.0], [np.nan, 0.0], [8.0, 0.0]],
        target_mask=[True, True, True],
        dt=0.5,
    )
    assert points[0] == pytest.approx(np.array([1.0, 2.0]))
    assert points[1] == pytest.approx(np.array([5.0, 2.0]))
    assert points[-1, 0] > 200.0
    assert points[-1, 1] == pytest.approx(2.0)


def test_loss_is_zero_on_the_path_and_the_lateral_offset_off_it():
    data = batch(
        centroid=[[0.0, 0.0], [0.0, 4.0]],
        yaw=[0.0, 0.0],
        target=np.stack(
            [
                [[1.0, 0.0], [2.0, 0.0]],
                [[1.0, 0.0], [2.0, 0.0]],
            ]
        ),
        names=["ego", "car"],
        types=[LYFT_VEHICLE, LYFT_VEHICLE],
    )
    loss = EgoPathDistance(ego_index=0, dt=0.1)
    loss.init_for_batch(data)
    on_path = trajectory([[[10.0, 0.0], [30.0, 0.0]], [[50.0, 0.0], [80.0, 0.0]]])
    offset = trajectory([[[10.0, 0.0], [30.0, 0.0]], [[50.0, 4.0], [80.0, 6.0]]])
    mask = [False, True]
    assert loss(on_path, data, mask).detach().numpy() == pytest.approx(np.array([[0.0]]))
    assert loss(offset, data, mask).detach().numpy() == pytest.approx(np.array([[4.0]]))


def test_loss_is_the_minimum_over_time_and_ignores_state_channels():
    data = batch(
        centroid=[[0.0, 0.0], [0.0, 0.0]],
        yaw=[0.0, 0.0],
        target=np.zeros((2, 2, 2)),
        names=["ego", "car"],
    )
    data["target_positions"][0, 0] = [1.0, 0.0]
    data["target_positions"][1, 0] = [2.0, 0.0]
    state = trajectory([[[0.0, 0.0]], [[0.0, 8.0]]])
    state = torch.cat([state, state.clone()], dim=2)
    with torch.no_grad():
        state[1, 0, 1, :2] = torch.tensor([0.0, 2.0])
        state[..., 3:] = 9.0
    loss = EgoPathDistance(ego_index=0, dt=0.1)
    loss.init_for_batch(data)
    assert loss(state, data, [False, True]).detach().numpy() == pytest.approx(np.array([[2.0]]))


def test_two_samples_are_scored_separately():
    data = batch(
        centroid=[[0.0, 0.0], [5.0, 5.0]],
        yaw=[0.0, 0.0],
        target=np.array([[[1.0, 0.0]], [[1.0, 0.0]]]),
        names=["ego", "car"],
    )
    state = torch.zeros((2, 2, 1, 6), requires_grad=True)
    with torch.no_grad():
        state[1, 0, 0, :2] = torch.tensor([4.0, 0.0])
        state[1, 1, 0, :2] = torch.tensor([4.0, 3.0])
    loss = EgoPathDistance(ego_index=0, dt=0.1)
    loss.init_for_batch(data)
    values = loss(state, data, [False, True]).detach().numpy()
    assert values.shape == (1, 2)
    assert values[0, 0] == pytest.approx(0.0)
    assert values[0, 1] == pytest.approx(3.0)


def test_gradient_moves_the_adversary_toward_the_path_and_leaves_the_ego():
    data = batch(
        centroid=[[0.0, 0.0], [5.0, 4.0]],
        yaw=[0.0, 0.0],
        target=np.array([[[1.0, 0.0]], [[1.0, 0.0]]]),
        names=["ego", "car"],
    )
    state = trajectory([[[100.0, 100.0]], [[5.0, 4.0]]])
    loss_fn = EgoPathDistance(ego_index=0, dt=0.1)
    loss_fn.init_for_batch(data)
    value = loss_fn(state, data, [False, True])
    value.sum().backward()
    assert value.detach().numpy() == pytest.approx(np.array([[4.0]]))
    assert state.grad[0].abs().max().item() == pytest.approx(0.0)
    assert state.grad[1, 0, 0, 0].item() == pytest.approx(0.0, abs=1e-5)
    assert state.grad[1, 0, 0, 1].item() == pytest.approx(1.0)
    assert state.grad[1, 0, 0, 2:].abs().max().item() == pytest.approx(0.0)


def test_a_stopped_vehicle_gets_no_gradient():
    data = batch(
        centroid=[[0.0, 0.0], [0.0, 4.0]],
        yaw=[0.0, 0.0],
        target=np.array([[[1.0, 0.0]], [[0.0, 0.0]]]),
        names=["ego", "car"],
    )
    state = trajectory([[[0.0, 0.0]], [[0.0, 4.0]]])
    loss_fn = EgoPathDistance(ego_index=0, dt=0.1)
    loss_fn.init_for_batch(data)
    value = loss_fn(state, data, [False, True])
    value.sum().backward()
    assert value.detach().numpy() == pytest.approx(np.array([[4.0]]))
    assert state.grad.abs().max().item() == pytest.approx(0.0)


def test_optimizer_steps_reduce_the_distance():
    data = batch(
        centroid=[[0.0, 0.0], [6.0, 5.0]],
        yaw=[0.0, 0.0],
        target=np.array([[[1.0, 0.0]], [[1.0, 0.0]]]),
        names=["ego", "car"],
    )
    state = trajectory([[[0.0, 0.0]], [[6.0, 5.0]]])
    loss_fn = EgoPathDistance(ego_index=0, dt=0.1)
    loss_fn.init_for_batch(data)
    start = float(loss_fn(state, data, [False, True]))
    optimizer = torch.optim.SGD([state], lr=0.5)
    for _ in range(6):
        optimizer.zero_grad()
        loss_fn(state, data, [False, True]).sum().backward()
        optimizer.step()
    end = float(loss_fn(state, data, [False, True]))
    assert start == pytest.approx(5.0)
    assert end == pytest.approx(2.0)
    assert state[1, 0, 0, 0].detach().numpy() == pytest.approx(6.0, abs=1e-4)
    assert state[1, 0, 0, 1].detach().numpy() == pytest.approx(2.0, abs=1e-4)


def test_the_diffuser_ego_sample_does_not_move_the_cached_path():
    along_x = batch(
        centroid=[[0.0, 0.0], [0.0, 5.0]],
        yaw=[0.0, 0.0],
        target=np.array([[[10.0, 0.0]], [[1.0, 0.0]]]),
        names=["ego", "car"],
    )
    loss_fn = EgoPathDistance(ego_index=0, dt=0.1)
    loss_fn.init_for_batch(along_x)
    along_y = batch(
        centroid=[[0.0, 0.0], [0.0, 5.0]],
        yaw=[np.pi / 2, 0.0],
        target=np.array([[[10.0, 0.0]], [[1.0, 0.0]]]),
        names=["ego", "car"],
    )
    state = trajectory([[[0.0, 40.0]], [[0.0, 5.0]]])
    assert loss_fn(state, along_y, [False, True]).detach().numpy() == pytest.approx(np.array([[5.0]]))


def test_a_rotated_adversary_is_scored_in_world():
    matrices = identity_matrices(2)
    matrices[1] = world_matrix(np.pi / 2, [0.0, 0.0])
    data = batch(
        centroid=[[0.0, 0.0], [0.0, 0.0]],
        yaw=[0.0, np.pi / 2],
        target=np.array([[[1.0, 0.0]], [[1.0, 0.0]]]),
        names=["ego", "car"],
        matrices=matrices,
    )
    loss_fn = EgoPathDistance(ego_index=0, dt=0.1)
    loss_fn.init_for_batch(data)
    # Local forward is world +y, five meters off the logged x-axis path.
    state = trajectory([[[0.0, 0.0]], [[5.0, 0.0]]])
    assert loss_fn(state, data, [False, True]).detach().numpy() == pytest.approx(np.array([[5.0]]))


def test_choose_adversary_skips_the_ego_stopped_cars_and_other_types():
    data = batch(
        centroid=[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [12.0, 0.0], [3.0, 0.0]],
        yaw=np.zeros(5),
        target=np.array(
            [
                [[5.0, 0.0]],
                [[5.0, 0.0]],
                [[0.0, 0.0]],
                [[2.0, 0.0]],
                [[2.0, 0.0]],
            ]
        ),
        names=["ego", "bike", "parked", "far", "walker"],
        types=[LYFT_VEHICLE, 10, LYFT_VEHICLE, LYFT_VEHICLE, 14],
    )
    choice = choose_adversaries(["ego", "bike", "parked", "far", "walker"], data, dt=0.1)[0]
    assert choice.scene_index == 0
    assert choice.ego_index == 0
    assert choice.adversary_index == 3
    assert choice.within_scene == 3
    assert choice.distance_m == pytest.approx(12.0)


def test_a_closer_moving_vehicle_in_another_scene_is_not_chosen():
    data = batch(
        centroid=[[0.0, 0.0], [30.0, 0.0], [0.0, 40.0], [1.0, 0.0]],
        yaw=np.zeros(4),
        target=np.array([[[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]]]),
        names=["ego", "far", "ego", "near"],
        types=[LYFT_VEHICLE] * 4,
        scene_index=[0, 0, 7, 7],
    )
    # The car in scene 7 sits 1 m from scene 0's ego, closer than scene 0's own car.
    assert np.linalg.norm(data["centroid"][3] - data["centroid"][0]) < np.linalg.norm(
        data["centroid"][1] - data["centroid"][0]
    )
    choices = choose_adversaries(["ego", "far", "ego", "near"], data, dt=0.1)
    assert choices[0].scene_index == 0
    assert choices[0].adversary_index == 1
    assert choices[0].within_scene == 1
    assert choices[0].ego_index == 0
    assert choices[1].scene_index == 7
    assert choices[1].adversary_index == 3
    assert choices[1].within_scene == 1
    assert choices[1].ego_index == 2
    assert choices[1].distance_m == pytest.approx(np.linalg.norm([1.0, -40.0]))


def test_no_moving_vehicle_leaves_the_scene_without_an_adversary():
    data = batch(
        centroid=[[0.0, 0.0], [4.0, 0.0]],
        yaw=[0.0, 0.0],
        target=np.array([[[1.0, 0.0]], [[0.01, 0.0]]]),
        names=["ego", "parked"],
        types=[LYFT_VEHICLE, LYFT_VEHICLE],
    )
    choice = choose_adversaries(["ego", "parked"], data, dt=0.1)[0]
    assert choice.adversary_index is None
    assert choice.ego_index == 0


def test_append_cost_keeps_existing_guidance_and_the_callers_list():
    existing = [[{"name": "agent_collision", "weight": 20.0, "params": {}, "agents": None}]]
    choices = [AdversaryChoice(4, ego_index=0, adversary_index=2, within_scene=2, distance_m=6.0)]
    updated = append_cost(existing, choices, weight=1.5, dt=0.1)
    assert len(existing[0]) == 1
    assert updated[0][0]["name"] == "agent_collision"
    assert updated[0][1] == {
        "name": COST_NAME,
        "weight": 1.5,
        "params": {"ego_index": 0, "dt": 0.1},
        "agents": [2],
    }


def test_new_guidance_uses_global_collision_row_and_scene_local_cost_row():
    original = {"name": "agent_collision", "weight": 50.0, "params": {}, "agents": None}
    choices = [AdversaryChoice(7, 3, 5, 2, 4.0)]
    scene, = append_cost([[original]], choices, 2.0, 0.1, guided_collision_weight=0, time_aligned=True)
    assert original["params"] == {}
    assert scene[0]["params"] == {"guided_row": 5}
    assert scene[0]["weight"] == 50.0
    assert scene[1]["agents"] == [2]
    assert scene[1]["params"] == {"ego_index": 3, "dt": 0.1, "scene_index": 7}


def test_weight_30_keeps_weight_50_for_pairs_without_the_guided_car():
    collision = {"name": "agent_collision", "weight": 50.0, "params": {"excluded_agents": None}, "agents": None}
    offroad = {"name": "map_collision", "weight": 1.0, "params": {}, "agents": None}
    choices = [AdversaryChoice(7, 3, 5, 2, 4.0)]
    scene, = append_cost([[collision, offroad]], choices, 2.0, 0.1, guided_collision_weight=30)
    assert scene[:2] == [
        {**collision, "weight": 30.0, "params": {"excluded_agents": None, "clone_trajectory": True}},
        {**collision, "weight": 20.0, "params": {"excluded_agents": None, "guided_row": 5}},
    ]
    assert scene[2] == offroad
    assert scene[3]["params"] == {"ego_index": 3, "dt": 0.1}
    assert scene[3]["weight"] == 2.0
    assert collision["weight"] == 50.0 and "guided_row" not in collision["params"]


def test_two_collision_terms_backpropagate_with_stock_inplace_detach(monkeypatch):
    from scripts.ego_path_cost import register_cost

    class StockCollision(torch.nn.Module):
        def forward(self, x, data_batch, agt_mask=None):
            x[0] = x[0].detach()
            return torch.sin(x[1:])

    registry = {"agent_collision": StockCollision}
    monkeypatch.setitem(
        sys.modules, "tbsim.utils.guidance_loss",
        SimpleNamespace(AgentCollisionLoss=StockCollision, GUIDANCE_FUNC_MAP=registry),
    )
    collision = register_cost(exclude_guided=True)["agent_collision"]
    first = collision(clone_trajectory=True)
    second = collision(guided_row=1)
    source = torch.tensor([0.0, 0.3, 0.5], requires_grad=True)
    x = source + 0.0
    weighted = 30 * first(x, {}).sum() + 20 * second(x, {}).sum()
    weighted.backward()
    torch.testing.assert_close(source.grad, torch.tensor([0.0, 1.0, 1.0]) * 50 * source.detach().cos())


def test_runner_forwards_guided_collision_weight_only_to_guidance(tmp_path, monkeypatch):
    from scripts import run_ctg_guidance

    editor = tmp_path / "scene_editor.py"
    editor.touch()
    monkeypatch.setattr(run_ctg_guidance, "SCENE_EDITOR", editor)
    installed = []
    monkeypatch.setattr(run_ctg_guidance, "install_guidance", lambda weight, **kw: installed.append(kw))
    seen = []
    monkeypatch.setattr(run_ctg_guidance.runpy, "run_path", lambda *a, **kw: seen.extend(sys.argv[1:]))

    assert run_ctg_guidance.main(["runner", "--guided-collision-weight", "30", "--seed", "0"]) == 0
    assert installed[0]["guided_collision_weight"] == 30.0
    assert installed[0]["time_aligned"] is False
    assert seen == ["--seed", "0"]


def test_collision_variant_preserves_other_vehicle_pairs(monkeypatch):
    from scripts.ego_path_cost import register_cost

    class StockCollision:
        def init_mask(self, scenes, device):
            return (scenes[:, None] == scenes[None, :]) & ~torch.eye(len(scenes), dtype=torch.bool)

    registry = {"agent_collision": StockCollision}
    monkeypatch.setitem(
        sys.modules, "tbsim.utils.guidance_loss",
        SimpleNamespace(AgentCollisionLoss=StockCollision, GUIDANCE_FUNC_MAP=registry),
    )
    register_cost(exclude_guided=True)
    scenes = torch.tensor([7, 7, 7, 8, 8])
    original = StockCollision().init_mask(scenes, "cpu")
    loss_type = registry["agent_collision"]
    assert torch.equal(loss_type().init_mask(scenes, "cpu"), original)
    actual = loss_type(guided_row=1).init_mask(scenes, "cpu")
    original[1, :] = False
    original[:, 1] = False
    assert torch.equal(actual, original)
    assert actual[0, 2] and actual[3, 4]


def test_time_aligned_cost_reads_latest_forecast_and_guides_only_selected_car():
    from scripts.ego_path_cost import EgoTimeAlignedDistance

    data = batch(
        centroid=[[0, 0], [0, 0]], yaw=[0, 0], names=["ego", "car"],
        target=[[[0.2, 0.0], [5.0, 0.0]], [[0.2, 0.0], [5.0, 0.0]]],
        matrices=identity_matrices(2),
    )
    x = torch.zeros((2, 1, 2, 6), requires_grad=True)
    with torch.no_grad():
        x[1, 0, :, 0] = torch.tensor([5.0, 1.0])
    forecasts = {7: torch.tensor([[1.0, 0.0], [5.0, 0.0]])}
    cost = EgoTimeAlignedDistance(ego_index=0, scene_index=7, forecasts=forecasts)
    cost.init_for_batch(data)
    value = cost(x, data, [False, True])
    assert value.item() == pytest.approx(4.0)
    value.sum().backward()
    assert x.grad[1].abs().sum().item() > 0
    assert x.grad[0].abs().sum().item() == 0
    forecasts[7] = torch.tensor([[5.0, 0.0], [1.0, 0.0]])
    assert cost(x, data, [False, True]).item() == pytest.approx(0.0)
    forecasts.clear()
    assert cost(x, data, [False, True]).item() == pytest.approx(0.0)


def test_a_scene_without_an_adversary_is_left_unchanged():
    choices = [
        AdversaryChoice(0, 0, 1, 1, 4.0),
        AdversaryChoice(1, 2, None, None, None),
    ]
    updated = append_cost([[], []], choices, weight=1.0, dt=0.1)
    assert len(updated[0]) == 1
    assert updated[1] == []


def test_config_and_batch_scene_counts_must_match():
    with pytest.raises(ValueError):
        append_cost([[]], [], weight=1.0, dt=0.1)


def test_apply_cost_uses_the_batch_the_guidance_hook_receives(capsys):
    data = batch(
        centroid=[[0.0, 0.0], [8.0, 0.0]],
        yaw=[0.0, 0.0],
        target=np.array([[[1.0, 0.0]], [[1.0, 0.0]]]),
        names=["ego", "car"],
        types=[LYFT_VEHICLE, LYFT_VEHICLE],
        scene_index=[5, 5],
    )

    class Env:
        current_agent_names = ["ego", "car"]

    updated = apply_cost(Env(), [[]], data, weight=1.0, dt=0.1)
    assert updated[0][0]["agents"] == [1]
    assert updated[0][0]["params"]["ego_index"] == 0
    assert "guides car" in capsys.readouterr().out


def test_the_rollout_hook_adds_the_cost_and_restores_set_guidance():
    data = batch(
        centroid=[[0.0, 0.0], [3.0, 0.0]],
        yaw=[0.0, 0.0],
        target=np.array([[[1.0, 0.0]], [[1.0, 0.0]]]),
        names=["ego", "car"],
        types=[LYFT_VEHICLE, LYFT_VEHICLE],
    )

    class Env:
        current_agent_names = ["ego", "car"]
        dataset = type("Dataset", (), {"desired_dt": 0.1})()

    class Model:
        def __init__(self):
            self.seen = None

        def set_guidance(self, guidance_config, example_batch=None):
            self.seen = guidance_config

    env = Env()
    model = Model()
    seen = {}

    def idm_rollout(env, policy, policy_model, n_step_action=1, horizon=None, **kwargs):
        seen["hooked"] = policy_model.set_guidance
        policy_model.set_guidance([[{"name": "agent_collision", "weight": 1.0, "params": {}, "agents": None}]], data)
        seen["during"] = policy_model.set_guidance is not Model.set_guidance
        return "rolled"

    wrapped = guided_rollout_with_cost(idm_rollout, weight=2.0)
    assert wrapped(env, policy=None, policy_model=model) == "rolled"
    assert model.seen[0][0]["name"] == "agent_collision"
    assert model.seen[0][1]["name"] == COST_NAME
    assert model.seen[0][1]["weight"] == 2.0
    assert model.set_guidance.__func__ is Model.set_guidance


def test_the_rollout_hook_restores_set_guidance_when_the_rollout_fails():
    class Env:
        dataset = None

    class Model:
        def set_guidance(self, guidance_config, example_batch=None):
            return None

    model = Model()

    def idm_rollout(*_args, **_kwargs):
        raise RuntimeError("sampler failed")

    wrapped = guided_rollout_with_cost(idm_rollout, weight=1.0)
    with pytest.raises(RuntimeError, match="sampler failed"):
        wrapped(Env(), policy=None, policy_model=model)
    assert model.set_guidance.__func__ is Model.set_guidance


def test_cost_weight_defaults_and_parses():
    assert cost_weight("") == 1.0
    assert cost_weight("0.25") == pytest.approx(0.25)
    with pytest.raises(ValueError):
        cost_weight("heavy")

"""CPU tests for the CTG-free parts of the flow wrapper.

The module imports without CTG. ``FlowTrafficModel`` itself needs ``tbsim``,
so its test is skipped where CTG cannot be imported.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.flow_wrapper import (  # noqa: E402
    hold_rows,
    masked_flow_loss,
    model_time,
    sample_actions,
    summed_guidance_loss,
)


def zero_velocity(x, t):
    return torch.zeros_like(x)


def test_model_time_runs_opposite_to_flow_time():
    t = torch.tensor([0.0, 0.5, 1.0])
    assert model_time(t, 100).tolist() == pytest.approx([99.0, 49.5, 0.0])


def test_masked_loss_ignores_unavailable_steps():
    predicted = torch.tensor([[[1.0, 1.0], [5.0, 5.0]]])
    target = torch.zeros_like(predicted)
    availability = torch.tensor([[True, False]])
    # Only the first step counts, averaged over all four entries.
    assert masked_flow_loss(predicted, target, availability).item() == pytest.approx(0.5)


def test_hold_rows_sets_only_masked_rows():
    x = torch.ones(3, 4, 2)
    held = hold_rows(x, torch.tensor([False, True, False]), torch.tensor([0.5, -0.5]))
    assert torch.equal(held[0], x[0])
    assert torch.equal(held[2], x[2])
    assert torch.equal(held[1], torch.tensor([[0.5, -0.5]] * 4))
    assert torch.equal(x, torch.ones(3, 4, 2))
    assert hold_rows(x, None, 0.0) is x


def test_zero_velocity_returns_the_noise_with_the_right_shape():
    x0 = torch.randn(6, 52, 2)
    sample = sample_actions(x0, zero_velocity, num_steps=10)
    assert sample.shape == x0.shape
    assert torch.equal(sample, x0)


def test_constant_field_reaches_the_data_sample():
    x0 = torch.randn(2, 5, 2)
    x1 = torch.randn(2, 5, 2)
    sample = sample_actions(x0, lambda x, t: x1 - x0, num_steps=7)
    assert torch.allclose(sample, x1, atol=1e-6)


def test_record_returns_every_visited_state():
    x0 = torch.zeros(1, 3, 2)
    sample, visited = sample_actions(
        x0, lambda x, t: torch.ones_like(x), num_steps=4, record=True
    )
    assert len(visited) == 5
    assert torch.equal(visited[0], x0)
    assert torch.equal(visited[-1], sample)
    assert sample.flatten().tolist() == pytest.approx([1.0] * 6)


def test_guidance_moves_free_rows_and_leaves_frozen_rows_held():
    x0 = torch.zeros(2, 3, 2)
    goal = torch.full((3, 2), 2.0)

    def cost(endpoint):
        return ((endpoint - goal) ** 2).sum()

    frozen = torch.tensor([False, True])
    hold = torch.tensor([0.25, -0.25])
    sample = sample_actions(
        x0,
        zero_velocity,
        num_steps=10,
        cost_fn=cost,
        guidance_scale=0.05,
        frozen_mask=frozen,
        hold_value=hold,
    )
    assert (sample[0] > 0.0).all()
    assert torch.equal(sample[1], hold.expand(3, 2))


def test_unguided_frozen_rows_are_held_at_every_step():
    x0 = torch.randn(2, 3, 2)
    seen = []

    def velocity(x, t):
        seen.append(x[1].clone())
        return torch.ones_like(x)

    hold = torch.tensor([0.0, 0.0])
    sample = sample_actions(
        x0, velocity, num_steps=3, frozen_mask=torch.tensor([False, True]), hold_value=hold
    )
    assert all(torch.equal(row, torch.zeros(3, 2)) for row in seen)
    assert torch.equal(sample[1], torch.zeros(3, 2))
    assert torch.allclose(sample[0], x0[0] + 1.0)


class RowValue:
    """Guidance function stand-in: each row's first x position."""

    def __call__(self, x, data_batch, agt_mask=None):
        loss = x[:, :, 0, 0]
        return loss if agt_mask is None else loss[agt_mask]


def test_summed_guidance_loss_sums_masked_rows_per_scene():
    configs = [
        [SimpleNamespace(func=RowValue(), weight=2.0, agents=[1])],
        [SimpleNamespace(func=RowValue(), weight=1.0, agents=None)],
    ]
    guidance = SimpleNamespace(guide_configs=configs)
    # Rows 0-1 are scene 7, rows 2-3 are scene 9. Two samples per row.
    x = torch.zeros(4, 2, 3, 6)
    x[:, :, 0, 0] = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    batch = {"scene_index": torch.tensor([7, 7, 9, 9])}
    # Scene 7 guides only its second row: 2 * (3 + 4). Scene 9 guides both rows.
    expected = 2.0 * 7.0 + (5.0 + 6.0 + 7.0 + 8.0)
    assert summed_guidance_loss(guidance, x, batch).item() == pytest.approx(expected)


def test_module_imports_without_ctg_and_rejects_unknown_names():
    import scripts.flow_wrapper as wrapper

    with pytest.raises(AttributeError):
        wrapper.NotAClass  # noqa: B018


def test_flow_traffic_model_subclasses_the_diffuser():
    algos = pytest.importorskip("tbsim.algos.algos", reason="CTG is not importable")
    from scripts.flow_wrapper import FlowTrafficModel

    assert issubclass(FlowTrafficModel, algos.DiffuserTrafficModel)


@pytest.mark.parametrize(
    ("checkpoint", "expected_step"),
    [({"global_step": 5000}, 5000), ({"global_step": 5000, "cur_train_step": 5003}, 5003)],
)
def test_checkpoint_restores_and_saves_the_ema_step(checkpoint, expected_step):
    pytest.importorskip("tbsim.algos.algos", reason="CTG is not importable")
    from scripts.flow_wrapper import FlowTrafficModel
    from tbsim.configs.registry import get_registered_experiment_config
    from tbsim.utils.trajdata_utils import get_modality_shapes

    cfg = get_registered_experiment_config("trajdata_nusc_diff")
    model = FlowTrafficModel(cfg.algo, get_modality_shapes(cfg), cfg.registered_name)
    model.on_load_checkpoint(checkpoint)
    assert model.cur_train_step == expected_step

    saved = {}
    model.on_save_checkpoint(saved)
    assert saved["cur_train_step"] == expected_step

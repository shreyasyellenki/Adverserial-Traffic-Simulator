"""CPU tests for the standalone flow-matching functions."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.flow_matching import (  # noqa: E402
    flow_loss,
    guided_velocity,
    make_training_pair,
    sample_euler,
)


def test_training_pair_uses_one_time_per_row():
    noise = torch.arange(30, dtype=torch.float64).reshape(3, 5, 2)
    actions = noise + 4.0
    times = torch.tensor([0.0, 0.25, 1.0])

    interpolated, target = make_training_pair(noise, actions, times)

    torch.testing.assert_close(interpolated[0], noise[0])
    torch.testing.assert_close(interpolated[1], noise[1] + 1.0)
    torch.testing.assert_close(interpolated[2], actions[2])
    torch.testing.assert_close(target, torch.full_like(noise, 4.0))


def test_flow_loss_is_mean_squared_velocity_error():
    predicted = torch.tensor([0.0, 1.0], requires_grad=True)
    target = torch.tensor([1.0, 3.0])

    loss = flow_loss(predicted, target)
    loss.backward()

    torch.testing.assert_close(loss, torch.tensor(2.5))
    torch.testing.assert_close(predicted.grad, torch.tensor([-1.0, -2.0]))


def test_euler_recovers_data_for_a_constant_field():
    noise = torch.full((2, 5, 2), -2.0, dtype=torch.float64)
    actions = torch.full_like(noise, 3.0)
    expected_velocity = actions - noise
    times = []

    def velocity_fn(x, t):
        assert x.shape == noise.shape
        assert t.shape == (noise.shape[0],)
        assert t.dtype == noise.dtype
        torch.testing.assert_close(t[0], t[1])
        times.append(t[0].item())
        return expected_velocity

    sampled = sample_euler(noise, velocity_fn, num_steps=4)

    torch.testing.assert_close(sampled, actions)
    torch.testing.assert_close(noise, torch.full_like(noise, -2.0))
    assert times == [0.0, 0.25, 0.5, 0.75]


def test_euler_evaluates_the_field_at_the_updated_state():
    noise = torch.ones((1, 3, 2))
    result = sample_euler(noise, lambda x, t: x, num_steps=2)

    torch.testing.assert_close(result, torch.full_like(noise, 2.25))


def test_euler_requires_a_positive_step_count():
    with pytest.raises(ValueError, match="num_steps"):
        sample_euler(torch.zeros((1, 3, 2)), lambda x, t: x, num_steps=0)


def test_guidance_differentiates_the_full_endpoint_estimate():
    x = torch.tensor([[[2.0, 4.0]], [[2.0, 4.0]], [[2.0, 4.0]]])
    time = torch.tensor([0.75, 0.25, 0.5])
    # The rows are the guided vehicle, the ego, and a stationary vehicle.
    frozen = torch.tensor([False, True, True])

    def cost_fn(endpoint):
        return 0.5 * endpoint[..., 1].square().sum()

    with torch.no_grad():
        result = guided_velocity(x, time, lambda x, t: 2.0 * x, cost_fn, 0.5, frozen)

    expected = torch.tensor([[[4.0, 3.5]], [[4.0, 8.0]], [[4.0, 8.0]]])
    torch.testing.assert_close(result, expected)
    assert not result.requires_grad


def test_guided_sampler_moves_toward_path_and_preserves_frozen_rows():
    noise = torch.tensor([[[0.0, 2.0]], [[1.0, 2.0]], [[2.0, 2.0]]])
    frozen = torch.tensor([False, True, True])

    def zero_velocity(x, t):
        return torch.zeros_like(x)

    def cost_fn(endpoint):
        return 0.5 * endpoint[..., 1].square().sum()

    def velocity_fn(x, t):
        return guided_velocity(x, t, zero_velocity, cost_fn, 1.0, frozen)

    sampled = sample_euler(noise, velocity_fn, num_steps=2)

    expected = torch.tensor([[[0.0, 0.5]], [[1.0, 2.0]], [[2.0, 2.0]]])
    torch.testing.assert_close(sampled, expected)

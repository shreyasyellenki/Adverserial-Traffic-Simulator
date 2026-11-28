"""Flow-matching training and sampling on batches of normalized actions."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor
from torch.nn.functional import mse_loss


def _flow_time(t: Tensor | float, x: Tensor) -> Tensor:
    """Broadcast one flow time per batch row across the action sequence."""
    time = torch.as_tensor(t, device=x.device, dtype=x.dtype)
    return time.reshape(-1, *((1,) * (x.ndim - 1)))


def make_training_pair(
    x0: Tensor, x1: Tensor, t: Tensor | float
) -> tuple[Tensor, Tensor]:
    """Return the linear interpolant and target velocity from noise to data."""
    return torch.lerp(x0, x1, _flow_time(t, x0)), x1 - x0


def flow_loss(predicted_velocity: Tensor, target_velocity: Tensor) -> Tensor:
    """Mean squared error over the velocity tensor."""
    return mse_loss(predicted_velocity, target_velocity)


@torch.no_grad()
def sample_euler(
    x0: Tensor, velocity_fn: Callable[[Tensor, Tensor], Tensor], num_steps: int
) -> Tensor:
    """Integrate from noise at flow time 0 to a sample at flow time 1.

    The callback receives the current actions and a time tensor of shape
    `[batch]`. It returns a velocity tensor with the same shape as the actions.
    """
    if num_steps < 1:
        raise ValueError("num_steps must be positive")

    step_size = 1.0 / num_steps
    x = x0
    for step in range(num_steps):
        t = x.new_full((x.shape[0],), step * step_size)
        x = x + step_size * velocity_fn(x, t)
    return x


def guided_velocity(
    x: Tensor,
    t: Tensor,
    velocity_fn: Callable[[Tensor, Tensor], Tensor],
    cost_fn: Callable[[Tensor], Tensor],
    weight: float,
    frozen_mask: Tensor | None = None,
) -> Tensor:
    """Subtract the cost gradient through the estimated clean actions.

    The cost callback returns a differentiable scalar and may decode the
    actions into positions. A boolean `[batch]` mask removes the correction
    from selected rows while preserving their base velocity.
    """
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        velocity = velocity_fn(x, t)
        endpoint = x + (1.0 - _flow_time(t, x)) * velocity
        (cost_gradient,) = torch.autograd.grad(cost_fn(endpoint), x)

    if frozen_mask is not None:
        row_mask = frozen_mask.reshape(-1, *((1,) * (x.ndim - 1)))
        cost_gradient = cost_gradient.masked_fill(row_mask, 0.0)
    return velocity.detach() - weight * cost_gradient

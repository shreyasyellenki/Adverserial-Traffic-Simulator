"""CTG wrapper for the flow matching model.

``FlowTrafficModel`` is the class ``scripts/run_fm_train.py`` builds for the
algorithm name ``flow``. It is CTG's ``DiffuserTrafficModel`` with the policy
network's loss and sampler swapped, so the batch path in ``training_step``
(agent-centric conversion, conditioning dropout), validation, EMA, and
``get_action`` are CTG's own code.

The policy keeps everything ``DiffuserModel`` builds: the map and history
encoders, the TemporalMapUnet, the nuScenes normalization, and the unicycle
dynamics. No parameters are added, so the state dict has the same keys as a
diffuser checkpoint. The quantity transported is the normalized acceleration
and yaw-rate sequence, ``[B*N, T, 2]``. Before each network call the actions
are rolled through CTG's dynamics into ``(x, y, vel, yaw, acc, yawvel)``,
which is the input the unet was built for. The output is a velocity over the
two action channels.

Flow time runs from 0 (noise) to 1 (data). CTG's diffusion index runs the
other way, so ``model_time`` maps flow time onto the index range before the
sinusoidal embedding.

Guidance reuses the guidance configs CTG already reads, including
``ego_path_distance``. Their weighted sum over the guided rows is the cost
``J``, evaluated on the clean estimate after the dynamics roll (see
``summed_guidance_loss`` for why it is a sum), and ``guided_velocity`` adds
``-guidance_scale * grad J`` to the velocity. Stationary rows (the
``current_speed`` mask) get no correction and their actions are held at zero,
the same as the diffuser.

The sampling loop below imports only PyTorch so it can be tested on the Mac.
CTG is imported when ``FlowTrafficModel`` is first looked up, which the
launcher does on the cluster.
"""

import sys
from collections import OrderedDict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.flow_matching import (  # noqa: E402
    flow_loss,
    guided_velocity,
    make_training_pair,
    sample_euler,
)

DEFAULT_NUM_STEPS = 10
DEFAULT_GUIDANCE_SCALE = 1.0
# acc and yaw rate in CTG's (x, y, vel, yaw, acc, yawvel) layout
ACTION_INDS = [4, 5]


def model_time(t, n_timesteps):
    """Flow time in ``[0, 1]`` as the float index CTG's time embedding saw.

    Noise is index ``n_timesteps - 1`` in CTG and flow time 0 here.
    """
    return (1.0 - t) * (n_timesteps - 1)


def masked_flow_loss(predicted_velocity, target_velocity, availability):
    """``flow_loss`` with unavailable future steps zeroed in both tensors.

    ``availability`` is ``[B, T]``, the same masking CTG's diffusion loss uses.
    """
    mask = availability.unsqueeze(-1).to(predicted_velocity.dtype)
    return flow_loss(predicted_velocity * mask, target_velocity * mask)


def hold_rows(x, mask, value):
    """Copy of ``x`` with the masked ``[batch]`` rows set to ``value``.

    ``value`` broadcasts over the last dimension, for example the normalized
    zero action.
    """
    if mask is None:
        return x
    held = x.clone()
    held[mask] = torch.as_tensor(value, dtype=x.dtype, device=x.device)
    return held


def summed_guidance_loss(guidance, x_loss, data_batch):
    """Weighted guidance cost summed over the guided rows and samples.

    Same configs and agent masks as CTG's ``DiffuserGuidance``, which averages
    each cost instead. CTG takes one fresh Adam step on that average, and Adam's
    first step does not depend on the gradient's scale. A plain gradient does,
    so the sum keeps one row's correction independent of how many rows the
    batch holds. ``x_loss`` is ``[B, N, T, 6]`` in metric units.
    """
    _, local_scene_index = torch.unique_consecutive(data_batch["scene_index"], return_inverse=True)
    total = x_loss.new_zeros(())
    for scene, configs in enumerate(guidance.guide_configs):
        for config in configs:
            agt_mask = local_scene_index == scene
            if config.agents is not None:
                scene_rows = torch.nonzero(agt_mask, as_tuple=True)[0]
                agt_mask = torch.zeros_like(agt_mask)
                agt_mask[scene_rows[config.agents]] = True
            total = total + config.func(x_loss, data_batch, agt_mask=agt_mask).sum() * config.weight
    return total


def sample_actions(
    x0,
    velocity_fn,
    num_steps,
    cost_fn=None,
    guidance_scale=DEFAULT_GUIDANCE_SCALE,
    frozen_mask=None,
    hold_value=None,
    record=False,
):
    """Euler-integrate actions from noise, with optional guidance.

    ``cost_fn`` maps the clean estimate to a differentiable scalar. Rows in the
    boolean ``frozen_mask`` get no guidance correction. With ``hold_value``
    those rows are also set to that value at every step and at the end.
    Returns the sample, and with ``record`` also the list of states the
    integrator visited, starting at ``x0`` and ending at the sample.
    """
    hold = frozen_mask is not None and hold_value is not None
    visited = []

    def step_velocity(x, t):
        if hold:
            x = hold_rows(x, frozen_mask, hold_value)
        if record:
            visited.append(x)
        if cost_fn is None:
            return velocity_fn(x, t)
        return guided_velocity(x, t, velocity_fn, cost_fn, guidance_scale, frozen_mask)

    sample = sample_euler(x0, step_velocity, num_steps)
    if hold:
        sample = hold_rows(sample, frozen_mask, hold_value)
    if record:
        return sample, visited + [sample]
    return sample


def _build_classes():
    import tbsim.utils.tensor_utils as TensorUtils
    from tbsim.algos.algos import DiffuserTrafficModel
    from tbsim.models.diffuser import DiffuserModel

    class FlowPolicy(DiffuserModel):
        """``DiffuserModel`` with the flow matching loss and Euler sampler.

        Built by ``DiffuserTrafficModel.__init__`` and then given this class,
        so its modules and buffers are exactly the diffuser's.
        """

        num_steps = DEFAULT_NUM_STEPS
        guidance_scale = DEFAULT_GUIDANCE_SCALE

        def velocity(self, x, t, aux_info):
            """Network velocity for scaled actions ``x`` at flow time ``t``."""
            x_in = self.convert_action_to_state_and_action(x, aux_info["curr_states"])
            if self.use_map_feat_grid and self.map_encoder is not None:
                map_feat = self.query_map_feats(
                    x_in.detach(), aux_info["map_grid_feat"], aux_info["raster_from_agent"]
                )
                x_in = torch.cat([x_in, map_feat], dim=-1)
            return self.model(x_in, aux_info, model_time(t, self.n_timesteps))

        def _scaled_zero_action(self, like):
            zero = like.new_zeros((1, 1, len(ACTION_INDS)))
            return self.scale_traj(zero, ACTION_INDS).reshape(-1)

        def compute_losses(self, data_batch):
            aux_info = self.get_aux_info(data_batch)
            target = self.get_state_and_action_from_data_batch(data_batch)
            if self.use_reconstructed_state:
                target = self.convert_action_to_state_and_action(
                    target[..., ACTION_INDS], aux_info["curr_states"], scaled_input=False
                )
            x1 = self.scale_traj(target)[..., ACTION_INDS]
            x0 = torch.randn_like(x1)
            t = torch.rand(x1.shape[0], device=x1.device)
            x_t, target_velocity = make_training_pair(x0, x1, t)
            predicted = self.velocity(x_t, t, aux_info)
            availability = data_batch["target_availabilities"][:, : self.horizon]
            # Keyed as the diffuser's loss so CTG's loss weights and the
            # checkpoint monitor find it.
            return OrderedDict(diffusion_loss=masked_flow_loss(predicted, target_velocity, availability))

        def _cost_fn(self, guidance, data_batch, batch_size, num_samp):
            def cost(endpoint):
                states = self.transform(
                    endpoint, data_batch, self.transform_params, bsize=batch_size, num_samp=num_samp
                )
                return summed_guidance_loss(
                    guidance, states.reshape(batch_size, num_samp, -1, 6), data_batch
                )

            return cost

        @torch.no_grad()
        def conditional_sample(
            self,
            data_batch,
            horizon=None,
            num_samp=1,
            class_free_guide_w=0.0,
            aux_info=None,
            return_diffusion=False,
            return_guidance_losses=False,
            apply_guidance=True,
            **_kwargs,
        ):
            if class_free_guide_w != 0.0:
                raise NotImplementedError("the flow sampler has no classifier-free guidance")
            batch_size = data_batch["history_positions"].size(0)
            horizon = horizon or self.horizon
            aux_info = TensorUtils.repeat_by_expand_at(aux_info, repeats=num_samp, dim=0)
            curr_states = aux_info["curr_states"]
            x0 = torch.randn(
                (batch_size * num_samp, horizon, self.action_dim), device=curr_states.device
            )

            guidance = self.current_perturbation_guidance.current_guidance
            cost_fn = None
            if guidance is not None and apply_guidance:
                cost_fn = self._cost_fn(guidance, data_batch, batch_size, num_samp)
            frozen = None
            if self.disable_control_on_stationary and self.stationary_mask is not None:
                frozen = self.stationary_mask.to(device=x0.device, dtype=torch.bool)

            result = sample_actions(
                x0,
                lambda x, t: self.velocity(x, t, aux_info),
                self.num_steps,
                cost_fn=cost_fn,
                guidance_scale=self.guidance_scale,
                frozen_mask=frozen,
                hold_value=self._scaled_zero_action(x0),
                record=return_diffusion,
            )
            actions, visited = result if return_diffusion else (result, None)

            def to_output(x):
                states = self.convert_action_to_state_and_action(x, curr_states)
                return TensorUtils.reshape_dimensions(
                    states, begin_axis=0, end_axis=1, target_dims=(batch_size, num_samp)
                )

            out = {"pred_traj": to_output(actions)}
            if return_guidance_losses:
                guide_losses = {}
                if guidance is not None:
                    with torch.enable_grad():
                        _, guide_losses = self.current_perturbation_guidance.compute_guidance_loss(
                            actions, data_batch, num_samp=num_samp
                        )
                out["guide_losses"] = guide_losses
            if return_diffusion:
                out["diffusion"] = torch.stack([to_output(x) for x in visited], dim=3)
            return out

    class FlowTrafficModel(DiffuserTrafficModel):
        """CTG's diffuser Lightning module with a flow matching policy.

        ``algo_config.flow_num_steps`` and ``algo_config.flow_guidance_scale``
        set the sampler when present. ``set_flow_sampling`` changes them on
        both the trained and the EMA policy.
        """

        def __init__(self, algo_config, modality_shapes, registered_name, **kwargs):
            super().__init__(algo_config, modality_shapes, registered_name, **kwargs)
            self.nets["policy"].__class__ = FlowPolicy
            if self.use_ema:
                self.ema_policy.__class__ = FlowPolicy
            self.set_flow_sampling(
                num_steps=_config_value(algo_config, "flow_num_steps", DEFAULT_NUM_STEPS),
                guidance_scale=_config_value(
                    algo_config, "flow_guidance_scale", DEFAULT_GUIDANCE_SCALE
                ),
            )

        def on_save_checkpoint(self, checkpoint):
            super().on_save_checkpoint(checkpoint)
            checkpoint["cur_train_step"] = self.cur_train_step

        def on_load_checkpoint(self, checkpoint):
            super().on_load_checkpoint(checkpoint)
            self.cur_train_step = checkpoint.get("cur_train_step", checkpoint.get("global_step", 0))

        def set_flow_sampling(self, num_steps=None, guidance_scale=None):
            policies = [self.nets["policy"]]
            if self.use_ema:
                policies.append(self.ema_policy)
            for policy in policies:
                if num_steps is not None:
                    policy.num_steps = int(num_steps)
                if guidance_scale is not None:
                    policy.guidance_scale = float(guidance_scale)

    return FlowPolicy, FlowTrafficModel


def _config_value(config, name, default):
    # CTG's config is a dict whose missing keys read as an empty Dict, so
    # test membership instead of reading the key.
    if isinstance(config, dict):
        value = config.get(name)
    else:
        value = getattr(config, name, None)
    return default if value is None else value


_CLASSES = None


def __getattr__(name):
    """Build the CTG classes on first lookup, so this module imports without CTG."""
    global _CLASSES
    if name not in ("FlowPolicy", "FlowTrafficModel"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if _CLASSES is None:
        _CLASSES = dict(zip(("FlowPolicy", "FlowTrafficModel"), _build_classes()))
    return _CLASSES[name]

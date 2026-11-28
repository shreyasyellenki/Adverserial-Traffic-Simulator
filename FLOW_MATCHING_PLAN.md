# Flow matching model and training

This is the plan for the next experiment. The standalone flow-matching functions and CPU tests are implemented. CTG integration and training are pending. The midway diffusion side stays as the comparison column: the released CTG checkpoint, the IDM ego in `scripts/idm_ctg_adapter.py`, and `ego_path_distance` in `scripts/ego_path_cost.py`. The weight sweep at 1, 2, and 5 is already done. Do not rerun it and do not retrain CTG.

The proposal's next experiment is the same generator with a different sampler. Flow matching uses the same conditioning and the same action output, the straight path `x_t = (1-t) x_0 + t x_1`, the velocity loss `||v_θ(x_t, t, c) - (x_1 - x_0)||^2`, and guidance `x̂_1 = x_t + (1-t) v_θ` with `-λ ∇_{x_t} J(x̂_1)` added to the velocity.

Training is two steps. Smoke-train on the 10-scene mini split, then train on the cluster with the full nuScenes trainval annotations and maps. That second job is the only place the mini-only rule is lifted. No camera, no LiDAR, and no `torch==1.11.0+cu113` on the Mac. The Mac cannot import CTG because `l5kit` is not installed, so the math tests stay on the Mac and both training jobs run on the cluster.

```mermaid
flowchart LR
  batch[CTG batch: map, history, state] --> unet[Same TemporalMapUnet]
  unet --> vel[Velocity over acc and yaw rate]
  vel --> dyn[Unicycle dynamics]
  dyn --> action[Positions and yaws]
  action --> idm[IDM adapter overwrites ego]
  action --> cost[ego_path_distance]
  cost --> vel
```

## Model

`scripts/flow_matching.py` uses only PyTorch, so it can be tested on the Mac:

- Interpolant and target velocity as written above. `t = 0` is noise and `t = 1` is data. CTG's diffusion index runs the other way; keep the two clocks separate.
- Mean-squared loss against `x_1 - x_0`.
- Euler step, with the step count chosen at sampling time. Training has no 100-step noise schedule.
- Guided velocity using a provided differentiable `J`. Rows marked stationary get zero added velocity.

The quantity being transported is the same one CTG denoises. In `third_party/CTG/tbsim/configs/algo_config.py`, `diffuser_input_mode` is `state_and_action`: the network outputs acceleration and yaw rate over horizon 52 at `step_time` 0.1, conditioned on the raster map, raster history (30 frames), and current state. `third_party/CTG/tbsim/models/diffuser.py` rolls those actions through `unicyle_forward_dynamics` and scores guidance on the resulting `(x, y, vel, yaw, acc, yawvel)` state.

A policy module in `scripts/` reuses that unet, the nuScenes normalization, and that dynamics conversion. Sampling returns the same positions and yaws that `DiffuserTrafficModel.get_action` returns, so `scripts/idm_ctg_adapter.py` and the scene editor do not change. Stationary vehicles stay on the `current_speed` mask at 0.5 m/s.

Guidance calls the existing `EgoPathDistance` on the clean action estimate after the dynamics roll, then adds the proposal's velocity correction. The ego polyline stays the logged path, because the IDM adapter overwrites the sampled ego.

### Flow matching interface and work split

- **Jiachen** implemented the training pair, loss, Euler sampler, and guidance correction in `scripts/flow_matching.py`. `make_training_pair(x0, x1, t)` returns `(x_t, target_velocity)`. Pass the model output and target to `flow_loss(predicted_velocity, target_velocity)`. The sampler `sample_euler(x0, velocity_fn, num_steps)` takes normalized acceleration and yaw-rate sequences. The callback `velocity_fn(x, t)` receives one flow time per batch row as a `[batch]` tensor and returns a tensor with the same shape as `x`. Flow time runs from 0 to 1.
- For guided sampling, the callback can call `guided_velocity(x, t, velocity_fn, cost_fn, weight, frozen_mask)`, where the inner `velocity_fn` predicts the base velocity. `cost_fn` decodes the estimated clean actions with CTG dynamics and returns a differentiable scalar. Pass a boolean `[batch]` mask on the same device as the actions to skip the correction for ego or stationary rows.
- **Nikhil** can start the CTG wrapper with a dummy velocity function that returns zeros. The wrapper handles map and history conditioning and uses CTG’s vehicle dynamics to convert sampled actions into positions and yaws in the existing rollout format.
- **Shreyas** can set up the training launcher and nuScenes mini config in parallel. Once the sampler, wrapper, and launcher are connected, Jiachen will run the first short mini training job and check that the loss drops on a fixed batch and the sampled positions and yaws are finite.

## Training

`third_party/CTG/scripts/train.py` builds the data module and a Lightning module from `algo_factory`. Do not edit `third_party`. A launcher, `scripts/run_fm_train.py`, registers a `flow` algorithm the same way `scripts/run_ctg_guidance.py` patches the rollout: wrap the factory, then run the existing trainer.

The Lightning module copies the batch path in `DiffuserTrafficModel.training_step` (agent-centric conversion, conditioning dropout) and swaps only the loss. Match the registered `trajdata_nusc_diff` settings that define the comparison: horizon 52, history 30, dt 0.1, map encoder, Adam learning rate, batch size, and EMA. Eval already reads `ema_policy`, so keep EMA.

Two data settings, one architecture:

- Smoke job: `nusc_mini` and the existing `data/nuscenes` cache. A few hundred steps. Done when the loss on a fixed batch drops and one sample has finite positions and yaws.
- Comparison job: nuScenes trainval annotations and maps only, including the map-expansion masks the devkit needs. Download that on the cluster, not on the Mac. Cap the first run well under the released checkpoint's 70k iterations, save resumable checkpoints, and stop if validation loss diverges. The 70k-iteration CTG budget is not assumed.

## Closed-loop comparison

`scripts/run_ctg_fm.py` loads the flow checkpoint and otherwise follows `GUIDANCE_run.md`: same 10 mini scenes, seed 0, `current_speed`, IDM ego, `ego_path_distance` at weights 1, 2, and 5. Default sampler is 10 Euler steps, against CTG's 100 diffusion steps. Record function evaluations and wall clock per scene.

The diffusion numbers already measured stay the other column: failure, box collision, disk off-road, realism deviation, ego collisions, near misses, and minimum TTC. The claim to test is the proposal's: flow matching is faster, and realism drops faster as the weight grows because there are fewer repair steps.

When the runners exist, `FM_run.md` should carry the smoke command, the trainval command, the eval command, and the Mac limits, in the same form as `GUIDANCE_run.md`.

## Tests on the Mac

In `tests/test_flow_matching.py`, without importing CTG:

- Endpoints: `t = 0` returns noise and `t = 1` returns the data sample.
- The loss target equals `x_1 - x_0`, and the loss equals a hand-computed mean square.
- Euler integration of a constant field lands on the data sample.
- A synthetic path cost produces a correction toward the path. Channels the cost does not depend on get zero correction in this test.
- The ego and stationary rows retain their base velocity.

## Outside this plan

The ego-path cost does not require the adversary to arrive when the ego does, which is why weights 1, 2, and 5 produced no ego collisions. A time term, extra costs, pedestrians and cyclists, repulsion, and failure clustering stay later. `scripts/score_scenes.py` still does not read CTG's `data.hdf5`. The comparison table uses CTG's own parser, as the diffusion runs did.

## Implementation steps

1. **Done.** Add the interpolant, velocity loss, Euler step, and guided velocity update, with CPU tests that do not import CTG.
2. Wrap CTG's TemporalMapUnet, normalization, and unicycle dynamics so sampling returns the same positions and yaws as the diffuser.
3. Add a launcher that registers the flow module on CTG's trainer, plus the mini smoke config, the trainval cluster config, and `FM_run.md`.
4. Add a closed-loop runner that reuses the IDM adapter and the ego-path cost, and records step count and wall clock.

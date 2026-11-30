# Flow matching model and training

This is the plan for the next experiment. The midway diffusion side stays as the comparison column: the released CTG checkpoint, the IDM ego in `scripts/idm_ctg_adapter.py`, and `ego_path_distance` in `scripts/ego_path_cost.py`. The weight sweep at 1, 2, and 5 is already done. Do not rerun it and do not retrain CTG.

Jiachen completed the 300-step nuScenes mini training and tested the final
checkpoint in a closed-loop IDM rollout on `scene-0916`. See [FM_run.md](FM_run.md)
for results, commands, and the Drive file list.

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
- **Nikhil** added the CTG wrapper, `FlowTrafficModel` in `scripts/flow_wrapper.py`, constructed as `FlowTrafficModel(algo_config, modality_shapes, registered_name)`. It is `DiffuserTrafficModel` with the policy's loss and sampler swapped, so CTG's batch path, conditioning dropout, EMA, validation, and `get_action` are unchanged and the state dict has the diffuser's keys. Each network call rolls the scaled actions through CTG's unicycle dynamics into the six-channel state the unet was built for, and the output is a velocity over acceleration and yaw rate. Sampling returns the same positions and yaws as the diffuser. Stationary rows (`current_speed`) are held at zero action and get no guidance. Guidance reads the guidance configs CTG already uses, including `ego_path_distance`, summed over the guided rows rather than averaged. `algo_config.flow_num_steps` (default 10) and `algo_config.flow_guidance_scale` (default 1.0) set the sampler, or call `set_flow_sampling` on a loaded model. Classifier-free guidance is not supported.
- **Shreyas** wrote the training launcher in `scripts/run_fm_train.py`. `MINI_TRAIN` is the smoke run and `TRAINVAL` is the cluster run. The launcher clones `trajdata_nusc_diff`, applies the selected object, and registers the algorithm name `flow` before `train.py` loads. Every field, the current values, and the commands are in [FM_run.md](FM_run.md).
- **Jiachen** ran the mini training on AWS, checked loss on a fixed batch and finite trajectory samples, and saved the final weights. He added `--flow` to `scripts/run_ctg_guidance.py`, ran the 100-step IDM and ego-path guidance check, and scored the output with the existing tools.

## Training

`third_party/CTG/scripts/train.py` builds the data module and a Lightning module from `algo_factory`. `scripts/run_fm_train.py` wraps that factory and the config registry, then runs the existing trainer. The wrapper subclasses `DiffuserTrafficModel`, so it runs that class's `training_step` batch path (agent-centric conversion, conditioning dropout) and swaps only the loss. Match the registered `trajdata_nusc_diff` settings that define the comparison: horizon 52, history 30, dt 0.1, map encoder, Adam learning rate, and EMA. Eval already reads `ema_policy`, so keep EMA. The smoke run stops before EMA starts at step 4000. The trainval cap passes that start. The field values are in [FM_run.md](FM_run.md).

Two data settings, one architecture:

- Smoke job: wired. Read `FM_run.md`.
- Comparison job: `python -m scripts.run_fm_train --trainval`. Read `FM_run.md` for every parameter, the checkpoint interval, and `--resume`. nuScenes trainval annotations and maps only, including the map-expansion masks the devkit needs. Download that on the cluster, not on the Mac. Cap the first run well under the released checkpoint's 70k iterations, and stop if validation loss diverges. The 70k-iteration CTG budget is not assumed.

## Closed-loop comparison

`scripts/run_ctg_guidance.py --flow` loads the Flow Matching checkpoint and
uses the existing scene editor, IDM ego, and guidance. For the formal
comparison use the same 10 mini scenes, seed 0, `current_speed`, and
`ego_path_distance` at weights 1, 2, and 5. The default sampler is 10 Euler
steps, versus CTG's 100 diffusion steps. With one scene per batch, the runner
logs actual network calls and elapsed time for each scene.

The diffusion numbers already measured stay the other column: failure, box collision, disk off-road, realism deviation, ego collisions, near misses, and minimum TTC. The claim to test is the proposal's: flow matching is faster, and realism drops faster as the weight grows because there are fewer repair steps.

[FM_run.md](FM_run.md) is the source for both commands, every settings field, and the Mac limits.

## Tests on the Mac

Launcher tests, all without importing CTG: `tests/test_fm_train_config.py` checks the mini override, `tests/test_fm_trainval.py` checks the separate splits, the checkpoint interval, resume, and `--trainval`, `tests/test_fm_factory.py` checks that the name `flow` builds the wrapper and that a missing `scripts/flow_wrapper.py` stops with that module name, and `tests/test_fm_launcher.py` checks that the patches are installed before `train.py` would load and that a missing wrapper never starts training.

`tests/test_flow_matching.py` covers the interpolant, loss, Euler step, and guidance correction. `tests/test_flow_wrapper.py` covers the wrapper's CTG-free parts: the flow-time mapping, the masked loss, the sampling loop with a zero velocity, held stationary rows, and the summed guidance cost. `FlowTrafficModel` itself needs CTG, so its test is skipped on the Mac.

## Outside this plan

The ego-path cost does not require the adversary to arrive when the ego does, which is why weights 1, 2, and 5 produced no ego collisions. A time term, extra costs, pedestrians and cyclists, repulsion, and failure clustering stay later. `scripts/score_scenes.py` still does not read CTG's `data.hdf5`. The comparison table uses CTG's own parser, as the diffusion runs did.

## Implementation steps

1. **Done.** Add the interpolant, velocity loss, Euler step, and guided velocity update in `scripts/flow_matching.py`, with CPU tests.
2. **Done.** Add `scripts/flow_wrapper.py` so sampling returns the same positions and yaws as the diffuser. The launcher already calls this class.
3. **Done.** Run the 300-step mini training and record the fixed-batch and finite-sample checks in `FM_run.md`.
4. **Done.** Connect the Flow Matching checkpoint to the existing closed-loop runner and verify the IDM, guidance, timing, and scoring path on one mini scene.
5. **Done in the launcher.** `python -m scripts.run_fm_train --trainval` uses separate splits, the checkpoint interval, and `--resume`. The parameters are in [FM_run.md](FM_run.md). Agree on a step or GPU-hour limit before launching the comparison training on AWS.
6. Use the trainval checkpoint to check the guidance scale on a few scenes, then run the full comparison. Use the same GPU type for the timing comparison with CTG.

# Shreyas midway contribution

This note covers the work in this session: the local nuScenes and scoring setup, the reading of my groupmates' CTG and IDM results, and the code those results led to. The GPU rollouts and the IDM controller itself were theirs. What I did with those results is below.

## What I built

The session started from an empty repo and a midway deadline. The constraint that shaped every later choice was to stay on the nuScenes mini split, keep scene loading on CPU, and spend the cluster only on checkpoint sampling.

I set up the environment and the data the rest of the project stands on.

- `scripts/setup.sh` clones the pinned CTG, trajdata, and Pplan revisions, installs the dependency set that actually resolves on this Mac, and downloads mini annotations, the map expansion, and the four hash-named map masks the devkit opens.
- `scripts/load_one_scene.py` loads one real mini agent through trajdata in the world frame and checks that it sits on a lane or a drivable area.
- `README.md` tells a groupmate to run the setup script. `data/` and `third_party/` stay untracked so a clone does not vendor CTG or the dataset.

I wrote `scripts/score_scenes.py` and `tests/test_score_scenes.py`. One script reports three columns rather than one blended score.

- Realism is a 1D Wasserstein distance on pooled speed, acceleration, jerk, and yaw rate. Yaw rate is the wrapped heading change over the timestep.
- Rule keeping scores agents who are not the ego and not a designated adversary: off-road and wrong-way on vehicle timesteps, and oriented-box overlap among background agents.
- Criticality, given an ego id, reports ego collision rate, near-miss rate at a 1 m box gap, and minimum time to collision.

The tests are synthetic plus one real mini scene. On the full mini split with the logged ego, the script produced a realism half-versus-half (speed 1.92 m/s, acceleration 0.15 m/s², jerk 0.47 m/s³, yaw rate 0.012 rad/s), rule-keeping rates (off-road 8.1%, wrong-way 1.4%, background box overlap 10.8%), and a logged-ego criticality of no collisions, a 0.30 near-miss rate, and a minimum TTC of about 0.15 s. The box-overlap number is annotation overlap, not a crash rate. The script still does not read CTG's `data.hdf5`, so it cannot yet score a rollout. Both handoffs tell the cluster run to keep that file.

`CTG_run.md` is the handoff for the unmodified checkpoint. It names `iter70000.ckpt`, `Diffuser`, and `trajdata_nusc_diff`, tells them to point the eval config at the 10 mini scenes instead of trainval, and says not to retrain. A JSON override cannot drop the trainval entry, because CTG merges nested dicts and then opens every directory. The handoff therefore gives the Python block to edit.

After the IDM controller landed, I wrote the connection to CTG and the next experiment.

- `scripts/idm_ctg_adapter.py` and `tests/test_idm_ctg_adapter.py` replace only the ego rows of a CTG action with `IDMEgo.step`. Ten tests, no GPU.
- `scripts/run_ctg_idm.py` and `IDM_run.md` launch that adapter and tell the cluster run to write `nusc_results/idm_scene_edit_eval`, leaving the original baseline directory alone.
- `scripts/ego_path_cost.py` and `tests/test_ego_path_cost.py` are the one guidance cost: minimum distance from one moving vehicle to the logged ego path. Twenty-three tests, no GPU.
- `scripts/run_ctg_guidance.py` and `GUIDANCE_run.md` add that cost on top of the IDM launcher. Results go to `nusc_results/guide_scene_edit_eval`. The weight for this run is 1.

## How my groupmates' results changed the work

### The CTG baseline

The checkpoint run came back at 1.11% collisions and 1.23% disk off-road on the 10 mini scenes. Our scorer, pointed at the same vehicles, matched 169 tracks. Their generated traffic was smoother than the log on jerk (95th percentile absolute jerk 2.79 versus 6.86 m/s³) and higher on wrong-way (2.61% versus 1.49%). I treated that run as the replication number and did not ask for a retrain. `mean_real_dev` stays in the table only with the label that CTG's histograms were built on trainval, not on mini.

They asked whether scene-0103 and scene-1100 were worth rerunning with the stationary-vehicle setting changed from `current_speed` to `any_speed`. `current_speed` freezes a vehicle when its logged speed at the first future step is at most 0.5 m/s. `any_speed` freezes it only if it never exceeds 0.5 m/s over the whole logged future. The rerun released all four of those cars from the mask, and none of them pulled away. The farthest was about 10 cm from the recording, including the scene-0103 car that travels 37.3 m in the log. I read that as the model failing to start from a stop, not as a threshold that should be lowered. The midway report should keep the original `current_speed` numbers as the baseline and mention the start-from-stop failure. The `any_speed` run is a diagnostic, not a replacement baseline.

### The IDM controller

Nikhil's `scripts/idm_ego.py` (commit `468d38b`) is the closed-loop ego: it follows the logged path, extended 200 m straight, and IDM sets the speed. The lead is the nearest agent whose footprint overlaps the ego corridor. A logged ego that never reaches 0.5 m/s is returned unchanged. I re-ran the 21 tests and they passed. I did not rewrite the controller.

On the 10 mini scenes, replayed against non-reactive logged agents, that IDM ego collides in scene-0103, scene-0757, and scene-1100. The logged ego collides in none. Those collisions are not comparable to the 1.11% CTG number, because the replay covers the whole scene and the CTG number covers the rollout window. The useful piece was `IDMEgo.step`, which is the hook a simulator can call.

Connecting that hook was not a matter of dropping it into `RolloutWrapper`'s ego slot. The trajdata scene editor never splits the ego out. It calls one policy for every agent, then `EnvUnifiedSimulation` applies the first `n_step_action` waypoints (5, at 0.1 s) as offsets from the pose at the start of the chunk. All five share that same origin. The stationary mask zeros diffuser outputs inside the model, before `get_action` returns, so a slow ego would stay pinned unless the replacement happens after the action comes back. `Action.positions` returns a copy, so the new waypoints have to be assigned through the setter or they are thrown away.

That reading is why the adapter is a separate script. It wraps `guided_rollout`, keeps one `IDMEgo` per scene across chunks, builds the reference path from the logged future in world coordinates, and overwrites only the agent named `ego`. Other agents, including vehicles the mask freezes, stay on the diffuser sample. The parked rule matches the controller: a logged ego under 0.5 m/s is left to CTG. The path is queried from the sim scene for the rollout horizon (100 steps, 10 s), because the observation future is only 5.2 s and the path would otherwise go straight too early.

### The closed-loop IDM run

The cluster run of that adapter came back as the right control for guidance. IDM drove the ego in 9 scenes. CTG kept the parked ego in scene-0553, which is the parked rule firing, not a failed hook. Neither the baseline nor the IDM run had an ego collision. The baseline had one near-miss scene and the IDM run had zero. CTG's overall collision rate stayed at 1.11%. Disk off-road rose from 1.23% to 1.50%.

I took two things from that. The off-road increase belongs in the control row, not as a reason to rerun. And the control being no more critical than the baseline is what the cost has to move. The comparison for the guidance run is this IDM directory, not the original checkpoint run, because the ego policy changed. The cost also has to aim at the path `IDMEgo` will drive. The diffuser's ego prediction is discarded after `get_action`, so a loss aimed at that prediction would steer a vehicle toward a car that never gets executed.

## Design choices

Realism, rule keeping, and criticality stay as three reported columns in one script. Waymo's sim-agent score is a likelihood under histograms of rollouts, with collision and off-road weighted higher. CTG reports a Wasserstein-style deviation against trainval histograms. I kept Wasserstein on our own kinematics, computed on mini against mini, and left their `mean_real_dev` as their number with its trainval caveat. One blended meta-score would have hidden which column moved.

The IDM and guidance launchers patch CTG at import time instead of editing `third_party/`. The control command stays `scripts/run_ctg_idm.py`. The guidance command is a second launcher that installs the same adapter and then appends one config entry. Stock guidance stays on, because the control run had `apply_guidance` true. The new run adds one cost beside it.

The adversary is one vehicle per scene: the nearest vehicle, other than the ego, whose first logged future step is faster than 0.5 m/s. That threshold is the same one the stationary mask uses. Guiding a stopped car would not show up in the executed scene. Pedestrians and cyclists are not candidates for this run. The loss value is the minimum over the horizon of the distance from the predicted positions to the polyline, in meters, and the gradient is the gradient of that minimum. Rows under the speed threshold are detached so the mask and the cost do not fight. The path is cached at the first guidance setup and held for the rest of the rollout, including the 200 m extension the IDM path uses. There is no lambda sweep. Weight 1 is the run `GUIDANCE_run.md` asks for.

A test failure during the adapter work was the test, not the controller. The free-road check expected exactly 0.5 m of travel in 0.1 s at 5 m/s, but the fixture had left a stopped car on the ego's path, so IDM braked and traveled 0.4975 m. Moving that car off the path made the scene a free road. The implementation was left as written.

## What was difficult

The mini tarball does not lay out the way the devkit expects. Annotations and the map expansion were not enough. The devkit also opens four hash-named mask PNGs that live in the tarball's `maps/` directory. The first scene load failed until those were extracted beside the expansion, and the setup script's skip check had to require them so a groupmate's run does not look "done" without them.

trajdata drops the vector map unless `collate` is true. The first "moving agent" the loader printed was a pedestrian off the road, because a closest-lane fallback always returns something. The loader now requires a real lane or a drivable-area hit, and motion of more than 0.5 m.

CTG's eval config, action frame, and guidance hook each had a trap that only showed up by reading the rollout, not the paper.

- The action frame is a chunk-start offset, not a string of deltas. All five executed waypoints are expressed relative to the same pose. Writing successive deltas would have compounded the ego's motion.
- Future positions in the observation are in the ego's frame at the current pose, because `trajdata_standardize_data` is true. The sim-scene cache is in the world frame and starts at the next timestep. The adapter uses the cache for the path and falls back to the observation transform if that query fails.
- `RolloutWrapper.eval` assumes both an ego policy and an agents policy exist. Passing only an IDM ego there crashes, and this env does not split the ego out anyway.
- Guidance positions are in the agent frame. CTG converts them with the `world_from_agent` matrix by transposing it and applying it to row vectors. The cost uses that same conversion. A first version called tensor methods on the numpy matrix the tests stored, which the tests caught.

This Mac cannot launch either rollout. `scripts/setup.sh` skips `l5kit` because it conflicts with the pinned numpy, and importing CTG's scene editor pulls `l5kit` in. The cluster environment that already ran the baseline can import it. The adapter and the cost were tested here by reproducing the frame math, the ego-row overwrite, the adversary filter, and the gradient, without loading the checkpoint.

## What this leaves for the report

The replication number is the original `current_speed` run. The IDM closed-loop run is the control, with the off-road move from 1.23% to 1.50% and scene-0553 called out. The guidance run is specified and handed off. It has not been executed in this session. Minimum time to collision on the rollouts waits on a reader for `data.hdf5`. Flow matching, a lambda sweep, and extra costs are after this run.

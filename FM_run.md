# Flow Matching training handoff

This file is the source for both training jobs: the mini smoke run, the trainval run, every settings field, and how to resume. Change a run by editing the field named below in `scripts/run_fm_train.py`. Do not edit `third_party/`.

Jiachen ran and verified the 300-step Flow Matching training on nuScenes mini. He added `--flow` to the existing guidance runner and used the final mini checkpoint to test the IDM ego, ego-path guidance, and scoring on `scene-0916`.

Use the mini annotations and maps for the smoke run. The trainval job is the only place that rule is lifted, and only for annotations and maps.

## Where to run it

Run it on the cluster, from the repository root. `CTG_run.md` covers `scripts/setup.sh`, the mini annotations and maps, and the CUDA build of torch 1.11. Use that setup. Do not copy the Mac `.venv` to the cluster.

Do not install `torch==1.11.0+cu113` on the Mac. The Mac environment does not have `l5kit`, so `import tbsim` fails there and this command cannot start. Leave the Mac on the CPU wheel of `torch==1.11`.

## What has to be on the branch first

`scripts/run_fm_train.py` is the launcher. It does not edit `third_party/`. Before the process starts it loads `FlowTrafficModel` from `scripts/flow_wrapper.py`. That class has to accept `algo_config`, `modality_shapes`, and `registered_name`. The sampler it calls is `scripts/flow_matching.py`.

If `scripts/flow_wrapper.py` is not importable, the launcher prints that module name and exits before `train.py` is loaded. Stop there. The training script is not the missing piece.

## What the launcher changes

The registered `trajdata_nusc_diff` config still names `nusc_trainval-train` and `nusc_trainval-val`. The launcher clones that config and overwrites the clone. Do not pass `--dataset_path`. That flag is forwarded to CTG and only sets `train.dataset_path`. It does not select the split.

## Run parameters

`MINI_TRAIN` is the smoke run. `TRAINVAL` is the cluster run. Both objects are in `scripts/run_fm_train.py`. Edit one field there. A command-line value wins only for the launch fields: `--name`, `--output_dir`, `--config_name`, and `--config_file`. `--debug` and `--resume` are flags. `--trainval` selects `TRAINVAL`. Without that flag the command uses `MINI_TRAIN`.

`horizon` is also written to `future_num_frames`. `history_num_frames` is also written to the ego and neighbor history lengths. `batch_size` and `num_data_workers` are written to both the training and validation loaders. `valid_sources` left unset repeats `train_sources`. The data-directory key is the split name before the first hyphen, so `nusc_trainval-train` and `nusc_trainval-val` share the key `nusc_trainval`.

`save_every_n_steps` left unset uses `num_steps`. A set interval has to be shorter than `num_steps`. On the trainval job it also has to be longer than the registered validation interval of 500, or CTG will not save the best validation checkpoint.

The launcher does not change the map encoder, the Adam learning rate, the EMA decay, the EMA start step of 4000, the validation interval of 500, or the datamodule class. Those stay on the registered config. The 300-step smoke run stops before EMA moves. The 5000-step trainval cap passes that start, so the EMA weights move on that job.

| Field | `MINI_TRAIN` | `TRAINVAL` | What changing it does |
| --- | --- | --- | --- |
| `train_sources` | `nusc_mini` | `nusc_trainval-train` | Training split |
| `valid_sources` | unset, so validation repeats training | `nusc_trainval-val` | Validation split |
| `data_dir` | `data/nuscenes` | `data/nuscenes-trainval` | Directory stored for every split key |
| `cache_location` | `data/cache` | `data/cache` | Trajdata cache |
| `horizon` | 52 | 52 | Horizon and `future_num_frames` |
| `history_num_frames` | 30 | 30 | History, ego history, and neighbor history |
| `step_time` | 0.1 | 0.1 | Dataset step time |
| `num_steps` | 300 | 5000 | Step cap. Keep the trainval value under 70,000 until the group changes this field. |
| `save_every_n_steps` | unset, so every 300 steps | 1000 | Fixed checkpoint interval and `train.save.every_n_steps` |
| `batch_size` | 4 | 4 | Training and validation batch size |
| `num_data_workers` | 1 | 1 | Training and validation workers |
| `rollout_enabled` | off | off | Closed-loop rollout during training |
| `algo_name` | `flow` | `flow` | Name that makes the factory build the flow wrapper |
| `wrapper_module` | `scripts.flow_wrapper` | `scripts.flow_wrapper` | Module that has to define the wrapper class |
| `wrapper_class` | `FlowTrafficModel` | `FlowTrafficModel` | Class the factory builds |
| `config_name` | `trajdata_nusc_diff` | `trajdata_nusc_diff` | Registered experiment. `--config_name` or `--config_file` replaces it. |
| `experiment_name` | `fm_mini_smoke` | `fm_trainval` | Run name. `--name` replaces it. |
| `output_dir` | `runs/fm_mini` | `runs/fm_trainval` | Output root. `--output_dir` replaces it. |
| `debug` | off | off | The smoke command passes `--debug`. Do not pass it on the trainval job. |
| `log_wandb` | on | off | Written onto the clone. The smoke command still passes `--debug`, which suppresses wandb. |
| `resume_from` | unset | unset | Checkpoint file. `--resume` replaces it. |

The scene-editor edit in `CTG_run.md` is not part of either training command. Run from the repository root so the data directory and `data/cache` resolve. The first launch builds the trajdata cache and will spend time on the maps before the first step.

The fixed checkpoint for the smoke run is every 300 steps, because `save_every_n_steps` is unset and the interval then follows `num_steps`. It also writes `last.ckpt`. `--debug` does not change that callback. `--debug` does set the config save interval to 10 and validation to every 5 steps, and it does not write the terminal log. Keep the smoke-run stdout.

## Mini command

```bash
python -m pip install 'imageio==2.37.0'
python -m scripts.run_fm_train --debug
```

Use the GPU environment's Python for both commands. CTG imports `imageio` when it loads the trainer.

`--debug` turns wandb off. Without it, CTG's trainer expects `WANDB_APIKEY` and will not start. Debug also asks for validation every 5 steps. Rollout stays off, so this job does not enter the simulator.

The run directory is `runs/fm_mini/fm_mini_smoke/`. The config for the first launch is `runs/fm_mini/fm_mini_smoke/run0/config.json`. Use a fresh `--name` on a rerun to keep the existing results and avoid the overwrite prompt.

`--debug` does not write the terminal log to a file. Keep the job stdout.

## What to check

This job is done when both of these are true:

- The loss on one fixed training batch is lower after the 300 steps than it was on that same batch before them.
- One sample from the trained module has finite positions and finite yaws.

In `config.json`, `trajdata_source_train` and `trajdata_source_valid` should both be `nusc_mini`, and the algorithm name should be `flow`. If either split is still `nusc_trainval`, the override did not land. Stop and send the file back.

EMA in the registered diffuser config starts at step 4000, which this 300-step run never reaches. The finite-sample check is on the module that just trained, not on a moved EMA copy.

## What to bring back

- the job stdout, including the loss on the fixed batch before and after
- `runs/fm_mini/fm_mini_smoke/run0/config.json`
- any checkpoint written under that run's `checkpoints/` directory
- wall time, GPU type, and `torch.__version__`

## Mini result

On an NVIDIA A10G with PyTorch `1.11.0+cu113`, the verified run finished
300 steps in 215.92 s. With the same training batch and the same sampled noise
and flow times, the loss went from 11.7856 to 4.9249. One sample per agent in
that batch produced finite positions and yaws for all four 52-step tracks.
The run saved `iter300_final_weights.ckpt`, the final weights for inference,
along with the config, log, samples, and `verification.json`. Both training
and validation used mini, so this run checks integration.

## Closed-loop mini check

Use the CTG mini rollout setup in [GUIDANCE_run.md](GUIDANCE_run.md). In the
existing guidance command, add `--flow`, point `--policy_ckpt_dir` at the
Flow Matching run directory, and use its checkpoint key and a new output
directory. Use a checkpoint directory containing only the matching
`config.json`. The runner uses CTG's Diffuser evaluation path to keep the
existing guidance and IDM hooks active while loading the Flow Matching model.

Save the following as `one_scene.json` on EC2. It selects `scene-0916`.

```json
{
  "trajdata": {
    "trajdata_source_test": ["nusc_mini"],
    "trajdata_data_dirs": {"nusc_mini": "data/nuscenes"},
    "trajdata_cache_location": "data/cache",
    "eval_scenes": [9],
    "num_scenes_to_evaluate": 1
  }
}
```

Run this from the repo root with the GPU environment's Python executable.

```bash
EGO_PATH_COST_WEIGHT=1.0 python scripts/run_ctg_guidance.py --flow \
  --config_file one_scene.json \
  --results_root_dir nusc_results/fm-mini-closed-loop-check \
  --prefix flow_ \
  --num_scenes_per_batch 1 \
  --env trajdata \
  --policy_ckpt_dir runs/fm_mini/fm_mini_verified \
  --policy_ckpt_key iter300_final_weights.ckpt \
  --editing_source config heuristic \
  --registered_name trajdata_nusc_diff \
  --seed 0
```

The `Flow rollout` line reports the Euler step count per sample, total network
evaluations and the elapsed time for that scene. Keep the generated
`flow_scene_edit_eval/data.hdf5` and `stats.json` and use the same CTG results
parser as in [GUIDANCE_run.md](GUIDANCE_run.md).

The mini checkpoint completed all 100 simulation steps in `scene-0916` on an
NVIDIA A10G. IDM controlled the ego, and CTG initialized the stock guidance
and the ego-path cost at weight 1.0. The run exported 33 finite tracks at the
same starting positions as the earlier CTG run. It used 10 Euler steps per
sample, called the network 200 times, and took 177.499 s in the rollout.
Both CTG result CSVs were written. The ego scorer found no collision or near
miss and reported a minimum TTC of 0.739 s for this scene.

## Files to share on Drive

The folder `fm-mini-results-2026-11-29-for-drive` contains the final mini
weights, training config and verification, and the exported `scene-0916`
rollout with logs and score CSVs. Its `README.md` points to the relevant
results in each subfolder.

## Checkpoints and resume

CTG's trainer hardcodes one checkpoint callback at 10,000 steps and does not keep a last file. That interval is past both the 300-step mini run and the 5,000-step trainval cap, so the job would finish with nothing to resume. `scripts/run_fm_train.py` patches that callback before `train.py` loads. The patch applies only to the callback named `iter{step}`. Validation and rollout callbacks stay as CTG wrote them.

The interval is the `save_every_n_steps` row in the table above. Leave it unset and the interval is `num_steps`. Files go in that run's `checkpoints/` directory: `iter{step}.ckpt` on the interval, and `last.ckpt` at the end. Do not pass `--debug` on the trainval job. Debug rewrites the config save interval to 10 and does not write the terminal log. `TRAINVAL` already turns wandb off.

Resume a mini run from a checkpoint file:

```bash
python -m scripts.run_fm_train --resume path/to/checkpoints/last.ckpt
```

`--resume` belongs to the launcher. It is removed before CTG parses arguments, and Lightning receives the file as `ckpt_path` on `Trainer.fit`. A path on the command line wins over `resume_from` on the settings object. A missing file or a directory stops the launch before training starts. Omit `--resume` to start a new run.

Flow Matching checkpoints save the training counter used by EMA. On resume,
older checkpoints recover the counter from Lightning's saved `global_step`,
so a run that has passed EMA warmup continues averaging the saved weights.

That command still uses the mini settings. A trainval checkpoint has to be resumed with `--trainval` as well, or the job trains on `nusc_mini` for 300 steps.

## Trainval launch

Put the trainval annotations and maps in the `data_dir` from the table, including the map-expansion masks the devkit needs. Download that on the cluster, not on the Mac. Do not pass `--dataset_path` to select the split, and do not pass `--debug`.

The step cap is `TRAINVAL.num_steps` in the table, currently 5000, which is under the released checkpoint's 70,000 iterations. Change that one field when the group picks a different limit. The checkpoint interval is the `save_every_n_steps` row, currently 1000. Install `imageio==2.37.0` in the GPU environment first, the same as the mini command, because CTG imports it when the trainer loads. Run from the repository root:

```bash
python -m scripts.run_fm_train --trainval
```

`--trainval` selects `TRAINVAL` and is removed before CTG sees the arguments. The run directory is `runs/fm_trainval/fm_trainval/`. A command-line `--name`, `--output_dir`, or `--config_name` replaces the matching `TRAINVAL` field and leaves the others in place. Use a fresh `--name` on a rerun to avoid the overwrite prompt.

Continue that same job from its last checkpoint:

```bash
python -m scripts.run_fm_train --trainval --resume runs/fm_trainval/fm_trainval/run0/checkpoints/last.ckpt
```

## Trainval and closed-loop results

Jiachen ran the 5,000-step trainval probe on an NVIDIA A10G and saved
`runs/fm_trainval/fm_trainval_probe_5k/run0/checkpoints/last.ckpt`.
The training command took 20m 08s including cache setup.
On the same 256 held-out windows from 109 validation scenes, with 10 samples
per window, the 5,000-step EMA checkpoint had lower flow loss and lower
best-of-10 errors. The 4,000-step checkpoint had lower average errors.

| EMA checkpoint | Flow loss | Avg. ADE (m) | Avg. FDE (m) | Best-of-10 ADE (m) | Best-of-10 FDE (m) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 3.272 | 1.318 | 3.298 | 0.751 | 1.845 |
| 5,000 | 2.859 | 1.458 | 3.643 | 0.691 | 1.661 |

After the small-scene guidance checks, Jiachen evaluated the 5,000-step EMA
checkpoint on the same 10 nuScenes mini scenes as the original CTG sweep.
Each rollout used seed 0, 100 simulation steps, one scene per batch, the
`current_speed` stationary mask, and the same stock guidance plus
`ego_path_distance`. IDM controlled the ego in nine scenes. The parked ego
in `scene-0553` stayed with the learned policy in both runs. The comparison
checked scene order, track IDs, and initial track positions across models.

Five of the ten rollout scenes also belong to the 500-scene Flow Matching
training split: `scene-0655`, `scene-0757`, `scene-1077`, `scene-1094`,
and `scene-1100`. The table reports a nuScenes mini comparison with
training-split overlap. The 256-window validation comparison above uses
the separate `nusc_trainval-val` split.

| Ego-path weight | Model | Agent box collision | Agent failure | Disk off-road | Realism deviation | Ego collision scenes | Ego near-miss scenes | Min. ego TTC (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | CTG | 9.76% | 10.35% | 1.38% | 0.0603 | 0/10 | 0/10 | 0.129 |
| 1.0 | Flow Matching | 14.68% | 22.45% | 4.67% | 0.0904 | 1/10 | 1/10 | 0.000 |
| 2.0 | CTG | 8.70% | 10.96% | 1.54% | 0.0678 | 0/10 | 1/10 | 0.129 |
| 2.0 | Flow Matching | 11.35% | 19.12% | 4.52% | 0.0869 | 1/10 | 1/10 | 0.000 |
| 5.0 | CTG | 7.54% | 9.79% | 1.71% | 0.0515 | 0/10 | 0/10 | 0.129 |
| 5.0 | Flow Matching | 15.83% | 24.55% | 4.85% | 0.0962 | 1/10 | 1/10 | 0.000 |

A near miss is a positive box gap of at most 1 m. A scene can count as both
a collision and a near miss at different frames or with different vehicles.
All Flow Matching ego collision and near-miss counts came from `scene-1094`.
Track 4 contacted the ego at 8.6 s at weights 1 and 2. Track 2 contacted it
at 6.6 s at weight 5. Guided track 5 stayed at least 1.70 m from the ego
across the three settings. In `scene-0916`, where CTG at weight 2 reached a
0.106 m gap, the Flow Matching guided track stayed at least 9.37 m away at
all three weights.

Flow Matching had higher agent failure, collision, off-road, and realism
deviation values at each tested weight. Realism deviation did not rise
monotonically with weight for either model. This compares the 5,000-step
Flow Matching model with the released 70,000-step CTG checkpoint. The runs
do not isolate how much of the gap comes from training budget or sampler.

The local handoff folder `fm-5k-formal-2026-11-30` contains the aggregate
and per-scene CSVs, trajectory HDF5 files, configurations, and logs. The
training logs, validation comparison, and checkpoint are in
`fm-trainval-probe-5k-2026-11-29`.

### Same-GPU timing at weight 1.0

We reran the released CTG checkpoint on the same AWS A10G instance used
for the saved 5,000-step Flow Matching run. Both used seed 0, the same
ordered 10 mini scenes, 100 simulation steps, one scene per batch, a
replan every five simulation steps, and ego-path weight 1.0. Both timers
covered the same closed-loop rollout call, excluding model loading,
trajectory export, and post-run scoring. The two runs matched all 169
agent track IDs and starting positions within 2 mm.

| Model | Sampler steps per replan | Network calls across 10 scenes | Total rollout time (s) | Median scene time (s) |
| --- | ---: | ---: | ---: | ---: |
| CTG | 100 | 20,000 | 1,231.924 | 114.510 |
| Flow Matching | 10 | 2,000 | 811.785 | 72.949 |

Across these ten scenes, the ratio of CTG to Flow Matching rollout time
was 1.52, corresponding to 34.1% less time for Flow Matching. Flow
Matching was faster in all ten scenes. These timings are from one pass
per model at weight 1.0.

The local folder `ctg-a10g-timing-2026-11-30` contains the per-scene
timings, summary, and logs for both models.

### 25k checkpoint and closed-loop results

Jiachen resumed the 5k trainval run to 25,000 steps on an A10G. On the same
256 held-out windows, average ADE/FDE (meters) were 1.381/3.432 at 15k,
1.382/3.452 at 20k, and 1.378/3.439 at 25k. Both errors were nearly flat
over this interval.

The 25k EMA policy ran on the same 10 mini scenes at seed 0 with ego-path
weights 1, 2, and 5. Five of these scenes overlap the FM training split.
Across 30 rollouts there were zero ego collisions and zero guided-car near
misses (positive box gap of at most 1 m). Varying the weight changed the
closest guided-car gap by less than 2 cm in nine scenes. In the exception,
`scene-0757`, the gaps were 4.92, 5.52, and 2.01 m at weights 1, 2, and 5.
In `scene-0916` at weight 2, the original CTG sweep reached 0.106 m and
25k FM reached 9.37 m.

The weight-1 comparison below uses the same A10G and the same 10 scenes.
ADE and FDE here measure closed-loop position error against the recordings.
Collision and disk off-road rates cover all vehicles.

| Model | Sampling steps per replan | Rollout time (s) | ADE (m) | FDE (m) | Box collision | Disk off-road |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released CTG (70k) | 100 | 1,231.924 | 3.92 | 10.33 | 4.44% | 1.36% |
| Flow Matching (25k) | 10 | 799.448 | 3.37 | 9.11 | 14.30% | 4.52% |

FM took 35.1% less rollout time at these settings. Its lower position
errors came with higher collision and off-road rates. A speed comparison
at matched quality would require varying the sampling steps for both models.

The local handoff folders are `fm-trainval-resume-25k-2026-11-30`
(checkpoint and training logs), `fm-trainval-checkpoint-comparison-2026-11-30`
(paired validation), and `fm-25k-closed-loop-2026-11-30` (per-scene
scores, aggregated metrics, and rollout trajectories for each weight).

## Paired CTG and Flow Matching training

We trained CTG diffusion and Flow Matching (FM) from scratch on the same
100- and 500-scene training sets from `nusc_trainval-train`. The 100 scenes
were sampled from the 500 with selection seed 723. Each pair used the same
inputs, network architecture, training settings, batch size of 4, and
training seed of 1. Each model trained for 60 minutes on the same AWS A10G,
with checkpoints at 30 and 60 minutes. The training timer excluded dataset
setup and checkpoint writing. This comparison used one training seed.

### Open-loop validation

We evaluated all eight EMA checkpoints on the same 256 windows from 109
`nusc_trainval-val` scenes, with 10 predictions per window and fixed
evaluation seeds. Guidance and stationary masking were disabled for both
models. The average columns average across the 10 predictions. The best
columns report the minimum error across the 10 predictions for each
window. ADE averages displacement error across the prediction horizon,
and FDE measures displacement error at the final timestep.

| Training scenes | Model | Training time (min) | Optimizer steps | Avg. ADE (m) | Avg. FDE (m) | Best-of-10 ADE (m) | Best-of-10 FDE (m) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | CTG | 30 | 11,493 | 1.564 | 3.808 | 0.777 | 1.757 |
| 100 | FM | 30 | 11,334 | 1.413 | 3.490 | 0.715 | 1.708 |
| 100 | CTG | 60 | 22,949 | 1.622 | 4.090 | 0.742 | 1.662 |
| 100 | FM | 60 | 22,672 | 1.370 | 3.425 | 0.715 | 1.782 |
| 500 | CTG | 30 | 11,204 | 1.330 | 3.276 | 0.834 | 1.919 |
| 500 | FM | 30 | 11,166 | 1.406 | 3.507 | 0.756 | 1.823 |
| 500 | CTG | 60 | 22,412 | 1.575 | 3.855 | 0.686 | 1.600 |
| 500 | FM | 60 | 22,311 | 1.378 | 3.456 | 0.747 | 1.784 |

At 60 minutes, FM had lower average ADE and FDE at both dataset sizes.
CTG had lower average errors at the 500-scene, 30-minute checkpoint, and
lower best-of-10 errors at the 500-scene, 60-minute checkpoint. At 60
minutes, moving from 100 to 500 scenes lowered CTG's average errors.
FM's average errors were similar at the two sizes.

### Guided closed-loop validation

All checkpoints ran on the same 10 held-out `nusc_trainval-val` scenes
with seed 0, the IDM ego adapter, stock CTG guidance, and the extra
`ego_path_distance` cost at weight 2.0. Each 10-second rollout used 100
simulation steps and replanned every five steps. CTG used 100 diffusion
steps per replan and FM used 10 Euler steps per replan. We checked scene
order, track IDs, guided car selection, IDM status, and initial positions.

| Training scenes | Model | Training time (min) | Rollout time (s) | ADE (m) | FDE (m) | All-agent box collision | Disk off-road | Closest guided gap (m) | Guided near-miss scenes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | CTG | 30 | 1,359.990 | 4.21 | 10.80 | 8.48% | 6.02% | 1.0639 | 0/9 |
| 100 | FM | 30 | 937.790 | 4.49 | 11.68 | 12.37% | 8.31% | 1.4412 | 0/9 |
| 100 | CTG | 60 | 1,356.812 | 3.93 | 10.10 | 6.89% | 5.77% | 0.9443 | 1/9 |
| 100 | FM | 60 | 933.007 | 4.47 | 11.83 | 12.37% | 9.00% | 1.4446 | 0/9 |
| 500 | CTG | 30 | 1,347.522 | 3.91 | 10.61 | 9.99% | 5.97% | 1.1926 | 0/9 |
| 500 | FM | 30 | 927.191 | 4.37 | 11.49 | 13.56% | 7.83% | 1.4370 | 0/9 |
| 500 | CTG | 60 | 1,352.056 | 4.26 | 11.06 | 9.43% | 6.64% | 0.8265 | 1/9 |
| 500 | FM | 60 | 926.875 | 4.32 | 11.55 | 14.59% | 8.25% | 1.4389 | 0/9 |

Nine scenes had an eligible guided car. A guided near miss means a
positive box gap of at most 1 m between that car and the ego. No such
pair collided in any paired run. Both CTG near misses occurred in
`scene-0563` at 1.3 s. The all-agent collision rate covers every vehicle
in the scene, so it can also reflect collisions between the ego and
another car, or between the guided car and another car. Our goal is to
challenge the ego with the selected car while keeping unintended
collisions elsewhere rare.

At 60 minutes, FM used 31.2% less rollout time on the 100-scene pair and
31.4% less on the 500-scene pair. It had higher box collision and off-road
rates in both pairs. These results cover closed-loop runs with the extra
ego-path cost enabled.

### Sampling-step sweep and runtime crossover

We took the 500-scene, 60-minute FM checkpoint and ran it at 20, 40, 60,
and 80 Euler steps in addition to the original 10-step result. The
checkpoint, 10 scenes, seed, IDM, and guidance stayed fixed. For the 60-
and 80-step runs and a fresh CTG 100-step run, we timed the sampler with
CUDA synchronization at the start and end of each sampling call. Sampler
time includes guidance calculations inside that call. Rollout time also
includes the simulator, observations, and IDM. Both times are totals
across 10 scenes.

| Model | Steps per replan | Network calls | Rollout time (s) | Sampler time (s) | ADE (m) | FDE (m) | All-agent box collision | Disk off-road | Closest guided gap (m) | Guided near-miss scenes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FM | 10 | 2,000 | 926.875 | — | 4.32 | 11.55 | 14.59% | 8.25% | 1.4389 | 0/9 |
| FM | 20 | 4,000 | 1,006.036 | — | 4.29 | 11.45 | 13.48% | 7.77% | 1.4384 | 0/9 |
| FM | 40 | 8,000 | 1,135.986 | — | 4.37 | 11.70 | 14.11% | 7.75% | 1.3022 | 0/9 |
| FM | 60 | 12,000 | 1,260.203 | 388.770 | 4.36 | 11.54 | 13.48% | 7.53% | 1.2666 | 0/9 |
| FM | 80 | 16,000 | 1,395.988 | 517.937 | 4.34 | 11.61 | 13.48% | 7.47% | 1.2509 | 0/9 |
| CTG (timed rerun) | 100 | 20,000 | 1,367.310 | 491.063 | 4.26 | 11.06 | 9.43% | 6.64% | 0.8265 | 1/9 |

The CTG rerun reproduced the earlier per-scene quality metrics. Dedicated
sampler timing was collected for FM 60, FM 80, and CTG 100. At 80 steps,
FM took 5.5% longer to sample and 2.1% longer to run the full rollout
than CTG. Linear interpolation between FM 60 and 80 places both runtime
crossovers at about 76 steps. That value is an estimate.

From 60 to 80 steps, FM's collision rate stayed at 13.48%, and the
off-road rate fell by about 0.06 percentage points. Across all five FM
settings, collision and off-road rates stayed above CTG and there were
zero guided-car near misses or collisions with the ego. We stopped the
sweep at 80 steps after FM exceeded CTG's time with little change in these
quality metrics. The sweep did not establish a speedup at comparable
closed-loop quality.

### Result files

The experiment folders are `ctg-fm-paired-100-2026-12-01` and
`ctg-fm-paired-500-2026-11-30`. Each includes the training scene manifests,
`validation_subset.csv`, and `results/validation_summary.csv` and
`results/rollout_summary.csv`. The 500-scene folder also includes
`sampling-sweep/sampling_summary.csv` for 20 and 40 steps and
`sampling-crossover/sampling_crossover.csv` for the 60-, 80-, and
100-step timing comparison, with per-scene CSVs. The paired checkpoint
files and raw trajectories for the extra FM step counts are on EC2.

# Flow matching mini smoke training

This is the handoff for the first flow-matching training job. It checks that the launcher, the wrapper, and the sampler train on the 10-scene mini split. It is not the comparison against the released CTG checkpoint, and it is not a closed-loop rollout.

Do not download the nuScenes trainval split, camera, or LiDAR. Do not retrain CTG. Do not run the scene editor for this job.

## Where to run it

Run it on the cluster, from the repository root. `CTG_run.md` covers `scripts/setup.sh`, the mini annotations and maps, and the CUDA build of torch 1.11. Use that setup. Do not copy the Mac `.venv` to the cluster.

Do not install `torch==1.11.0+cu113` on the Mac. The Mac environment does not have `l5kit`, so `import tbsim` fails there and this command cannot start. Leave the Mac on the CPU wheel of `torch==1.11`.

## What has to be on the branch first

`scripts/run_fm_train.py` is the launcher. It does not edit `third_party/`. Before the process starts it loads `FlowTrafficModel` from `scripts/flow_wrapper.py`. That class has to accept `algo_config`, `modality_shapes`, and `registered_name`. The sampler it calls is `scripts/flow_matching.py`.

If `scripts/flow_wrapper.py` is not importable, the launcher prints that module name and exits before `train.py` is loaded. Stop there. The training script is not the missing piece.

## What the launcher changes

The registered `trajdata_nusc_diff` config still names `nusc_trainval-train` and `nusc_trainval-val`. The launcher clones that config and overwrites the clone. Do not pass `--dataset_path`. That flag does not select the mini split.

For this smoke run the clone uses:

- train and valid splits: `nusc_mini`
- data directory: `data/nuscenes`
- cache: `data/cache`
- horizon 52, history 30 frames, step time 0.1
- 300 steps, batch size 4, one data worker for training and validation
- rollout off
- algorithm name `flow`

The scene-editor edit in `CTG_run.md` is not part of this command. Run from the repository root so `data/nuscenes` and `data/cache` resolve. The first launch builds the trajdata cache and will spend time on the maps before the first step.

## Command

```bash
python scripts/run_fm_train.py --debug
```

`--debug` turns wandb off. Without it, CTG's trainer expects `WANDB_APIKEY` and will not start. Debug also asks for validation every 5 steps. Rollout stays off, so this job does not enter the simulator.

The run directory is `runs/fm_mini/fm_mini_smoke/`. The config for the first launch is `runs/fm_mini/fm_mini_smoke/run0/config.json`. If that experiment directory already exists, `train.py` waits on stdin before overwriting it. A cluster job will stall there. On a rerun, pass `--remove_exp_dir` so the old directory is removed without a prompt.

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

## Not this run

The trainval training job and the closed-loop comparison are separate commands. They are not in this file yet. Do not download trainval for the smoke job.

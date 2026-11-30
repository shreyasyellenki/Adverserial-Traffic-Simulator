# Flow Matching mini training and closed-loop handoff

Jiachen ran and verified the 300-step Flow Matching training on nuScenes mini. He added `--flow` to the existing guidance runner and used the final mini checkpoint to test the IDM ego, ego-path guidance, and scoring on `scene-0916`.

Use the mini annotations and maps for the runs below. Formal trainval training is a separate job. This file is the handoff for both: the mini command, the trainval settings, the checkpoint interval, and how to resume.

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

The fixed checkpoint for this smoke run is every 300 steps, because `save_every_n_steps` is unset and the interval then follows `num_steps`. It also writes `last.ckpt`. `--debug` does not change that callback.

## Command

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

The interval is `save_every_n_steps` on the settings object. Leave it unset and the interval is `num_steps`. A value that is set has to be shorter than `num_steps`. Files go in that run's `checkpoints/` directory: `iter{step}.ckpt` on the interval, and `last.ckpt` at the end.

`TRAINVAL.save_every_n_steps` is 1000. `TRAINVAL.num_steps` is 5000. 1000 is also longer than the registered validation interval of 500, which CTG requires before it will save the best validation checkpoint. Change the interval by replacing that one field. Do not pass `--debug` on the trainval job. Debug rewrites the config save interval to 10 and does not write the terminal log. `TRAINVAL` already turns wandb off.

Resume from a checkpoint file:

```bash
python -m scripts.run_fm_train --resume path/to/checkpoints/last.ckpt
```

`--resume` belongs to the launcher. It is removed before CTG parses arguments, and Lightning receives the file as `ckpt_path` on `Trainer.fit`. A path on the command line wins over `resume_from` on the settings object. A missing file or a directory stops the launch before training starts. Omit `--resume` to start a new run.

The command above still uses the mini settings. `TRAINVAL` is a separate settings object in `scripts/run_fm_train.py`. Resuming a trainval checkpoint with the mini command would train on `nusc_mini` for 300 steps. Use the trainval launch command, with the same `--resume`, when that command is added below.

## Next AWS run

`TRAINVAL` trains on `nusc_trainval-train` and validates on `nusc_trainval-val`. The data directory is `data/nuscenes-trainval`. The step cap is `TRAINVAL.num_steps`, currently 5000, which is under the released checkpoint's 70,000 iterations. Change that one field when the group picks a different limit. The checkpoint interval and `--resume` are in the section above. The command that launches `TRAINVAL` instead of the mini settings still needs to be added here. Once that command and the limit are settled, Jiachen can run training on AWS. With that checkpoint, check the guidance scale on a small set of scenes before running the full comparison.

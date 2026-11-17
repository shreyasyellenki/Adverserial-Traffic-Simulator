# CTG replication run

This is the handoff for the GPU rollout. Shreyas is writing the scoring script on the real mini scenes in parallel. This run does not wait on that script, and the script does not wait on this run.

Do not download the nuScenes trainval split, camera, or LiDAR. Do not retrain CTG. The replication is one inference rollout of the released checkpoint.

## What is already in the repo

`bash scripts/setup.sh` from the repo root rebuilds the local pieces that are not committed:

- `.venv`, Python 3.9, with CTG's pinned dependencies
- `third_party/CTG` at `f916c008c3ecf2360bfa050639606eaab7c207f5`
- `third_party/trajdata` (the AIasd fork, not the PyPI package) at `79ea54ce36d8b2b09b4bb4b43579ef2520352158`
- `third_party/Pplan` at `c3d172917f337531209149546670503fa8ed1d3c`
- `data/nuscenes/`, the mini annotations (`v1.0-mini`), the v1.3 map expansion under `maps/`, and the four hash-named map masks the devkit opens

`data/`, `third_party/`, `checkpoints/`, and `nusc_results/` are gitignored. Cloning the repo does not install CTG. `import tbsim` fails until setup has been run.

On the Mac, `scripts/load_one_scene.py` already loaded one mini agent (scene-0553, a moving bicycle, two seconds of world-frame history, and a lane id). That check is CPU-only. The Mac environment installed the CPU wheel of `torch==1.11`. Do not copy that `.venv` to the cluster, and do not install `torch==1.11.0+cu113` on the Mac.

## What this run is

Run the released CTG checkpoint, not CTG++, and record the numbers their parser prints.

- Checkpoint file: `iter70000.ckpt`
- Eval class: `Diffuser`
- Registered name: `trajdata_nusc_diff`
- Download: https://drive.google.com/drive/folders/17oYCNGTzBPWjKqvvA8JO67WswyI0j5vw

Put the checkpoint under `checkpoints/` and pass that directory as `--policy_ckpt_dir`. The file is about the CTG original model. CTG++ is a different checkpoint (`iter50000.ckpt`, eval class `SceneDiffuser`) and is not this run.

Their README says this checkpoint predicts 52 steps rather than the paper's 20. Use the checkpoint as released and write that gap down next to the numbers. Retrain only if the rollout cannot be made to run.

Their stock eval config in `third_party/CTG/tbsim/configs/scene_edit_config.py` evaluates 100 scenes from `nusc_trainval-val`. That is the paper's split, and this project is not using it. Point the same checkpoint at the 10 mini scenes. The number you bring back is this checkpoint on mini, not a claim that it matches the paper's val-set table.

## What to change before launching

`scripts/setup.sh` is safe to run on the cluster for the clones, the dependency pins, and the mini download. After it finishes, check `torch.cuda.is_available()`. The script installs `torch==1.11`, which is a CPU wheel on the Mac. On the cluster it needs to be a CUDA build of torch 1.11. CTG documents `torch==1.11.0+cu113` with `torchvision==0.12.0+cu113`. Use that if the CPU wheel was what got installed. Confirm CUDA is actually visible before submitting the job. STLCG and the OpenAI packages in the CTG README are not needed for this rollout.

Then edit the nuScenes block in `third_party/CTG/tbsim/configs/scene_edit_config.py` (the `if 'nusc' in registered_name` branch inside `SceneEditingConfig`). A JSON config passed on the command line cannot delete the trainval entry, because CTG merges nested dicts and then tries to open every dataset directory. Replace that block's dataset settings with:

```python
self.trajdata.trajdata_source_test = ["nusc_mini"]
self.trajdata.trajdata_cache_location = "data/cache"
self.trajdata.trajdata_data_dirs = {
    "nusc_mini": "data/nuscenes",
}
self.trajdata.num_scenes_to_evaluate = 10
self.trajdata.eval_scenes = np.arange(10).tolist()
```

Leave `future_sec` at 5.2 and `history_sec` at 3.0. Those match the released checkpoint. Leave `apply_guidance` at its default, `True`. Run the commands from the repository root so `data/nuscenes` and `data/cache` resolve.

## Commands

```bash
python third_party/CTG/scripts/scene_editor.py \
  --results_root_dir nusc_results/ \
  --num_scenes_per_batch 1 \
  --env trajdata \
  --policy_ckpt_dir checkpoints \
  --policy_ckpt_key iter70000.ckpt \
  --eval_class Diffuser \
  --editing_source config heuristic \
  --registered_name trajdata_nusc_diff
```

`--render` is optional and not needed for the numbers. The first launch builds the trajdata cache under `data/cache` and will spend time on the maps before sampling starts.

Then parse the rollout. Run this from `third_party/CTG`, because the script loads ground-truth histograms from `gt_files/` relative to the current directory:

```bash
cd third_party/CTG
python scripts/parse_scene_edit_results.py \
  --results_dir ../../nusc_results/scene_edit_eval \
  --estimate_dist
```

If the results directory name differs, use the directory that contains `config.json` and `data.hdf5`.

Bring back:

- `results_agg.csv` and the per-scene csv written under that run's `eval_out/`
- `config.json` and `data.hdf5`
- wall time, GPU type, and `torch.__version__` plus whether CUDA was available

The failure, collision, off-road, and coverage columns are the rule-satisfaction side of this checkpoint. `mean_real_dev` is their Wasserstein-style realism score, but `--estimate_dist` compares against the histograms shipped in `gt_files/trajdata_nusc_new/`, which were computed on their trainval eval, not on mini. Keep the number, and label it that way.

## Scoring script

Shreyas is writing the scoring script now. It is not in the repo yet. It is the metric this project will use to compare models, separate from `parse_scene_edit_results.py`.

It is being checked first on the real mini scenes. The same functions will be run on `data.hdf5` once this rollout exists. Please keep that file.

The script contains:

- Wasserstein distance on speed, acceleration, jerk, and yaw, computed between sets of trajectories
- off-road and wrong-way, using the lane and drivable-area map
- collisions between agents in the scene

Ego collision, near-miss, and minimum time-to-collision are not in this version. Those wait on the IDM ego, which is separate from both this rollout and the current script.

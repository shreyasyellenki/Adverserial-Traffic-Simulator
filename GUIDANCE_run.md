# CTG rollout with the IDM ego and one guidance cost

This is the handoff for the adversarial-guidance run. It is the same closed-loop IDM rollout as `IDM_run.md`, plus one cost: the minimum distance from one moving vehicle to the path the IDM ego will drive. CTG minimizes that cost at each denoising step.

Compare this run with `nusc_results/idm_scene_edit_eval`. That directory is the control. Leave it in place, and leave `nusc_results/scene_edit_eval` in place. Same checkpoint, same 10 mini scenes, same window, same IDM ego.

Do not download the nuScenes trainval split, camera, or LiDAR. Do not retrain CTG. Do not set `EGO_PATH_COST_WEIGHT`. This run uses weight 1.

## What is already in the repo

`CTG_run.md` covers the cluster environment: `scripts/setup.sh`, the CUDA build of torch 1.11, and the checkpoint. Use that setup. Do not copy the Mac `.venv` to the cluster.

`scripts/run_ctg_guidance.py` launches the run. It installs the IDM ego adapter from `scripts/run_ctg_idm.py`, then registers `scripts/ego_path_cost.py` under the name `ego_path_distance`. Nothing under `third_party/` is edited.

On each scene the cost:

- builds the ego's logged path in world coordinates at the start of the rollout, and extends it straight past the last logged pose, the same path `IDMEgo` follows
- holds that path fixed for the rest of the rollout, so the diffuser's own ego sample is not the target
- guides the nearest other vehicle whose first logged future step is faster than 0.5 m/s
- leaves a stopped vehicle on the diffuser, because the stationary mask zeros that output

The IDM adapter still replaces the ego after the diffuser returns. A logged ego that stays under 0.5 m/s is left on the diffuser action, which is what happened for scene-0553 in the control run. The stock guidance from the scene config stays on. This cost is added beside it.

## What to change before launching

The dataset block is the same edit as the baseline and the IDM run. In `third_party/CTG/tbsim/configs/scene_edit_config.py`, in the `if 'nusc' in registered_name` branch of `SceneEditingConfig`, the dataset settings should be:

```python
self.trajdata.trajdata_source_test = ["nusc_mini"]
self.trajdata.trajdata_cache_location = "data/cache"
self.trajdata.trajdata_data_dirs = {
    "nusc_mini": "data/nuscenes",
}
self.trajdata.num_scenes_to_evaluate = 10
self.trajdata.eval_scenes = np.arange(10).tolist()
```

Leave `future_sec` at 5.2, `history_sec` at 3.0, and `apply_guidance` at `True`.

`third_party/CTG/tbsim/configs/algo_config.py` should have `disable_control_on_stationary = 'current_speed'` and `moving_speed_th = 5e-1`. If the cluster copy still says `any_speed`, put it back before this launch.

Run from the repository root so `data/nuscenes` and `data/cache` resolve.

## Command

```bash
python scripts/run_ctg_guidance.py \
  --results_root_dir nusc_results/ \
  --prefix guide_ \
  --num_scenes_per_batch 1 \
  --env trajdata \
  --policy_ckpt_dir checkpoints \
  --policy_ckpt_key iter70000.ckpt \
  --eval_class Diffuser \
  --editing_source config heuristic \
  --registered_name trajdata_nusc_diff
```

The first log line from our script is `IDM ego adapter is on. ego_path_distance weight is 1.000.` Each scene then prints `ego path cost: scene <index> guides <agent> toward the ego path`, or `has no moving vehicle, cost not applied`. The IDM lines still print too: `ego follows its logged path` or `left on the diffuser action`. `--render` is optional and not needed for the numbers.

Results go to `nusc_results/guide_scene_edit_eval`. The `guide_` prefix is what keeps this run from overwriting the IDM control.

Then parse, from `third_party/CTG` so `gt_files/` resolves:

```bash
cd third_party/CTG
python scripts/parse_scene_edit_results.py \
  --results_dir ../../nusc_results/guide_scene_edit_eval \
  --estimate_dist
```

## What to bring back

- `results_agg.csv` and the per-scene csv under `nusc_results/guide_scene_edit_eval/eval_out/`
- `config.json` and `data.hdf5` from `nusc_results/guide_scene_edit_eval`
- the cost log line for every scene, including the agent name, the weight, and the starting distance
- the IDM adapter log line for every scene
- wall time, GPU type, and `torch.__version__`

`mean_real_dev` still compares against the trainval histograms in `gt_files/`. The failure, collision, and off-road columns are the ones to put next to the IDM control: 1.11% collisions and 1.50% disk off-road, with zero ego collisions and zero near-miss scenes. Label this table as CTG with an IDM ego and the ego-path cost.

`scripts/score_scenes.py` does not read `data.hdf5` yet. Keep the file so ego collision, near-miss, and minimum time-to-collision can be scored from this rollout and the control together.

## Midway results

See [Jiachen's midway contribution](JIACHEN_MIDWAY_CONTRIBUTION.md) for the baseline, IDM control, and guidance results.

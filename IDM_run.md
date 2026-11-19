# CTG rollout with the IDM ego

This is the handoff for the closed-loop run. The released CTG checkpoint still samples the scene. `scripts/run_ctg_idm.py` replaces the ego action with `IDMEgo.step` after the diffuser returns, and leaves every other agent on the diffuser sample.

Keep the original baseline in `nusc_results/scene_edit_eval`. This run writes a separate directory and is the comparison against that baseline. Same checkpoint, same 10 mini scenes, same window.

Do not download the nuScenes trainval split, camera, or LiDAR. Do not retrain CTG.

## What is already in the repo

`CTG_run.md` covers the cluster environment: `scripts/setup.sh`, the CUDA build of torch 1.11, and the checkpoint. Use that setup. Do not copy the Mac `.venv` to the cluster.

The ego controller is `scripts/idm_ego.py`. The connection to CTG is `scripts/idm_ctg_adapter.py`. It does not edit anything under `third_party/`. The launcher patches CTG's rollout loop before `scene_editor.py` imports it.

On each chunk the environment executes, the adapter:

- finds the agent named `ego`
- on the first chunk, builds the reference path from that ego's logged future in world coordinates, for the length of the rollout, and extends it straight past the last logged pose
- steps `IDMEgo` once per executed step (`n_step_action`, 5 steps of `desired_dt`)
- writes those waypoints in the chunk-start local frame CTG applies
- keeps the driver, including its speed and arc length, for the next chunk

The other agents, including vehicles held by the stationary mask, stay on the diffuser output. The ego is overwritten after that mask is applied, so a logged ego that is under 0.5 m/s at the first future step is still driven by IDM when its logged path later moves.

A logged ego whose current speed, recent history, and logged future all stay under 0.5 m/s is left on the diffuser action. The log line says so. That is the same parked rule as the IDM replay.

IDM has no traffic lights. A logged ego that waits and then drives pulls away as soon as the rollout starts.

## What to change before launching

The dataset block is the same edit as the baseline. In `third_party/CTG/tbsim/configs/scene_edit_config.py`, in the `if 'nusc' in registered_name` branch of `SceneEditingConfig`, replace the dataset settings with:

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

`third_party/CTG/tbsim/configs/algo_config.py` should have `disable_control_on_stationary = 'current_speed'` and `moving_speed_th = 5e-1`. That is the file default and the setting of the baseline you already reported. If the cluster copy still says `any_speed` from the diagnostic rerun, put it back before this launch.

Run from the repository root so `data/nuscenes` and `data/cache` resolve.

## Command

```bash
python scripts/run_ctg_idm.py \
  --results_root_dir nusc_results/ \
  --prefix idm_ \
  --num_scenes_per_batch 1 \
  --env trajdata \
  --policy_ckpt_dir checkpoints \
  --policy_ckpt_key iter70000.ckpt \
  --eval_class Diffuser \
  --editing_source config heuristic \
  --registered_name trajdata_nusc_diff
```

The first log line from our script is `IDM ego adapter is on.` Each scene then prints either `ego follows its logged path` or `left on the diffuser action`. `--render` is optional and not needed for the numbers.

Results go to `nusc_results/idm_scene_edit_eval`. That prefix is what keeps this run from overwriting `nusc_results/scene_edit_eval`.

Then parse, from `third_party/CTG` so `gt_files/` resolves:

```bash
cd third_party/CTG
python scripts/parse_scene_edit_results.py \
  --results_dir ../../nusc_results/idm_scene_edit_eval \
  --estimate_dist
```

## What to bring back

- `results_agg.csv` and the per-scene csv under `nusc_results/idm_scene_edit_eval/eval_out/`
- `config.json` and `data.hdf5` from `nusc_results/idm_scene_edit_eval`
- the adapter log lines, one per scene, so we can see which egos were replaced
- wall time, GPU type, and `torch.__version__`

`mean_real_dev` still compares against the trainval histograms in `gt_files/`, the same caveat as the baseline. The failure, collision, and off-road columns are the ones to put next to the original 1.11% collision and 1.23% disk off-road numbers. Label this table as CTG with an IDM ego, and leave the original table as the unmodified checkpoint.

`scripts/score_scenes.py` does not read `data.hdf5` yet. Keep the file so the ego collision, near-miss, and minimum time-to-collision can be scored from this rollout next.

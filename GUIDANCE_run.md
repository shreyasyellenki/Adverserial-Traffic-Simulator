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

## AWS run results (2026-11-20)

The rollout completed all 10 nuScenes mini scenes at 10 Hz, with 100 steps per scene and replanning every 5 steps. It used seed 0, the released `iter70000.ckpt` checkpoint, and the original `current_speed` stationary policy at 0.5 m/s. The checkpoint, scene starts, evaluation settings, and IDM controller matched the control. The stock guidance stayed enabled, and `ego_path_distance` ran at weight 1.0 for one selected vehicle per scene. IDM controlled the ego in 9 scenes. CTG retained the parked ego in `scene-0553`, where the cost still guided another vehicle.

The rollout took **32 min 22 s** on a Tesla T4 with PyTorch `1.11.0+cu113`. The project commit was `fef0e44`.

| Metric | CTG + IDM control | CTG + IDM + ego-path cost |
| --- | ---: | ---: |
| CTG failure rate | 1.11% | 10.35% |
| CTG box collision rate | 1.11% | 9.76% |
| CTG center-based off-road rate | 0.0000% | 0.0059% |
| CTG disk-based off-road rate | 1.50% | 1.38% |
| CTG realism deviation (`mean_real_dev`) | 0.04252 | 0.06028 |
| Ego collision scenes | 0/10 | 0/10 |
| Ego near-miss scenes | 0/10 | 0/10 |
| Minimum ego TTC (s) | 0.129436 | 0.129441 |

CTG's box collision rate covers all simulated agents. The guided run reported box collisions in `scene-0553`, `scene-0757`, and `scene-0796`. The ego scorer used the saved oriented boxes at 10 Hz. A near miss is a positive gap of 1 m or less. Both runs had their minimum TTC in `scene-0103`. The realism deviation uses CTG's bundled trainval histograms, and a higher value means more deviation.

The guided vehicle came closer to the ego in 5 of 10 scenes. In `scene-0757`, its minimum box gap dropped from 5.45 m to 1.34 m. This setting increased overall box collisions and moved some targets closer, while the ego collision and near-miss counts stayed at zero. The cost minimizes spatial distance to a fixed path and does not require the target and ego to reach the same point at the same time. It constructs that path from up to 5.2 s of logged positions and extends it straight. The IDM controller requests the logged future over the full 10 s rollout window.

The local results folder is `ctg-guidance-2026-11-20/`. It contains the CTG CSVs, HDF5, and config under `guide_scene_edit_eval/`, the per-scene guidance and IDM logs, and `run_metadata.txt`. The paired results are in `idm_control_comparison.csv`, `ego_criticality_10hz.csv`, and `guided_vehicle_by_scene.csv`.

## Guidance weight sweep (2026-11-20)

The existing 1.0 run is the reference. The 2.0 and 5.0 runs changed only `EGO_PATH_COST_WEIGHT`. Both used the Tesla T4, the same checkpoint and stock guidance, seed 0, and the same 10 scene starts in the same order. The logs confirmed the same guided vehicle in every scene and the same IDM controller assignment.

| Metric | Weight 1.0 | Weight 2.0 | Weight 5.0 |
| --- | ---: | ---: | ---: |
| CTG box collision rate, all agents | 9.76% | 8.70% | 7.54% |
| Scenes with any CTG box collision | 3/10 | 4/10 | 3/10 |
| CTG failure rate | 10.35% | 10.96% | 9.79% |
| CTG disk-based off-road rate | 1.38% | 1.54% | 1.71% |
| CTG realism deviation (`mean_real_dev`) | 0.06028 | 0.06776 | 0.05147 |
| Ego collision scenes | 0/10 | 0/10 | 0/10 |
| Ego near-miss scenes | 0/10 | 1/10 | 0/10 |
| Minimum ego TTC (s) | 0.129441 | 0.129441 | 0.129441 |
| Smallest guided-vehicle to ego box gap (m) | 1.344 | 0.106 | 1.901 |
| Rollout wall time | 32 min 22 s | 33 min 45 s | 33 min 53 s |

At weight 2.0, the guided vehicle passed within **0.106 m** of the IDM ego at **8.4 s** in `scene-0916`. The gap was positive, so this counts as a near miss under the 1 m threshold. All three minimum ego TTC values came from `scene-0103`. The sweep demonstrated a near miss at weight 2.0 and zero observed ego collisions across all three weights. Weight 5.0 did not reproduce the near miss. These results cover one seed on the mini split.

The new raw artifacts and logs are in the local `ctg-guidance-sweep-2026-11-20/` folder, under `w2/` and `w5/`. `weight_comparison.csv` and `per_scene_comparison.csv` contain the paired scores. The 1.0 reference remains in `ctg-guidance-2026-11-20/`.

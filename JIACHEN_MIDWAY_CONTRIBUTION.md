# Jiachen Ye — Midway Contribution

I set up and ran the AWS experiments for the released CTG baseline, the closed-loop IDM ego control, and the added ego-path guidance. I evaluated the rollouts, investigated the stationary-vehicle behavior, and prepared the comparison tables and trajectory files for the report.

## Runs and findings

- **CTG baseline.** Ran the released `iter70000.ckpt` checkpoint on all 10 nuScenes mini scenes using seed 0. Matched 169 vehicle tracks to the recorded trajectories at 2 Hz. The generated tracks had a lower 95th-percentile absolute jerk (2.79 vs. 6.86 m/s³) and a higher wrong-way rate (2.61% vs. 1.49% among the scored background vehicles).
- **Stationary-vehicle diagnostic.** Reran `scene-0103`, `scene-0553`, and `scene-1100` with `any_speed` at the same 0.5 m/s cutoff. Four vehicles moved more than 10 m in the recordings and stayed still under `current_speed`. With `any_speed`, all four were released from the stationary mask, and none went more than about 0.10 m from its start. The `scene-0103` vehicle traveled 37.3 m in the recording. I used the original stationary setting for the controlled experiments.
- **Closed-loop IDM control.** Ran the same 10 scenes with the team's IDM adapter. IDM controlled the ego in nine scenes. CTG retained the parked ego in `scene-0553`. The IDM control had zero ego collisions and zero near misses.
- **Adversarial guidance.** Ran the team's `ego_path_distance` term at weights 1.0, 2.0, and 5.0. All three used the same 10 scene starts in the same order, seed 0, the same target vehicle per scene, the same checkpoint, and a Tesla T4 with PyTorch `1.11.0+cu113`. The stock CTG guidance stayed enabled.

## Results for the report

| Rollout | CTG failure rate | CTG box collision rate, all agents | Disk off-road | CTG realism deviation | Ego collision scenes | Ego near-miss scenes | Minimum ego TTC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original CTG | 1.11% | 1.11% | 1.23% | 0.04944 | 0/10 | 1/10 | 0.132488 s |
| CTG + IDM control | 1.11% | 1.11% | 1.50% | 0.04252 | 0/10 | 0/10 | 0.129436 s |
| CTG + IDM + guidance 1.0 | 10.35% | 9.76% | 1.38% | 0.06028 | 0/10 | 0/10 | 0.129441 s |
| CTG + IDM + guidance 2.0 | 10.96% | 8.70% | 1.54% | 0.06776 | 0/10 | 1/10 | 0.129441 s |
| CTG + IDM + guidance 5.0 | 9.79% | 7.54% | 1.71% | 0.05147 | 0/10 | 0/10 | 0.129441 s |

The ego scores use the saved 10 Hz trajectories. A near miss is a positive gap of 1 m or less between the oriented vehicle boxes. The all-agent CTG box collision rate averages the share of agents that collided at least once within each scene. CTG's realism deviation is computed against its bundled trainval histograms, with lower values indicating less deviation.

At weight 2.0, the guided vehicle passed **0.106 m** from the IDM ego at **8.4 s** in `scene-0916`. The same pair's minimum gap at weight 1.0 was 2.00 m. The sweep produced one guided ego near miss and zero ego collisions. The cost pulls a vehicle toward a fixed spatial path without requiring it to arrive at the same time as the ego. These results cover one seed on the mini split.

## Files

- The Drive package `ctg-guidance-sweep-2026-11-20-for-drive` contains `weight_comparison.csv`, `per_scene_comparison.csv`, and the HDF5 trajectories, configurations, scores, and key logs for all three weights.
- See [CTG_run.md](CTG_run.md), [IDM_run.md](IDM_run.md), and [GUIDANCE_run.md](GUIDANCE_run.md) for the run instructions.

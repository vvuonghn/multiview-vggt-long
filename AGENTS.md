# RRE improvement protocol

This repository uses the following fixed experiment order. Do not evaluate on
NuScenes until the Waymo gate has completed.

## Dataset and baseline

- Waymo development sequence: `3461811179177118163`.
- Ground truth: `data/waymo/3461811179177118163`.
- Frozen reconstruction source: the newest complete Waymo run containing raw
  chunk predictions. Reuse those predictions for pose-only ablations so every
  method sees exactly the same VGGT output.
- Experiment root: `exps/waymo-multiview/improve-rre/`.
- Every valid method must write `eval_metrics.json` containing ATE, RTE, RRE,
  accuracy, completeness, and Chamfer metrics.

## Required order

1. `baseline`: reproduce the current exported Sim3 + rig-aware result.
2. `best-rotation-checkpoint`: select the rotation stage using its own
   objective rather than total loss.
3. `body-pose-export`: materialize optimized per-timestamp body poses instead
   of discarding them when camera poses are written.
4. `overlap-so3-fusion`: robustly fuse duplicate poses in chunk overlaps.
5. `multicam-rotation-consensus`: construct temporal rotation measurements
   independently for each camera, transform them to the body frame, reject
   angular outliers, and optimize a global SO(3) pose graph.
6. `adaptive-rotation-prior`: apply a robust second-order rotation prior only
   where multi-camera consensus is weak.
7. Test combinations made only from individually successful changes.

## Selection rule

- Primary metric: lowest `trajectory.RRE_RMSE`.
- A candidate is rejected if ATE, RTE, or Chamfer is more than 10% worse than
  baseline.
- If RRE differs by at most 0.01 degrees, choose lower Chamfer, then lower ATE.
- Never use Waymo `cam2world` poses or lidar to tune, initialize, or optimize a
  prediction. They are evaluation-only.
- Record failures rather than silently omitting them.

## NuScenes gate

After selecting exactly one Waymo winner, run only that method and the frozen
baseline on the existing NuScenes evaluation set. Report both per-scene and
mean metrics. If the winner regresses mean NuScenes RRE by more than 10%, keep
the change dataset-specific and do not make it the shared default.

## Current result

Completed on 2026-09-05 using the frozen outputs from
`exps/waymo-multiview/2026-09-05-14-43-58` and
`exps/nuscenes-multiview/2026-09-05-15-22-01`.

Winner: `visual-consensus-0.50`, implemented by
`scripts/refine_multicam_rotation.py`. It uses SIFT/MAGSAC relative rotations
from every synchronized camera, converts them into the inferred body frame,
robustly rejects angular outliers, and applies a confidence-weighted correction
to the VGGT FRONT rotation increments. It never reads evaluation poses.

### Waymo development ablation (`3461811179177118163`)

| Method | ATE | RTE | RRE | Status |
|---|---:|---:|---:|---|
| baseline | 1.82149 | 0.79154 | 0.24174 | reference |
| body-pose-export | 1.82149 | 0.79154 | 0.24174 | no gain |
| multicam-rotation-consensus | 1.82149 | 0.79154 | 0.24163 | negligible gain |
| adaptive-rotation-prior | 1.82149 | 0.79154 | 0.24163 | negligible gain |
| visual-consensus-0.10 | 1.82149 | 0.79406 | 0.22323 | pass |
| visual-consensus-0.25 | 1.82149 | 0.79895 | 0.20306 | pass |
| visual-consensus-0.50 | 1.82149 | 0.80996 | 0.19599 | winner |

Full point-cloud evaluation for the winner: accuracy `0.79516`, completeness
`1.17002`, Chamfer `0.98259`; baseline Chamfer was `1.02909`. Outputs are in
`exps/waymo-multiview/improve-rre/`.

Across all seven Waymo sequences, mean RRE changed from `0.15099` to `0.12350`
(`-18.21%`), mean RTE changed by `+1.78%`, and ATE was unchanged. RRE improved
on 7/7 sequences.

### NuScenes gate

The same frozen strength (`0.50`) was tested without retuning. Across seven
NuScenes scenes, mean RRE changed from `0.20948` to `0.16838` (`-19.62%`), mean
RTE changed by `+1.61%`, and ATE was unchanged. RRE improved on 7/7 scenes.
Outputs are in `exps/nuscenes-multiview/improve-rre/visual-consensus/`.

The overlap-fusion experiment requires raw duplicate chunk poses, which the
existing runs removed via `delete_temp_files: true`; it was therefore not used
to select the winner. Rotation-checkpoint selection cannot be reproduced from
saved loss scalars because optimizer states were not retained. Both remain
lower-priority full-reconstruction experiments; neither affects the evidence
for the selected winner.

### Pose-consistent geometry re-fusion follow-up

A fresh run retaining raw point maps was completed at
`exps/waymo-multiview/improve-rre/refusion-run/3461811179177118163`.
`scripts/refuse_pointcloud_with_refined_poses.py` transforms every per-camera,
per-timestamp point map from its original local camera pose into the refined
visual-consensus pose before applying the original confidence filtering and
merging chunks. No GT data is read during re-fusion.

| Variant | ATE | RTE | RRE | Acc | Comp | Chamfer |
|---|---:|---:|---:|---:|---:|---:|
| fresh baseline | 1.82149 | 0.79154 | 0.24163 | 0.86662 | 1.19155 | 1.02909 |
| visual pose only | 1.82149 | 0.80996 | 0.19599 | 0.79516 | 1.17002 | 0.98259 |
| visual pose + re-fusion | 1.82149 | 0.80996 | 0.19599 | 0.72250 | 1.03629 | 0.87940 |

Relative to the fresh baseline, pose + re-fusion reduces RRE by `18.89%`,
accuracy error by `16.63%`, completeness error by `13.03%`, and Chamfer by
`14.55%`; RTE increases by `2.33%` and ATE is unchanged. Relative to pose-only,
re-fusion reduces Chamfer by a further `10.50%`. This is now the preferred
Waymo output when raw point maps are available.

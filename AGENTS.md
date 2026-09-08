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

### Integrated visual-factor follow-up (2026-09-06)

The frame-to-frame visual refinement was integrated into the rig-aware joint
optimizer as robust body-frame SO(3) factors. SIFT/MAGSAC measurements are
formed independently for every camera, fused with inlier-weighted robust SO(3)
averaging, and added at temporal offsets 1, 2, 4, and 8. The optimizer first
updates body rotations, then translations, then performs a constrained joint
stage. Camera extrinsics remain frozen. No evaluation pose or lidar is read by
the estimator.

Waymo development ablation:

| Method | ATE | RTE | RRE | Acc | Comp | Chamfer |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1.82149 | 0.79154 | 0.24163 | 0.86662 | 1.19155 | 1.02909 |
| joint visual, rotation only | 1.82149 | 0.79451 | 0.14278 | 0.89045 | 1.23137 | 1.06091 |
| joint visual, fixed rotation | 1.72520 | 0.69354 | 0.14275 | 0.88891 | 1.24067 | 1.06479 |
| joint visual, constrained | 1.60850 | 0.68721 | 0.09803 | 0.84516 | 1.19117 | 1.01817 |
| joint visual, multiscale | 1.56980 | 0.68707 | 0.08103 | 0.84558 | 1.18846 | 1.01702 |

`joint-visual-multiscale` is the new winner. Across all seven Waymo sequences,
mean ATE changed from `0.62267` to `0.56965` (`-8.52%`), RTE from `0.27390`
to `0.25649` (`-6.36%`), RRE from `0.15099` to `0.08549` (`-43.38%`), and
Chamfer from `0.54820` to `0.54624` (`-0.36%`). RRE improved on 7/7 sequences
and every sequence passed the 10% regression rule. Outputs are in
`exps/waymo-multiview/improve-rre/joint-visual-multiscale/`.

The unchanged winner configuration passed the NuScenes gate. Across seven
scenes, mean ATE changed from `0.85568` to `0.83412` (`-2.52%`), RTE from
`0.32422` to `0.31364` (`-3.26%`), RRE from `0.20948` to `0.14736`
(`-29.66%`), and Chamfer from `0.89665` to `0.87872` (`-2.00%`). RRE improved
on 7/7 scenes, so this method is eligible to be the shared default. Outputs are
in `exps/nuscenes-multiview/improve-rre/joint-visual-multiscale/`.

### Dataset-specific hyperparameter search (2026-09-07)

Waymo was tuned first on development sequence `3461811179177118163`. The
search varied `lambda_visual_rotation` (`1.5`, `3`, `5`, `8`),
`sigma_visual_rotation` (`0.005`, `0.0075`, `0.010`, `0.015`, `0.025`,
`0.040`), and temporal deltas (`[1,2,4]`, `[1,2,4,8]`,
`[1,2,4,8,12]`). The strongest development candidate used lambda `8` and
sigma `0.010` (ATE `1.49343`, RTE `0.69225`, RRE `0.05066`, Chamfer
`1.01043`). On all seven Waymo sequences it overfit: mean RRE was `0.09011`,
worse than `0.08549` for lambda `3`, sigma `0.025`. It was rejected. The
dataset-wide Waymo winner therefore remains lambda `3`, sigma `0.025`, deltas
`[1,2,4,8]`, and `min_inliers=10`.

Only after the Waymo gate completed, NuScenes was tuned on scenes `scene-0003`
and `scene-0012`. The search varied lambda (`1.5`, `3`, `5`), sigma (`0.015`,
`0.025`, `0.040`), temporal deltas (`[1,2,4]`, `[1,2,4,8]`,
`[1,2,4,8,12]`), their strongest combination, and minimum inlier support.
With all RRE results within the `0.01` tie band, `min_inliers=20` won the
tuning-set Chamfer tie-break. Frozen evaluation over all seven scenes yielded
ATE `0.83458`, RTE `0.31359`, RRE `0.14756`, and Chamfer `0.87870`. The shared
`min_inliers=10` configuration yielded ATE `0.83412`, RTE `0.31364`, RRE
`0.14736`, and Chamfer `0.87872`. Per the stated tie-break, the NuScenes-specific
winner is `min_inliers=20`, but the gain is negligible and should not be
described as a material improvement.

All tuning outputs, including rejected candidates, are retained under
`exps/waymo-multiview/improve-rre/tuning-joint-visual/` and
`exps/nuscenes-multiview/improve-rre/tuning-joint-visual/`.

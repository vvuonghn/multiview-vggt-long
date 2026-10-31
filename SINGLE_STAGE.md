# Single-stage Sim(3) + rig experiment

Branch: `experiment/single-stage-sim3-rig`. Baseline branch `final` is unchanged.

This path runs one joint optimizer over chunk log-scales, chunk rotations and
translations, body trajectory and self-estimated rig extrinsics. Inputs are
**raw, unaligned** 3D foundation-model chunk predictions.

Adjacent overlap pointmaps supply **closed-form, non-iterative** Sim(3) seeds
for numerical stability. They are initialization only, not a separate
optimization stage. Camera extrinsics are inferred from predicted relative
camera poses and further refined in the same joint solver. No GT calibration
or LiDAR is used for estimation. Global metric scale remains unobservable.

Legacy sequential pairwise IRLS alignment and the separate loop-Sim3 optimizer
are skipped. Loop closure is DISABLED in these experimental configs; do not
claim loop support until raw loop measurements are integrated into the joint
objective. The old baseline remains available on `final`.

## Run

```bash
git fetch origin
git switch experiment/single-stage-sim3-rig
python -m unittest discover -s tests -p 'test_single_stage_seed.py'

CONFIG=configs/single-stage-waymo.yaml \
  bash run_single.sh waymo 3461811179177118163 VGGT

CONFIG=configs/single-stage-nuscenes.yaml \
  bash run_single.sh nuscenes scene-0012 VGGT
```

Keep the original results as the frozen baseline. Compare trajectory ATE,
RTE, RRE, accuracy, completeness, Chamfer, extrinsics, and chunk scales.
No accuracy gains are claimed without actual benchmark evaluation.

## Implementation
- `vggt-long-multiview.py`: new early branch bypasses legacy Sim(3) and loop
  optimizers and exports optimized aligned pointmaps/poses.
- `rig_aware/data.py`: closed-form pairwise seeds from raw overlap pairs;
  all model residuals still use raw chunk observations.
- `rig_aware/optimizer.py`: refuses sequential Sim(3) as input in this mode.
- `configs/single-stage-*.yaml`: independent settings, global joint phase,
  chunk scales and extrinsics trainable, legacy loop detection off.

This is an **experimental** implementation. Run on the Waymo development
scene first, then follow the repository's NuScenes gate.

# Image-only frontend

The frontend has one artifact flow:

```text
image_2 -> motion.py -> motion.csv
                         |-> chunking.py -> chunk_plan.csv
                         `-> loop.py     -> loop_closures_motion.txt
```

- `motion.py`: estimates consecutive-frame R/T, builds the visual trajectory,
  and classifies every frame as `stop`, `straight`, or `turn`.
- `chunking.py`: public CSV reader/writer and turn-first chunk-planning API.
- `chunking_core.py`: core chunk algorithms and temporary compatibility code
  from the earlier implementation.
- `loop.py`: SALAD retrieval followed by the image-motion STOP filter.

Reconstruction must receive the three saved artifacts. It must not estimate a
second motion profile when `--motion_profile` is provided. Rig-aware code runs
after chunk reconstruction and belongs under `rig_aware/`.

The compatibility modules `rig_aware/motion.py` and
`LoopModels/LoopMotionModel.py` keep old commands working; new code should not
add logic there.

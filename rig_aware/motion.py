"""Deprecated compatibility imports.

Motion and chunk planning are frontend concerns.  New code must import
``utils.motion`` and ``utils.chunking``; ``rig_aware`` is reserved for backend
rig optimization.
"""

from utils.chunking_core import (
    MotionProfile,
    add_preceding_overlap,
    build_bounded_turn_aware_windows,
    build_turn_aware_core_chunks,
    classify_turn_states,
    estimate_motion_profile,
    merge_low_motion_gaps,
    save_motion_profile,
    state_intervals,
)

__all__ = [
    "MotionProfile",
    "add_preceding_overlap",
    "build_bounded_turn_aware_windows",
    "build_turn_aware_core_chunks",
    "classify_turn_states",
    "estimate_motion_profile",
    "merge_low_motion_gaps",
    "save_motion_profile",
    "state_intervals",
]

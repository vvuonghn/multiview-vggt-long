#!/usr/bin/env python3
"""Deprecated wrapper for the canonical :mod:`utils.loop` frontend."""

from utils.loop import (
    LoopClosure,
    LoopMotionDetector,
    LoopMotionModel,
    RejectedLoopClosure,
    filter_stop_loop_closures,
    load_motion_states,
    main,
    save_loop_motion_plot,
)

__all__ = [
    "LoopClosure",
    "LoopMotionDetector",
    "LoopMotionModel",
    "RejectedLoopClosure",
    "filter_stop_loop_closures",
    "load_motion_states",
    "save_loop_motion_plot",
]


if __name__ == "__main__":
    main()

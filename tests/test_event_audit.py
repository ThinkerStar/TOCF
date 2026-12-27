"""Tests for task-agnostic Grasp/Release Event-Triggered Audit in EpisodeRunner."""

from __future__ import annotations

import numpy as np

from algosim.core.loop import _detect_grasp_release_event
from algosim.types import SimObservation


def _obs(left_g: float, right_g: float) -> SimObservation:
    states = np.zeros(14, dtype=np.float32)
    states[6] = left_g
    states[13] = right_g
    return SimObservation(
        step_id=10,
        remaining_steps=490,
        instruction="test",
        states=states,
        eef_positions=np.zeros((2, 3), dtype=np.float32),
        eef_quaternions_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)).astype(np.float32),
        images={},
        depths={},
    )


def test_detect_event_release_before_open() -> None:
    prev = _obs(1.0, 0.42)
    cur = _obs(1.0, 0.42)
    prop = np.zeros((50, 14), dtype=np.float32)
    prop[:, 6] = 1.0
    prop[:5, 13] = 0.42
    prop[5:, 13] = 0.96
    assert _detect_grasp_release_event(prev, cur, prop) == "event_release"


def test_detect_event_grasp_on_closure() -> None:
    prev = _obs(0.98, 1.0)
    cur = _obs(0.38, 1.0)
    prop = np.zeros((50, 14), dtype=np.float32)
    prop[:, 6] = 0.38
    prop[:, 13] = 1.0
    assert _detect_grasp_release_event(prev, cur, prop, mode="release") is None
    assert _detect_grasp_release_event(prev, cur, prop, mode="grasp_release") == "event_grasp"


def test_no_event_during_normal_transit_or_empty_shut() -> None:
    # Steady open transit
    prev_open = _obs(0.99, 0.99)
    cur_open = _obs(0.98, 0.99)
    prop_open = np.ones((50, 14), dtype=np.float32)
    assert _detect_grasp_release_event(prev_open, cur_open, prop_open) is None

    # Steady closed carry (no opening proposed)
    prev_hold = _obs(1.0, 0.40)
    cur_hold = _obs(1.0, 0.40)
    prop_hold = np.ones((50, 14), dtype=np.float32)
    prop_hold[:, 13] = 0.40
    assert _detect_grasp_release_event(prev_hold, cur_hold, prop_hold) is None

    # Completely shut empty jaw (<=0.08) opening is not a release event (handled by OutcomeGuard)
    prev_shut = _obs(1.0, 0.01)
    cur_shut = _obs(1.0, 0.01)
    prop_shut = np.ones((50, 14), dtype=np.float32)
    assert _detect_grasp_release_event(prev_shut, cur_shut, prop_shut) is None

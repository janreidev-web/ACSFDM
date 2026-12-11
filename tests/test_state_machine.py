"""Tests for the ACSFDM thesis flowchart state machine and checkpoint scheduling."""

import pytest

from acsfdm.config import FERTILIZER_OFFSET_CM, GridConfig, NEXT_HOLE_STEP_CM, SeedMode
from acsfdm.state_machine import CheckpointType, PlantingStateMachine, RobotState


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_checkpoint_spacing_follows_thesis_flowchart():
    cfg = GridConfig(first_checkpoint_cm=30.0, line_length_cm=150.0)
    sm = PlantingStateMachine(cfg, SeedMode.HYBRID)

    types = [c.checkpoint_type for c in sm.checkpoints]
    ys = [c.y_cm for c in sm.checkpoints]
    assert types == [
        CheckpointType.SEED,
        CheckpointType.FERTILIZER,
        CheckpointType.SEED,
        CheckpointType.FERTILIZER,
        CheckpointType.SEED,
        CheckpointType.FERTILIZER,
        CheckpointType.LINE_END,
    ]
    assert ys[0] == pytest.approx(30.0, abs=0.01)
    assert ys[1] == pytest.approx(30.0 + FERTILIZER_OFFSET_CM, abs=0.01)
    assert ys[2] == pytest.approx(30.0 + FERTILIZER_OFFSET_CM + NEXT_HOLE_STEP_CM, abs=0.01)
    assert ys[5] == pytest.approx(131.56 + FERTILIZER_OFFSET_CM, abs=0.01)
    assert ys[-1] == pytest.approx(150.0, abs=0.01)


@pytest.mark.parametrize("seed_mode,expected_seeds", [(SeedMode.HYBRID, 1), (SeedMode.OPV, 3)])
def test_full_planting_cycle_stop_dibble_dispense(seed_mode, expected_seeds):
    clock = FakeClock()
    cfg = GridConfig(
        first_checkpoint_cm=20.0,
        line_length_cm=85.0,
        dibble_duration_s=0.2,
        seed_dispense_duration_s=0.2,
        fertilizer_dispense_duration_s=0.2,
    )
    sm = PlantingStateMachine(cfg, seed_mode, time_fn=clock)
    sm.start()
    assert sm.state == RobotState.MOVING_FORWARD

    y = 0.0
    for _ in range(300):
        if sm.state == RobotState.LINE_FINISHED:
            break
        if sm.is_moving_allowed:
            y += 1.5
        sm.update(0.0, y, 0.0, simulate_proximity=True)
        clock.advance(0.1)

    assert sm.state == RobotState.LINE_FINISHED
    # Checkpoints in [20, 85]: S1(20), F1(37.78), S2(70.78), EOL(85)
    assert sm.total_holes_planted == 2
    assert sm.total_seeds_expected == 2 * expected_seeds
    assert sm.total_seeds_detected == 2 * expected_seeds
    assert sm.total_fertilizer_actions == 1
    assert sm.total_fertilizer_grams == pytest.approx(4.0, abs=0.01)
    assert any("End of planting line" in msg for msg in sm.notifications)


def test_hopper_depletion_triggers_alert_and_stops():
    clock = FakeClock()
    cfg = GridConfig(
        first_checkpoint_cm=10.0,
        line_length_cm=120.0,
        initial_seed_hopper=1,
        dibble_duration_s=0.1,
        seed_dispense_duration_s=0.1,
        fertilizer_dispense_duration_s=0.1,
    )
    sm = PlantingStateMachine(cfg, SeedMode.HYBRID, time_fn=clock)
    sm.start()

    y = 0.0
    for _ in range(80):
        if sm.state == RobotState.ALERT_STOPPED:
            break
        if sm.is_moving_allowed:
            y += 2.0
        sm.update(0.0, y, 0.0, simulate_proximity=True)
        clock.advance(0.1)

    assert sm.state == RobotState.ALERT_STOPPED
    assert sm.seed_hopper_remaining == 0
    assert any("Seed" in msg for msg in sm.notifications)

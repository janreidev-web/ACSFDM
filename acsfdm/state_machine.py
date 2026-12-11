"""ACSFDM robot state machine and grid checkpoint planner based on the thesis flowchart."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Callable

from .config import GridConfig, SeedMode


class RobotState(str, Enum):
    """States following the thesis Flowchart (p. 38) + end-of-line notification."""

    POWER_OFF = "POWER_OFF"
    READY = "READY"
    MOVING_FORWARD = "MOVING_FORWARD"
    STOPPED_AT_POINT = "STOPPED_AT_POINT"
    DIBBLING_HOLE = "DIBBLING_HOLE"
    DISPENSING_SEED = "DISPENSING_SEED"
    DISPENSING_FERTILIZER = "DISPENSING_FERTILIZER"
    PAUSED = "PAUSED"
    LINE_FINISHED = "LINE_FINISHED"
    ALERT_STOPPED = "ALERT_STOPPED"


class CheckpointType(str, Enum):
    SEED = "SEED"
    FERTILIZER = "FERTILIZER"
    LINE_END = "LINE_END"


@dataclass
class GridCheckpoint:
    """A physical point on the planting line grid where the robot stops and acts."""

    index: int
    hole_number: int
    checkpoint_type: CheckpointType
    x_cm: float
    y_cm: float
    completed: bool = False
    actual_seeds_counted: int = 0
    expected_seeds: int = 0
    fertilizer_grams_dispensed: float = 0.0


@dataclass
class ActionLogEntry:
    timestamp: float
    state: str
    checkpoint_id: str
    y_cm: float
    message: str


@dataclass
class ActionCommand:
    """Command emitted by the state machine to the robot/ESP32 bridge."""

    command: str  # STOP, MOVE_FORWARD, DIBBLE, DISPENSE_SEED, DISPENSE_FERTILIZER, LINE_END, ALERT
    payload: dict[str, Any] = field(default_factory=dict)


class PlantingStateMachine:
    """Coordinates camera-measured robot position with thesis stop-and-dispense sequence."""

    def __init__(
        self,
        grid_config: GridConfig,
        seed_mode: SeedMode = SeedMode.HYBRID,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.grid = grid_config
        self.seed_mode = seed_mode
        self._now = time_fn or time.monotonic

        self.state: RobotState = RobotState.READY
        self.powered_on: bool = True
        self.row_index: int = 0
        self.robot_x_cm: float = 0.0
        self.robot_y_cm: float = 0.0
        self.robot_heading_rad: float = 0.0

        self.seed_hopper_remaining: int = grid_config.initial_seed_hopper
        self.fertilizer_hopper_grams: float = grid_config.initial_fertilizer_grams

        self.total_holes_planted: int = 0
        self.total_seeds_expected: int = 0
        self.total_seeds_detected: int = 0
        self.total_fertilizer_actions: int = 0
        self.total_fertilizer_grams: float = 0.0

        self.notifications: list[str] = []
        self.action_log: list[ActionLogEntry] = []
        self.pending_commands: list[ActionCommand] = []

        self._phase_started_at: float = self._now()
        self._current_cp_idx: int = 0
        self._last_proximity_count: int = 0
        self._hardware_action_ack: bool = False

        self.checkpoints: list[GridCheckpoint] = []
        self._rebuild_checkpoints()

    def _rebuild_checkpoints(self) -> None:
        """Generate Seed -> +7 in Fertilizer -> +33 cm next Seed checkpoints up to line_length_cm."""
        self.checkpoints.clear()
        y = float(self.grid.first_checkpoint_cm)
        hole_num = 1
        idx = 0
        while y <= self.grid.line_length_cm - 1.0:
            self.checkpoints.append(
                GridCheckpoint(
                    index=idx,
                    hole_number=hole_num,
                    checkpoint_type=CheckpointType.SEED,
                    x_cm=0.0,
                    y_cm=round(y, 2),
                    expected_seeds=self.seed_mode.seeds_per_hole,
                )
            )
            idx += 1
            fert_y = y + self.grid.fertilizer_offset_cm
            if fert_y <= self.grid.line_length_cm - 0.5:
                self.checkpoints.append(
                    GridCheckpoint(
                        index=idx,
                        hole_number=hole_num,
                        checkpoint_type=CheckpointType.FERTILIZER,
                        x_cm=0.0,
                        y_cm=round(fert_y, 2),
                    )
                )
                idx += 1
            y = fert_y + self.grid.next_hole_step_cm
            hole_num += 1

        self.checkpoints.append(
            GridCheckpoint(
                index=idx,
                hole_number=hole_num - 1,
                checkpoint_type=CheckpointType.LINE_END,
                x_cm=0.0,
                y_cm=round(float(self.grid.line_length_cm), 2),
            )
        )
        self._current_cp_idx = 0

    def _emit(self, command: str, **payload: Any) -> None:
        self.pending_commands.append(ActionCommand(command=command, payload=payload))

    def _log(self, cp_label: str, message: str) -> None:
        self.action_log.append(
            ActionLogEntry(
                timestamp=time.time(),
                state=self.state.value,
                checkpoint_id=cp_label,
                y_cm=round(self.robot_y_cm, 2),
                message=message,
            )
        )
        if len(self.action_log) > 200:
            self.action_log = self.action_log[-200:]

    def _notify(self, msg: str) -> None:
        if not self.notifications or self.notifications[-1] != msg:
            self.notifications.append(msg)
            if len(self.notifications) > 25:
                self.notifications = self.notifications[-25:]

    def pop_commands(self) -> list[ActionCommand]:
        cmds = list(self.pending_commands)
        self.pending_commands.clear()
        return cmds

    @property
    def current_checkpoint(self) -> GridCheckpoint | None:
        if 0 <= self._current_cp_idx < len(self.checkpoints):
            return self.checkpoints[self._current_cp_idx]
        return None

    @property
    def is_moving_allowed(self) -> bool:
        return self.powered_on and self.state == RobotState.MOVING_FORWARD

    @property
    def distance_to_next_stop_cm(self) -> float:
        cp = self.current_checkpoint
        if cp is None:
            return 0.0
        return max(0.0, cp.y_cm - self.robot_y_cm)

    def set_power(self, on: bool) -> None:
        if not on:
            self.powered_on = False
            self.state = RobotState.POWER_OFF
            self._emit("STOP", reason="POWER_OFF")
            self._log("SYS", "ON/OFF button pressed: machine powered OFF")
        else:
            self.powered_on = True
            if self.state == RobotState.POWER_OFF:
                self.state = RobotState.READY
                self._log("SYS", "ON/OFF button pressed: machine powered ON")

    def set_seed_mode(self, mode: SeedMode) -> None:
        self.seed_mode = mode
        for cp in self.checkpoints:
            if cp.checkpoint_type == CheckpointType.SEED and not cp.completed:
                cp.expected_seeds = mode.seeds_per_hole
        self._emit("SET_MODE", mode=mode.value, seeds_per_hole=mode.seeds_per_hole)
        self._log("MODE", f"Seed mode set to {mode.value} ({mode.seeds_per_hole} seed/hole)")

    def start(self) -> None:
        if not self.powered_on:
            self.set_power(True)
        if self.state in (RobotState.READY, RobotState.PAUSED, RobotState.ALERT_STOPPED):
            if self.seed_hopper_remaining < self.seed_mode.seeds_per_hole:
                self._trigger_alert("LOW_SEED", "Seeds ran out! Refill seed hopper.")
                return
            if self.fertilizer_hopper_grams < self.grid.fertilizer_grams:
                self._trigger_alert("LOW_FERTILIZER", "Fertilizer ran out! Refill hopper.")
                return
            self.state = RobotState.MOVING_FORWARD
            self._phase_started_at = self._now()
            self._emit("MOVE_FORWARD", target_y_cm=self.current_checkpoint.y_cm if self.current_checkpoint else 0.0)
            self._log("NAV", f"Started planting row {self.row_index + 1} in {self.seed_mode.value} mode")

    def pause(self) -> None:
        if self.state not in (RobotState.POWER_OFF, RobotState.LINE_FINISHED):
            self.state = RobotState.PAUSED
            self._emit("STOP", reason="USER_PAUSE")
            self._log("NAV", "Robot paused by operator")

    def reset_line(self, next_row: bool = False) -> None:
        if next_row:
            self.row_index += 1
        self.robot_x_cm = 0.0
        self.robot_y_cm = 0.0
        self.robot_heading_rad = 0.0
        self.notifications.clear()
        self._rebuild_checkpoints()
        self.state = RobotState.READY if self.powered_on else RobotState.POWER_OFF
        self._emit("STOP", reason="RESET_LINE")
        label = f"ROW_{self.row_index + 1}"
        self._log(label, f"Positioned at start of planting line (row {self.row_index + 1})")

    def refill_hoppers(self) -> None:
        self.seed_hopper_remaining = self.grid.initial_seed_hopper
        self.fertilizer_hopper_grams = self.grid.initial_fertilizer_grams
        self._log("HOPPER", "Refilled seed and fertilizer hoppers")
        if self.state == RobotState.ALERT_STOPPED:
            self.state = RobotState.READY

    def notify_proximity_seed_pulse(self, count: int = 1) -> None:
        """Called when the proximity sensor at the seed outlet detects seed(s) passing."""
        self._last_proximity_count += max(0, count)

    def notify_hardware_action_done(self) -> None:
        """Called when ESP32 confirms physical dibble/dispense action finished."""
        self._hardware_action_ack = True

    def trigger_visual_end_of_line(self, source: str = "CAMERA_EOL") -> None:
        """Stop immediately when the camera detects an end-of-line marker ahead."""
        if self.state in (RobotState.LINE_FINISHED, RobotState.POWER_OFF):
            return
        self.state = RobotState.LINE_FINISHED
        self._emit("STOP", reason=source)
        self._emit("LINE_END", row=self.row_index + 1, y_cm=round(self.robot_y_cm, 2))
        msg = f"End of planting line detected ({source}) at y={self.robot_y_cm:.1f} cm. Reposition robot to next row (+33 cm)."
        self._notify(msg)
        self._log("EOL", msg)

    def _trigger_alert(self, code: str, message: str) -> None:
        self.state = RobotState.ALERT_STOPPED
        self._emit("STOP", reason=code)
        self._emit("ALERT", code=code, message=message)
        self._notify(message)
        self._log(code, message)

    def update(
        self,
        robot_x_cm: float,
        robot_y_cm: float,
        robot_heading_rad: float = 0.0,
        visual_eol_detected: bool = False,
        simulate_proximity: bool = True,
    ) -> list[ActionCommand]:
        """Advance state machine using the latest vision-measured pose."""
        if self.state in (RobotState.READY, RobotState.MOVING_FORWARD):
            self.robot_x_cm = float(robot_x_cm)
            self.robot_y_cm = float(robot_y_cm)
            self.robot_heading_rad = float(robot_heading_rad)

        if not self.powered_on or self.state in (
            RobotState.POWER_OFF,
            RobotState.READY,
            RobotState.PAUSED,
            RobotState.LINE_FINISHED,
            RobotState.ALERT_STOPPED,
        ):
            return self.pop_commands()

        cp = self.current_checkpoint
        if cp is None:
            self.trigger_visual_end_of_line("CHECKPOINTS_COMPLETE")
            return self.pop_commands()

        now = self._now()

        if self.state == RobotState.MOVING_FORWARD:
            if visual_eol_detected or self.robot_y_cm >= self.grid.line_length_cm - self.grid.stop_tolerance_cm:
                if cp.checkpoint_type == CheckpointType.LINE_END or visual_eol_detected:
                    cp.completed = True
                    self.trigger_visual_end_of_line("VISUAL_EOL" if visual_eol_detected else "GRID_END")
                    return self.pop_commands()

            if self.robot_y_cm >= cp.y_cm - self.grid.stop_tolerance_cm:
                # Reached target grid checkpoint: STOP at point!
                self.robot_y_cm = cp.y_cm
                if cp.checkpoint_type == CheckpointType.LINE_END:
                    cp.completed = True
                    self.trigger_visual_end_of_line("GRID_END")
                    return self.pop_commands()

                self.state = RobotState.STOPPED_AT_POINT
                self._phase_started_at = now
                self._hardware_action_ack = False
                self._emit("STOP", checkpoint=cp.checkpoint_type.value, hole=cp.hole_number, y_cm=cp.y_cm)
                self._log(
                    f"{cp.checkpoint_type.value[0]}{cp.hole_number}",
                    f"Stopped at {cp.checkpoint_type.value} point (hole #{cp.hole_number}, y={cp.y_cm:.1f} cm)",
                )

                # Immediately enter dibbling phase
                self.state = RobotState.DIBBLING_HOLE
                self._phase_started_at = now
                self._emit("DIBBLE", hole=cp.hole_number, target=cp.checkpoint_type.value)

        elif self.state == RobotState.DIBBLING_HOLE:
            if self._hardware_action_ack or (now - self._phase_started_at) >= self.grid.dibble_duration_s:
                self._hardware_action_ack = False
                self._phase_started_at = now
                if cp.checkpoint_type == CheckpointType.SEED:
                    if self.seed_hopper_remaining < self.seed_mode.seeds_per_hole:
                        self._trigger_alert("LOW_SEED", "Seeds ran out before dispensing! Refill seed hopper.")
                        return self.pop_commands()
                    self._last_proximity_count = 0
                    self.state = RobotState.DISPENSING_SEED
                    self._emit(
                        "DISPENSE_SEED",
                        hole=cp.hole_number,
                        mode=self.seed_mode.value,
                        seeds=self.seed_mode.seeds_per_hole,
                    )
                else:
                    if self.fertilizer_hopper_grams < self.grid.fertilizer_grams:
                        self._trigger_alert("LOW_FERTILIZER", "Fertilizer ran out before dispensing! Refill hopper.")
                        return self.pop_commands()
                    self.state = RobotState.DISPENSING_FERTILIZER
                    self._emit(
                        "DISPENSE_FERTILIZER",
                        hole=cp.hole_number,
                        grams=self.grid.fertilizer_grams,
                    )

        elif self.state == RobotState.DISPENSING_SEED:
            if self._hardware_action_ack or (now - self._phase_started_at) >= self.grid.seed_dispense_duration_s:
                self._hardware_action_ack = False
                expected = self.seed_mode.seeds_per_hole
                if simulate_proximity and self._last_proximity_count == 0:
                    self._last_proximity_count = expected

                counted = self._last_proximity_count
                cp.actual_seeds_counted = counted
                cp.expected_seeds = expected
                cp.completed = True

                self.seed_hopper_remaining = max(0, self.seed_hopper_remaining - counted)
                self.total_holes_planted += 1
                self.total_seeds_expected += expected
                self.total_seeds_detected += counted

                self._log(
                    f"S{cp.hole_number}",
                    f"Dibbled & dispensed {counted}/{expected} {self.seed_mode.value} seed(s) at y={cp.y_cm:.1f} cm",
                )
                if counted != expected:
                    self._notify(
                        f"Seed sensor mismatch at hole #{cp.hole_number}: counted {counted}, expected {expected}"
                    )

                self._advance_to_next_checkpoint(now)

        elif self.state == RobotState.DISPENSING_FERTILIZER:
            if self._hardware_action_ack or (now - self._phase_started_at) >= self.grid.fertilizer_dispense_duration_s:
                self._hardware_action_ack = False
                grams = self.grid.fertilizer_grams
                cp.fertilizer_grams_dispensed = grams
                cp.completed = True

                self.fertilizer_hopper_grams = max(0.0, round(self.fertilizer_hopper_grams - grams, 2))
                self.total_fertilizer_actions += 1
                self.total_fertilizer_grams = round(self.total_fertilizer_grams + grams, 2)

                self._log(
                    f"F{cp.hole_number}",
                    f"Dibbled & dispensed {grams:.1f} g pellet fertilizer (+7 in from seed) at y={cp.y_cm:.1f} cm",
                )
                self._advance_to_next_checkpoint(now)

        return self.pop_commands()

    def _advance_to_next_checkpoint(self, now: float) -> None:
        self._current_cp_idx += 1
        next_cp = self.current_checkpoint
        if next_cp is None:
            self.trigger_visual_end_of_line("CHECKPOINTS_COMPLETE")
            return
        if self.seed_hopper_remaining <= 0:
            self._trigger_alert("LOW_SEED", "Seed hopper empty! Refill seeds.")
            return
        if self.fertilizer_hopper_grams < self.grid.fertilizer_grams and next_cp.checkpoint_type == CheckpointType.FERTILIZER:
            self._trigger_alert("LOW_FERTILIZER", "Fertilizer hopper empty! Refill fertilizer.")
            return
        self.state = RobotState.MOVING_FORWARD
        self._phase_started_at = now
        self._emit(
            "MOVE_FORWARD",
            next_checkpoint=next_cp.checkpoint_type.value,
            target_y_cm=next_cp.y_cm,
        )

    def status_snapshot(self) -> dict[str, Any]:
        cp = self.current_checkpoint
        seed_accuracy = (
            round(min(100.0, (self.total_seeds_detected / self.total_seeds_expected) * 100.0), 1)
            if self.total_seeds_expected > 0
            else 100.0
        )
        return {
            "powered_on": self.powered_on,
            "state": self.state.value,
            "seed_mode": self.seed_mode.value,
            "seeds_per_hole": self.seed_mode.seeds_per_hole,
            "row_index": self.row_index,
            "robot_x_cm": round(self.robot_x_cm, 2),
            "robot_y_cm": round(self.robot_y_cm, 2),
            "robot_heading_deg": round(self.robot_heading_rad * 57.2957795, 2),
            "next_checkpoint_type": cp.checkpoint_type.value if cp else None,
            "next_checkpoint_y_cm": cp.y_cm if cp else None,
            "distance_to_stop_cm": round(self.distance_to_next_stop_cm, 2),
            "total_holes_planted": self.total_holes_planted,
            "total_seeds_expected": self.total_seeds_expected,
            "total_seeds_detected": self.total_seeds_detected,
            "seed_accuracy_pct": seed_accuracy,
            "total_fertilizer_actions": self.total_fertilizer_actions,
            "total_fertilizer_grams": self.total_fertilizer_grams,
            "seed_hopper_remaining": self.seed_hopper_remaining,
            "fertilizer_hopper_grams": self.fertilizer_hopper_grams,
            "notifications": list(self.notifications),
            "checkpoints": [
                {
                    "index": c.index,
                    "hole": c.hole_number,
                    "type": c.checkpoint_type.value,
                    "y_cm": c.y_cm,
                    "completed": c.completed,
                    "seeds": c.actual_seeds_counted,
                    "fert_g": c.fertilizer_grams_dispensed,
                }
                for c in self.checkpoints
            ],
            "action_log": [
                {
                    "timestamp": e.timestamp,
                    "state": e.state,
                    "checkpoint_id": e.checkpoint_id,
                    "y_cm": e.y_cm,
                    "message": e.message,
                }
                for e in self.action_log[-30:]
            ],
        }

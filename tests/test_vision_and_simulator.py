"""End-to-end computer vision + simulator tests for On-board and Overhead modes."""

from acsfdm.config import CameraMode, GridConfig, InputSourceType, SeedMode, SystemConfig
from acsfdm.controller import ACSFDMController
from acsfdm.state_machine import RobotState


def test_overhead_aruco_end_to_end_planting(tmp_path):
    cfg = SystemConfig(
        camera_mode=CameraMode.OVERHEAD,
        seed_mode=SeedMode.HYBRID,
        source_type=InputSourceType.SIMULATOR,
        grid=GridConfig(
            first_checkpoint_cm=25.0,
            line_length_cm=95.0,
            robot_speed_cm_s=35.0,
            dibble_duration_s=0.12,
            seed_dispense_duration_s=0.12,
            fertilizer_dispense_duration_s=0.12,
        ),
    )
    ctrl = ACSFDMController(config=cfg, config_dir=tmp_path)
    ctrl.start_planting()

    saw_stopped_action = False
    last_frame = None
    for _ in range(260):
        last_frame = ctrl.step_once(dt_s=0.05)
        if ctrl.sm.state in (
            RobotState.DIBBLING_HOLE,
            RobotState.DISPENSING_SEED,
            RobotState.DISPENSING_FERTILIZER,
        ):
            saw_stopped_action = True
        if ctrl.sm.state == RobotState.LINE_FINISHED:
            break

    assert saw_stopped_action
    assert ctrl.sm.state == RobotState.LINE_FINISHED
    assert ctrl.sm.total_holes_planted == 2  # S1(25), F1(42.78), S2(75.78), F2(93.56) -> EOL(95)
    assert ctrl.sm.total_seeds_detected == 2
    assert ctrl._latest_obs.tracking_method == "aruco"
    assert last_frame is not None and last_frame.shape == (540, 960, 3)


def test_onboard_bev_optical_flow_end_to_end_planting(tmp_path):
    cfg = SystemConfig(
        camera_mode=CameraMode.ONBOARD,
        seed_mode=SeedMode.OPV,
        source_type=InputSourceType.SIMULATOR,
        grid=GridConfig(
            first_checkpoint_cm=25.0,
            line_length_cm=95.0,
            robot_speed_cm_s=28.0,
            dibble_duration_s=0.12,
            seed_dispense_duration_s=0.12,
            fertilizer_dispense_duration_s=0.12,
        ),
    )
    ctrl = ACSFDMController(config=cfg, config_dir=tmp_path)
    ctrl.start_planting()

    saw_optical_flow = False
    for _ in range(300):
        last_frame = ctrl.step_once(dt_s=0.05)
        if ctrl._latest_obs.tracking_method == "bev_optical_flow":
            saw_optical_flow = True
        if ctrl.sm.state == RobotState.LINE_FINISHED:
            break

    assert saw_optical_flow
    assert ctrl.sm.state == RobotState.LINE_FINISHED
    assert ctrl.sm.total_holes_planted == 2
    assert ctrl.sm.total_seeds_detected == 6  # 2 holes * 3 OPV seeds
    assert abs(ctrl.sm.robot_y_cm - ctrl.simulator.sim_y_cm) < 8.0
    assert last_frame is not None and last_frame.shape == (540, 960, 3)

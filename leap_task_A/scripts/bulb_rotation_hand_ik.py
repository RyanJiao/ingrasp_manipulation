#!/usr/bin/env python
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import rospkg
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as sciR

# Manually add path if not in ROS
if "ROS_MASTER_URI" not in os.environ:
    current_file = Path(__file__).resolve()
    repo_root_dir = current_file.parent.parent.parent
    sys.path.append(str(repo_root_dir / "leap_model_based" / "src"))
    sys.path.append(str(repo_root_dir / "leap_utils" / "src"))
    os.environ["ROS_PACKAGE_PATH"] = str(repo_root_dir)

from leaphand_mujoco import Simulation
from leap_model_based.leaphand_pinocchio import LeapHandPinocchio


def vec_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm < eps:
        return vec
    return vec / norm


def normalize_rows(vecs: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return vecs / norms


def pose_to_matrix(pos: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    mat = np.eye(4)
    mat[:3, :3] = sciR.from_quat(quat_xyzw).as_matrix()
    mat[:3, 3] = pos
    return mat


def matrix_to_pose(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pos = mat[:3, 3].copy()
    quat = sciR.from_matrix(mat[:3, :3]).as_quat()
    return pos, quat


@dataclass(frozen=True)
class ContactPhase:
    name: str
    duration: float


class BulbRotationPlanner:
    def __init__(self, center_local: np.ndarray, radius: float, cycle_time: float = 4.5) -> None:
        self.center = center_local
        self.radius = radius
        self.T = cycle_time

        self.lift_height = 0.02
        self.clearance = 0.012
        self.rot_range = np.deg2rad(35)

        self.phases = [
            ContactPhase("approach", 0.2),
            ContactPhase("contact_rotate", 0.35),
            ContactPhase("release", 0.15),
            ContactPhase("reset", 0.3),
        ]
        self.phase_edges = np.cumsum([phase.duration for phase in self.phases])

        index_angle = np.deg2rad(20)
        middle_angle = np.deg2rad(45)
        thumb_angle = index_angle + middle_angle + math.pi
        thumb_angle = (thumb_angle + math.pi) % (2 * math.pi) - math.pi

        self.finger_configs = {
            "finger0": {"base_angle": index_angle, "phase_offset": 0.0},
            "finger1": {"base_angle": middle_angle, "phase_offset": 0.33},
            "thumb": {"base_angle": thumb_angle, "phase_offset": 0.66},
        }

    def _phase_info(self, phase: float) -> Tuple[str, float]:
        for edge, phase_cfg in zip(self.phase_edges, self.phases):
            if phase <= edge:
                prev_edge = edge - phase_cfg.duration
                return phase_cfg.name, (phase - prev_edge) / phase_cfg.duration
        return self.phases[-1].name, 1.0

    def get_target_pose(self, t: float, finger_name: str) -> Optional[Tuple[np.ndarray, np.ndarray, bool]]:
        if finger_name not in self.finger_configs:
            return None
        config = self.finger_configs[finger_name]
        phase = (t / self.T + config["phase_offset"]) % 1.0
        phase_name, phase_progress = self._phase_info(phase)

        contact = phase_name == "contact_rotate"
        lift = self.lift_height if phase_name in {"approach", "release", "reset"} else 0.0

        if phase_name == "approach":
            curr_r = self.radius + self.clearance * (1.0 - phase_progress)
            d_theta = 0.5 * self.rot_range
        elif phase_name == "contact_rotate":
            curr_r = self.radius
            d_theta = (0.5 - phase_progress) * self.rot_range
        elif phase_name == "release":
            curr_r = self.radius + self.clearance * phase_progress
            d_theta = -0.5 * self.rot_range
        else:
            curr_r = self.radius + self.clearance
            d_theta = -0.5 * self.rot_range + phase_progress * self.rot_range

        final_angle = config["base_angle"] + d_theta
        dx = curr_r * np.cos(final_angle)
        dy = curr_r * np.sin(final_angle)
        dz = -lift

        target_pos = self.center + np.array([dx, dy, dz])

        z_desired = np.array([0.0, 0.0, -1.0])
        vec_to_center = self.center - target_pos
        vec_to_center[2] = 0.0
        x_desired = vec_normalize(vec_to_center) if np.linalg.norm(vec_to_center) > 1e-6 else np.array([1.0, 0.0, 0.0])

        y_axis = vec_normalize(np.cross(z_desired, x_desired))
        x_axis = vec_normalize(np.cross(y_axis, z_desired))
        rot_matrix = np.column_stack((x_axis, y_axis, z_desired))
        return target_pos, sciR.from_matrix(rot_matrix).as_quat(), contact


class CenterOptimizationSolver:
    def __init__(
        self,
        robot_model: LeapHandPinocchio,
        palm_frame: str,
        finger_frames: Dict[str, str],
        nominal_q: np.ndarray,
    ) -> None:
        self.robot_model = robot_model
        self.palm_frame = palm_frame
        self.finger_frames = finger_frames
        self.nominal_q = nominal_q

        self.samples: Dict[str, Dict[str, np.ndarray]] = {}

    def _pose_in_palm(self, q_hand: np.ndarray, frame_name: str) -> Tuple[np.ndarray, np.ndarray]:
        self.robot_model.updateFK("hand", q_hand)
        palm_pos, palm_quat = self.robot_model.getFrameGlobalPose(self.palm_frame)
        tip_pos, tip_quat = self.robot_model.getFrameGlobalPose(frame_name)
        palm_T = pose_to_matrix(palm_pos, palm_quat)
        tip_T = pose_to_matrix(tip_pos, tip_quat)
        local_T = np.linalg.inv(palm_T) @ tip_T
        local_pos, local_quat = matrix_to_pose(local_T)
        return local_pos, sciR.from_quat(local_quat).as_matrix()

    def sample_workspace(self, n_samples: int = 400) -> None:
        rng = np.random.default_rng(3)
        joint_limits_low = self.robot_model.joints_id_to_lower_limit.copy()
        joint_limits_high = self.robot_model.joints_id_to_upper_limit.copy()

        for finger_name, frame_name in self.finger_frames.items():
            finger_joint_ids = self.robot_model.finger_joints_id_in_hand[finger_name]
            pos_samples = []
            x_axis_samples = []
            z_axis_samples = []
            for _ in range(n_samples):
                q_hand = self.nominal_q.copy()
                rand = rng.uniform(joint_limits_low[finger_joint_ids], joint_limits_high[finger_joint_ids])
                q_hand[finger_joint_ids] = rand
                pos, rot = self._pose_in_palm(q_hand, frame_name)
                pos_samples.append(pos)
                x_axis_samples.append(rot[:, 0])
                z_axis_samples.append(rot[:, 2])
            self.samples[finger_name] = {
                "pos": np.array(pos_samples),
                "x_axis": np.array(x_axis_samples),
                "z_axis": np.array(z_axis_samples),
            }

    def solve_optimal_center(self, radius: float) -> np.ndarray:
        if not self.samples:
            raise RuntimeError("Call sample_workspace before solve_optimal_center.")

        w_pos = 40.0
        w_planar = 15.0
        w_orient_x = 8.0
        w_orient_z = 8.0
        w_center = 1.0

        target_z = np.array([0.0, 0.0, -1.0])

        def finger_cost(center: np.ndarray, finger_name: str) -> float:
            samples = self.samples[finger_name]
            pos = samples["pos"]
            vec_to_center = center - pos
            dist_xy = np.linalg.norm(vec_to_center[:, :2], axis=1)
            dist_z = vec_to_center[:, 2]
            desired_x = normalize_rows(vec_to_center, eps=1e-6)
            dot_x = np.einsum("ij,ij->i", samples["x_axis"], desired_x)
            dot_z = np.einsum("ij,j->i", samples["z_axis"], target_z)
            cost = (
                w_pos * (dist_xy - radius) ** 2
                + w_planar * dist_z**2
                + w_orient_x * (1.0 - dot_x) ** 2
                + w_orient_z * (1.0 - dot_z) ** 2
            )
            return float(np.min(cost))

        def total_cost(center: np.ndarray) -> float:
            cost = 0.0
            for finger in self.finger_frames:
                cost += finger_cost(center, finger)
            cost += w_center * np.sum(center**2)
            return cost

        bounds = [(-0.08, 0.08), (0.02, 0.14), (-0.05, 0.05)]
        result = minimize(total_cost, x0=np.array([0.0, 0.08, 0.0]), bounds=bounds, method="SLSQP")
        return result.x


class HandIKController:
    def __init__(
        self,
        robot_model: LeapHandPinocchio,
        palm_frame: str,
        finger_frames: Dict[str, str],
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.robot_model = robot_model
        self.palm_frame = palm_frame
        self.finger_frames = finger_frames
        self.weights = weights or {"pos": 1.0, "rot": 0.4}
        self.damping = 5e-3

    def solve(self, targets_local: Dict[str, Tuple[np.ndarray, np.ndarray]], q_init: np.ndarray) -> np.ndarray:
        q = q_init.copy()
        for _ in range(15):
            self.robot_model.updateFK("hand", q)
            palm_pos, palm_quat = self.robot_model.getFrameGlobalPose(self.palm_frame)
            palm_T = pose_to_matrix(palm_pos, palm_quat)

            err_list = []
            jaco_list = []

            for finger_name, (pos_local, quat_local) in targets_local.items():
                frame = self.finger_frames[finger_name]
                target_T = palm_T @ pose_to_matrix(pos_local, quat_local)

                curr_pos, curr_quat = self.robot_model.getFrameGlobalPose(frame)
                curr_T = pose_to_matrix(curr_pos, curr_quat)

                pos_err = curr_T[:3, 3] - target_T[:3, 3]
                rot_err = sciR.from_matrix(target_T[:3, :3].T @ curr_T[:3, :3]).as_rotvec()

                err = np.concatenate([self.weights["pos"] * pos_err, self.weights["rot"] * rot_err])
                err_list.append(err)

                jaco = self.robot_model.getFrameGlobalJacobian(frame, joint_part_name="hand")
                jaco[:3, :] *= self.weights["pos"]
                jaco[3:, :] *= self.weights["rot"]
                jaco_list.append(jaco)

            if not err_list:
                break

            err_stack = np.concatenate(err_list)
            jaco_stack = np.vstack(jaco_list)
            if np.linalg.norm(err_stack) < 1e-4:
                break

            jtj = jaco_stack.T @ jaco_stack + self.damping * np.eye(jaco_stack.shape[1])
            delta = -np.linalg.solve(jtj, jaco_stack.T @ err_stack)

            q += delta
            q = np.clip(q, self.robot_model.joints_id_to_lower_limit, self.robot_model.joints_id_to_upper_limit)
        return q


def main() -> None:
    rospack = rospkg.RosPack()
    urdf_path = os.path.join(rospack.get_path("my_robot_description"), "urdf/leaphand_taskA.urdf")
    robot_model = LeapHandPinocchio(urdf_path=urdf_path)

    env = Simulation(robot_model=robot_model)
    q_hand = env.getHandJointPos().copy()

    palm_frame = "palm_lower"
    finger_frames_active = {
        "finger0": robot_model.tcp_links_name["finger0"],
        "finger1": robot_model.tcp_links_name["finger1"],
        "thumb": robot_model.tcp_links_name["thumb"],
    }
    finger_frames_all = {
        **finger_frames_active,
        "finger2": robot_model.tcp_links_name["finger2"],
    }

    center_solver = CenterOptimizationSolver(robot_model, palm_frame, finger_frames_active, q_hand)
    center_solver.sample_workspace(n_samples=350)

    bulb_diameter = 0.075
    bulb_radius = bulb_diameter / 2.0
    best_center_local = center_solver.solve_optimal_center(bulb_radius)

    planner = BulbRotationPlanner(best_center_local, bulb_radius, cycle_time=5.0)
    controller = HandIKController(robot_model, palm_frame, finger_frames_all)

    fixed_finger_frame = robot_model.tcp_links_name["finger2"]
    fixed_pos_local, fixed_rot_local = center_solver._pose_in_palm(q_hand, fixed_finger_frame)

    t = 0.0
    control_rate = 50.0
    step_per_ctrl = int(1.0 / (env.timestep * control_rate))

    while True:
        targets_local = {}
        for finger_name in finger_frames_active:
            target = planner.get_target_pose(t, finger_name)
            if target is None:
                continue
            pos, quat, _ = target
            targets_local[finger_name] = (pos, quat)

        targets_local["finger2"] = (fixed_pos_local, sciR.from_matrix(fixed_rot_local).as_quat())
        q_hand = controller.solve(targets_local, q_hand)
        env.ctrlHandJointPos(q_hand)

        for _ in range(step_per_ctrl):
            env.step()
        t += 1.0 / control_rate


if __name__ == "__main__":
    main()

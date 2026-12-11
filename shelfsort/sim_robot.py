"""Simulated robot cell in PyBullet: an ABB IRB 120 arm and the shelf.

The arm model (kinematics and meshes) is ABB's IRB 120-3/0.58 as published by
ROS-Industrial (assets/abb_irb120, Apache-2.0), with a simple two-finger
gripper added for this project.

Every slot position comes from the shelf frame (slots.yaml, mm) through the
shelf-to-robot transform (shelf_to_robot.yaml), exactly as on a real cell:
the robot never sees pixels, only robot-frame targets.

Motion is kinematic (joint positions set directly from inverse kinematics
along straight-line Cartesian paths). There is no grasp physics: a picked
box is attached to the gripper. This is enough to check reachability,
target coordinates and move order, which is what the prototype is for.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

from .config import ShelfConfig
from .transforms import shelf_mm_to_robot

ROBOT_URDF = Path(__file__).resolve().parent.parent / "assets" / "abb_irb120" / "irb120_gripper.urdf"
ARM_JOINT_NAMES = [f"joint_{i}" for i in range(1, 7)]
FINGER_JOINT_NAMES = ("finger_left_joint", "finger_right_joint")
TCP_LINK_NAME = "tcp"
# tool pointing horizontally into the shelf (+X robot), fingers closing sideways
GRASP_ORN = p.getQuaternionFromEuler([0, np.pi / 2, 0])
# parked pose, defined in joints like an ABB home position: upper arm slightly
# back, tool pointing straight down, tool tip about 0.23 m back from the shelf
# face so the arm is out of the wall camera's view during a re-scan
HOME_Q = [0.0, -0.35, 0.55, 0.0, 1.37, 0.0]

BOX_W, BOX_H, BOX_D = 0.060, 0.060, 0.080   # sim box size (m); gripper opens to 80 mm
APPROACH = 0.13                              # m in front of the shelf face
GRIP_DEPTH = 0.035                           # m the fingertips go past the box front
LIFT = 0.012                                 # m lift before sliding out

COLORS = [
    (0.85, 0.33, 0.20), (0.20, 0.55, 0.85), (0.30, 0.70, 0.35), (0.90, 0.75, 0.20),
    (0.60, 0.35, 0.75), (0.15, 0.70, 0.70), (0.85, 0.45, 0.65), (0.55, 0.55, 0.55),
]


@dataclass
class MoveReport:
    box: str
    src: str
    dst: str
    pick_xyz: np.ndarray
    place_xyz: np.ndarray
    max_ik_error_mm: float


class ShelfSim:
    def __init__(self, cfg: ShelfConfig, T_shelf_to_robot: np.ndarray, width: int = 640, height: int = 360):
        self.cfg, self.T = cfg, T_shelf_to_robot
        self.width, self.height = width, height
        self.cid = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.cid)
        p.loadURDF("plane.urdf", physicsClientId=self.cid)
        self.robot = p.loadURDF(str(ROBOT_URDF), useFixedBase=True, physicsClientId=self.cid)
        joints, links = {}, {}
        for j in range(p.getNumJoints(self.robot, physicsClientId=self.cid)):
            info = p.getJointInfo(self.robot, j, physicsClientId=self.cid)
            joints[info[1].decode()] = j
            links[info[12].decode()] = j
        self.arm_joints = [joints[n] for n in ARM_JOINT_NAMES]
        self.fingers = [joints[n] for n in FINGER_JOINT_NAMES]
        self.ee_link = links[TCP_LINK_NAME]
        # IK works over all movable joints (6 arm + 2 fingers), in joint-index order
        self._movable = [j for j in range(p.getNumJoints(self.robot, physicsClientId=self.cid))
                         if p.getJointInfo(self.robot, j, physicsClientId=self.cid)[2] != p.JOINT_FIXED]
        self._arm_pos_in_ik = [self._movable.index(j) for j in self.arm_joints]
        info = {j: p.getJointInfo(self.robot, j, physicsClientId=self.cid) for j in self._movable}
        self._lower = [info[j][8] for j in self._movable]
        self._upper = [info[j][9] for j in self._movable]
        self.set_arm(HOME_Q)
        self.set_gripper(0.04)
        self._build_shelf()
        self.home_q = list(HOME_Q)
        self.boxes: dict[str, int] = {}
        self.box_slot: dict[str, str] = {}
        self.held: str | None = None
        self._hold_offset = None
        self.frames: list[np.ndarray] = []
        self.on_frame = None  # callback(frame_rgb) during motion
        self._setup_camera()

    # ---- geometry --------------------------------------------------------
    def slot_front_center(self, slot_id: str) -> np.ndarray:
        """Robot-frame point on the shelf face, centred on the slot opening,
        at box-centre height (box resting on the slot floor)."""
        s = self.cfg.slot(slot_id)
        cx = s.x + s.w / 2
        floor_y = s.y + s.h
        cy = floor_y - BOX_H * 1000 / 2
        return shelf_mm_to_robot(self.T, [[cx, cy, 0.0]])[0]

    def _shelf_dir(self) -> np.ndarray:
        """Unit vector into the shelf (shelf +z) in the robot frame."""
        return self.T[:3, 2]

    def box_rest_pose(self, slot_id: str) -> np.ndarray:
        return self.slot_front_center(slot_id) + self._shelf_dir() * (BOX_D / 2 + 0.005)

    def _build_shelf(self):
        R = self.T[:3, :3]
        orn = _quat_from_matrix(R)
        depth = self.cfg.slot_depth_mm
        color = [0.80, 0.68, 0.50, 1]

        def plate(x0, y0, x1, y1, z0, z1):
            c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
            half = np.abs(np.array([x1 - x0, y1 - y0, z1 - z0])) / 2000.0
            pos = shelf_mm_to_robot(self.T, [c])[0]
            vs = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color, physicsClientId=self.cid)
            cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=self.cid)
            p.createMultiBody(0, cs, vs, pos, orn, physicsClientId=self.cid)

        W, H = self.cfg.width_mm, self.cfg.height_mm
        t = 8.0
        plate(0, 0, W, H, depth, depth + t)  # back panel
        # floor of each row + top, and side walls / dividers (from slot geometry)
        rows = sorted({(s.y, s.h) for s in self.cfg.slots})
        cols = sorted({(s.x, s.w) for s in self.cfg.slots})
        for y, h in rows:
            plate(cols[0][0] - t, y + h, cols[-1][0] + cols[-1][1] + t, y + h + t, 0, depth)
        plate(cols[0][0] - t, rows[0][0] - t, cols[-1][0] + cols[-1][1] + t, rows[0][0], 0, depth)
        for x, w in cols:
            plate(x - t, rows[0][0] - t, x, rows[-1][0] + rows[-1][1] + t, 0, depth)
        x, w = cols[-1]
        plate(x + w, rows[0][0] - t, x + w + t, rows[-1][0] + rows[-1][1] + t, 0, depth)
        # legs down to the floor so the shelf does not float
        bottom = rows[-1][0] + rows[-1][1] + t
        floor_mm = (shelf_mm_to_robot(self.T, [[0, bottom, 0]])[0][2]) * 1000.0
        plate(cols[0][0] - t, bottom, cols[0][0], bottom + floor_mm, 0, depth)
        plate(x + w, bottom, x + w + t, bottom + floor_mm, 0, depth)

    def place_boxes(self, occupancy: dict):
        for b in list(self.boxes):
            p.removeBody(self.boxes[b], physicsClientId=self.cid)
        self.boxes.clear()
        self.box_slot.clear()
        orn = _quat_from_matrix(self.T[:3, :3])
        half = [BOX_W / 2, BOX_H / 2, BOX_D / 2]  # shelf frame axes: x across, y down, z depth
        for slot, box in occupancy.items():
            if box is None:
                continue
            i = (int(box.split("-")[-1]) - 1) % len(COLORS) if box.split("-")[-1].isdigit() else 7
            vs = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[*COLORS[i], 1], physicsClientId=self.cid)
            body = p.createMultiBody(0, -1, vs, self.box_rest_pose(slot), orn, physicsClientId=self.cid)
            self.boxes[box] = body
            self.box_slot[box] = slot

    # ---- robot -----------------------------------------------------------
    def set_arm(self, q):
        for j, v in zip(self.arm_joints, q):
            p.resetJointState(self.robot, j, v, physicsClientId=self.cid)

    def set_gripper(self, w):
        for j in self.fingers:
            p.resetJointState(self.robot, j, w, physicsClientId=self.cid)

    def arm_q(self):
        return [p.getJointState(self.robot, j, physicsClientId=self.cid)[0] for j in self.arm_joints]

    def ee_pose(self):
        st = p.getLinkState(self.robot, self.ee_link, computeForwardKinematics=True, physicsClientId=self.cid)
        return np.array(st[4]), np.array(st[5])

    def ik(self, pos, orn=GRASP_ORN, iters: int = 20, tol_mm: float = 0.05):
        """IK refined from the current configuration until the TCP is within
        tol_mm of the target (or iters passes)."""
        q = self.arm_q()
        for _ in range(iters):
            current = [p.getJointState(self.robot, j, physicsClientId=self.cid)[0] for j in self._movable]
            sol = p.calculateInverseKinematics(
                self.robot, self.ee_link, pos, orn,
                lowerLimits=self._lower, upperLimits=self._upper,
                jointRanges=[u - l for l, u in zip(self._lower, self._upper)],
                restPoses=current, maxNumIterations=200, residualThreshold=1e-5,
                physicsClientId=self.cid,
            )
            q = [sol[i] for i in self._arm_pos_in_ik]
            self.set_arm(q)
            if np.linalg.norm(self.ee_pose()[0] - np.asarray(pos)) * 1000.0 < tol_mm:
                break
        err = np.linalg.norm(self.ee_pose()[0] - np.asarray(pos)) * 1000.0
        return q, err

    def _update_held(self):
        if self.held is None:
            return
        pos, orn = self.ee_pose()
        off_p, off_o = self._hold_offset
        bp, bo = p.multiplyTransforms(pos, orn, off_p, off_o)
        p.resetBasePositionAndOrientation(self.boxes[self.held], bp, bo, physicsClientId=self.cid)

    def move_linear(self, target, steps: int = 20) -> float:
        start = self.ee_pose()[0]
        worst = 0.0
        for k in range(1, steps + 1):
            a = 0.5 - 0.5 * np.cos(np.pi * k / steps)  # ease in/out
            _, err = self.ik(start + (np.asarray(target) - start) * a)
            worst = max(worst, err)
            self._update_held()
            self._emit()
        return worst

    def move_joint(self, target, steps: int = 20) -> float:
        """Joint-interpolated move to a Cartesian target (ABB MoveJ): used for
        travel between slots; straight-line moves (MoveL) are kept for going
        into and out of a slot. Returns the IK error at the target (mm)."""
        q0 = np.array(self.arm_q())
        q1, err = self.ik(target)
        q1 = np.array(q1)
        self.set_arm(q0)
        for k in range(1, steps + 1):
            a = 0.5 - 0.5 * np.cos(np.pi * k / steps)
            self.set_arm(q0 + (q1 - q0) * a)
            self._update_held()
            self._emit()
        return err

    def grasp(self, box: str):
        self.held = box
        pos, orn = self.ee_pose()
        bpos, born = p.getBasePositionAndOrientation(self.boxes[box], physicsClientId=self.cid)
        inv_p, inv_o = p.invertTransform(pos, orn)
        self._hold_offset = p.multiplyTransforms(inv_p, inv_o, bpos, born)
        for w in np.linspace(0.04, BOX_W / 2, 6):
            self.set_gripper(w)
            self._emit()

    def release(self):
        self.held = None
        for w in np.linspace(BOX_W / 2, 0.04, 6):
            self.set_gripper(w)
            self._emit()

    def execute_move(self, box: str, src: str, dst: str) -> MoveReport:
        inward = self._shelf_dir()
        up = np.array([0, 0, 1.0])
        pick = self.slot_front_center(src) + inward * GRIP_DEPTH
        place = self.slot_front_center(dst) + inward * GRIP_DEPTH
        worst = 0.0
        worst = max(worst, self.move_joint(pick - inward * APPROACH, 24))   # MoveJ in front of src
        worst = max(worst, self.move_linear(pick, 14))                       # in
        self.grasp(box)
        worst = max(worst, self.move_linear(pick + up * LIFT, 6))            # lift off the floor
        worst = max(worst, self.move_linear(pick + up * LIFT - inward * APPROACH, 14))  # out
        worst = max(worst, self.move_joint(place + up * LIFT - inward * APPROACH, 24))   # MoveJ to dst
        worst = max(worst, self.move_linear(place + up * LIFT, 14))          # in
        worst = max(worst, self.move_linear(place, 6))                       # set down
        self.release()
        p.resetBasePositionAndOrientation(
            self.boxes[box], self.box_rest_pose(dst), _quat_from_matrix(self.T[:3, :3]), physicsClientId=self.cid
        )
        worst = max(worst, self.move_linear(place - inward * APPROACH, 14))  # out
        self.box_slot[box] = dst
        return MoveReport(box, src, dst, pick, place, worst)

    def go_home(self, steps: int = 30):
        q0, q1 = np.array(self.arm_q()), np.array(self.home_q)
        for k in range(1, steps + 1):
            a = 0.5 - 0.5 * np.cos(np.pi * k / steps)
            self.set_arm(q0 + (q1 - q0) * a)
            self._update_held()
            self._emit()

    # ---- rendering -------------------------------------------------------
    def _setup_camera(self):
        self._view = p.computeViewMatrix(cameraEyePosition=[-0.42, -0.92, 0.98], cameraTargetPosition=[0.30, 0.02, 0.40], cameraUpVector=[0, 0, 1])
        self._proj = p.computeProjectionMatrixFOV(fov=46, aspect=self.width / self.height, nearVal=0.05, farVal=5)

    def render(self) -> np.ndarray:
        _, _, rgba, _, _ = p.getCameraImage(
            self.width, self.height, self._view, self._proj,
            renderer=p.ER_TINY_RENDERER, lightDirection=[-0.4, -0.6, 1.0], shadow=1,
            physicsClientId=self.cid,
        )
        return np.reshape(np.asarray(rgba, np.uint8), (self.height, self.width, 4))[:, :, :3].copy()

    def project(self, xyz) -> tuple[int, int] | None:
        """Robot-frame point -> pixel in the rendered view (for labels)."""
        V = np.array(self._view).reshape(4, 4).T
        P = np.array(self._proj).reshape(4, 4).T
        c = P @ V @ np.array([*xyz, 1.0])
        if c[3] <= 0:
            return None
        ndc = c[:3] / c[3]
        return int((ndc[0] + 1) / 2 * self.width), int((1 - ndc[1]) / 2 * self.height)

    def box_positions(self) -> dict[str, np.ndarray]:
        return {b: np.array(p.getBasePositionAndOrientation(i, physicsClientId=self.cid)[0]) for b, i in self.boxes.items()}

    def _emit(self):
        if self.on_frame is not None:
            self.on_frame(self)

    def close(self):
        p.disconnect(self.cid)


def _quat_from_matrix(R: np.ndarray):
    """3x3 rotation -> (x, y, z, w) quaternion."""
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    return [x, y, z, w]

"""
Visualize Starting Pose in V10 Environment

Renders the autobot8 default starting pose in PyBullet GUI
so you can view and adjust the initial configuration.
"""

import numpy as np
import pybullet as p
import pybullet_data
from pathlib import Path
import time

# Add autobot10 to path for inference module
import sys
sys.path.insert(0, str(Path(__file__).parent))
from inference import AUTOBOT8_DEFAULT_STARTING_POSE_RAD, V10_DEFAULT_STARTING_POSE_RAD

# Configuration
PROJECT_ROOT = Path(__file__).parent
ROBOT_URDF = str(PROJECT_ROOT / "urdf" / "dofbot.urdf")
ROBOT_BASE_ROTATION = -np.pi / 2  # -90 degrees (facing right)

# Board position
BOARD_X = 0.33  # Distance from robot base
BOARD_Y = 0.0
TABLE_HEIGHT = 0.05
BOARD_SCALE = 0.8


def create_chess_board(board_center_x, board_center_y, table_height):
    """Create chess board."""
    board_size = 0.2 * BOARD_SCALE
    board_thickness = 0.01
    
    # Create table
    table_collision = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=[0.6, 0.4, table_height / 2]
    )
    table_visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[0.6, 0.4, table_height / 2],
        rgbaColor=[0.6, 0.4, 0.2, 1]
    )
    table_id = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=table_collision,
        baseVisualShapeIndex=table_visual,
        basePosition=[board_center_x, board_center_y, table_height / 2]
    )
    
    # Create chessboard
    board_collision = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=[board_size / 2, board_size / 2, board_thickness / 2]
    )
    board_visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[board_size / 2, board_size / 2, board_thickness / 2],
        rgbaColor=[0.9, 0.9, 0.9, 1]
    )
    board_id = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=board_collision,
        baseVisualShapeIndex=board_visual,
        basePosition=[board_center_x, board_center_y, table_height + board_thickness / 2]
    )
    
    return table_id, board_id


def visualize_pose(pose_radians, pose_name="autobot8"):
    """Visualize a starting pose in PyBullet GUI."""
    print(f"\n{'='*60}")
    print(f"Visualizing {pose_name} Starting Pose")
    print(f"{'='*60}")
    print(f"Joint angles (radians): {pose_radians}")
    print(f"Joint angles (degrees): {np.degrees(pose_radians)}")
    print(f"\nControls:")
    print("  - Use PyBullet GUI to rotate view")
    print("  - Press Ctrl+C to exit")
    print(f"{'='*60}\n")
    
    # Connect to PyBullet GUI
    physics_client = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    
    # Configure simulation
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(0.01)
    
    # Load ground plane
    p.loadURDF("plane.urdf")
    
    # Load robot with base rotation
    robot_id = p.loadURDF(
        ROBOT_URDF,
        basePosition=[0, 0, 0],
        baseOrientation=p.getQuaternionFromEuler([0, 0, ROBOT_BASE_ROTATION]),
        useFixedBase=True
    )
    
    # Get joint indices
    num_joints = p.getNumJoints(robot_id)
    joint_indices = []
    for i in range(num_joints):
        joint_info = p.getJointInfo(robot_id, i)
        joint_type = joint_info[2]
        if joint_type == p.JOINT_REVOLUTE:
            joint_indices.append(i)
    
    print(f"Found {len(joint_indices)} revolute joints")
    print(f"Joint indices: {joint_indices}")
    
    # Set joint positions
    # Note: autobot8 pose has 6 DOF, V10 has 5 DOF
    num_joints_to_set = min(len(pose_radians), len(joint_indices))
    for i in range(num_joints_to_set):
        p.resetJointState(robot_id, joint_indices[i], pose_radians[i])
    
    # Create chess board
    create_chess_board(BOARD_X, BOARD_Y, TABLE_HEIGHT)
    
    # Configure camera view
    p.resetDebugVisualizerCamera(
        cameraDistance=0.8,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0.2, 0, 0.2]
    )
    
    # Enable shadows
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
    
    # Stabilize
    for _ in range(100):
        p.stepSimulation()
    
    print("\nVisualization ready. Close window or press Ctrl+C to exit.")
    
    # Keep simulation running
    try:
        while True:
            p.stepSimulation()
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        p.disconnect()


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualize starting pose in V10 environment")
    parser.add_argument('--pose', type=str, default='autobot8', choices=['autobot8', 'v10'],
                        help='Which starting pose to visualize (default: autobot8)')
    parser.add_argument('--custom', type=float, nargs='+',
                        help='Custom joint angles in radians (5 or 6 values)')
    
    args = parser.parse_args()
    
    if args.custom:
        if len(args.custom) not in [5, 6]:
            print("Error: Custom pose must have 5 or 6 joint angles")
            return
        pose = np.array(args.custom)
        pose_name = "custom"
    elif args.pose == 'autobot8':
        pose = AUTOBOT8_DEFAULT_STARTING_POSE_RAD
        pose_name = "autobot8"
    else:  # v10
        pose = V10_DEFAULT_STARTING_POSE_RAD
        pose_name = "V10"
    
    visualize_pose(pose, pose_name)


if __name__ == '__main__':
    main()

"""
Render forward-bending pose variants with image capture.
All joints bend in the same forward/downward direction.
Camera ends up above the arm.
"""

import numpy as np
import pybullet as p
import pybullet_data
from pathlib import Path
import time

# Configuration
PROJECT_ROOT = Path(__file__).parent
ROBOT_URDF = str(PROJECT_ROOT / "urdf" / "dofbot.urdf")
ROBOT_BASE_ROTATION = -np.pi / 2  # -90 degrees
BOARD_X, BOARD_Y = 0.33, 0.0
TABLE_HEIGHT = 0.05
BOARD_SCALE = 0.8

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "pose_renders"
OUTPUT_DIR.mkdir(exist_ok=True)

# Define variants - all bending forward/downward
variants = [
    {
        "name": "Variant A - Light Forward Bend",
        "servo": [90, 80, 75, 80, 90],
        "description": "Shoulder=80°, Elbow=75°, Wrist1=80° (gentle forward curve)"
    },
    {
        "name": "Variant B - Medium Forward Bend",
        "servo": [90, 70, 65, 75, 90],
        "description": "Shoulder=70°, Elbow=65°, Wrist1=75° (moderate forward curve)"
    },
    {
        "name": "Variant C - Heavy Forward Bend",
        "servo": [90, 60, 55, 70, 90],
        "description": "Shoulder=60°, Elbow=55°, Wrist1=70° (strong forward curve)"
    },
    {
        "name": "Variant D - Progressive Bend",
        "servo": [90, 75, 70, 78, 90],
        "description": "Shoulder=75°, Elbow=70°, Wrist1=78° (smooth progressive bend)"
    }
]


def create_chess_board(board_center_x, board_center_y, table_height):
    """Create chess board and table."""
    board_size = 0.2 * BOARD_SCALE
    board_thickness = 0.01
    
    # Table
    table_collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.6, 0.4, table_height / 2])
    table_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.6, 0.4, table_height / 2], rgbaColor=[0.6, 0.4, 0.2, 1])
    table_id = p.createMultiBody(0, table_collision, table_visual, [board_center_x, board_center_y, table_height / 2])
    
    # Chessboard
    board_collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[board_size / 2, board_size / 2, board_thickness / 2])
    board_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[board_size / 2, board_size / 2, board_thickness / 2], rgbaColor=[0.9, 0.9, 0.9, 1])
    board_id = p.createMultiBody(0, board_collision, board_visual, [board_center_x, board_center_y, table_height + board_thickness / 2])
    
    return table_id, board_id


def render_pose_variant(variant, output_path):
    """Render a pose variant and save as JPG."""
    print(f"\nRendering: {variant['name']}")
    print(f"  {variant['description']}")
    print(f"  Servo angles: {variant['servo']}")
    
    # Convert to radians
    servo_angles = variant['servo']
    radians = [(s - 90) * np.pi / 180 for s in servo_angles]
    print(f"  Radians: {[f'{r:.3f}' for r in radians]}")
    
    # Connect to PyBullet DIRECT mode (no GUI)
    physics_client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(0.01)
    
    # Load ground and robot
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(
        ROBOT_URDF,
        basePosition=[0, 0, 0],
        baseOrientation=p.getQuaternionFromEuler([0, 0, ROBOT_BASE_ROTATION]),
        useFixedBase=True
    )
    
    # Get joint indices
    joint_indices = []
    for i in range(p.getNumJoints(robot_id)):
        joint_info = p.getJointInfo(robot_id, i)
        if joint_info[2] == p.JOINT_REVOLUTE:
            joint_indices.append(i)
    
    # Set joint positions
    num_joints_to_set = min(len(radians), len(joint_indices))
    for i in range(num_joints_to_set):
        p.resetJointState(robot_id, joint_indices[i], radians[i])
    
    # Create chess board
    create_chess_board(BOARD_X, BOARD_Y, TABLE_HEIGHT)
    
    # Stabilize
    for _ in range(100):
        p.stepSimulation()
    
    # Configure camera for rendering
    view_matrix = p.computeViewMatrix(
        cameraEyePosition=[0.5, 0.5, 0.4],
        cameraTargetPosition=[0.2, 0, 0.2],
        cameraUpVector=[0, 0, 1]
    )
    
    projection_matrix = p.computeProjectionMatrixFOV(
        fov=60,
        aspect=1.33,
        nearVal=0.1,
        farVal=3.0
    )
    
    # Capture image
    width, height = 800, 600
    img_data = p.getCameraImage(
        width, height,
        view_matrix,
        projection_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL
    )
    
    # Save image
    import cv2
    rgb_array = np.array(img_data[2], dtype=np.uint8).reshape((height, width, 4))
    rgb_array = rgb_array[:, :, :3]  # Remove alpha channel
    rgb_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    
    cv2.imwrite(str(output_path), rgb_array)
    print(f"  ✓ Saved to: {output_path}")
    
    # Disconnect
    p.disconnect()


def main():
    """Render all variants."""
    print("="*70)
    print("FORWARD-BENDING POSE VARIANTS")
    print("="*70)
    print("\nConfiguration:")
    print("  - Base: 90° (neutral)")
    print("  - All joints bend forward/downward in same direction")
    print("  - Camera ends up above the arm")
    print("\n" + "="*70)
    
    for i, variant in enumerate(variants, 1):
        output_file = OUTPUT_DIR / f"variant_{chr(64+i)}_forward_bend.jpg"
        render_pose_variant(variant, output_file)
    
    print("\n" + "="*70)
    print(f"✓ All variants rendered!")
    print(f"✓ Images saved to: {OUTPUT_DIR}")
    print("="*70)
    
    # Print summary
    print("\n📸 RENDERED IMAGES:")
    for i, variant in enumerate(variants, 1):
        output_file = OUTPUT_DIR / f"variant_{chr(64+i)}_forward_bend.jpg"
        print(f"  {i}. {variant['name']}")
        print(f"     File: {output_file.name}")
        print(f"     Angles: {variant['servo']}")
        print()


if __name__ == '__main__':
    main()

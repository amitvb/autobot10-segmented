"""
Chess Board Viewing Environment V2

Train arm to view the chessboard with:
1. Board detection using YOLOv4-tiny chess-board-detector
2. Reward for board detection + square aspect ratio
3. Horizontal wrist constraint (gripper not in view)
4. FOV = 50 degrees (matching real camera)
5. Base rotation -90° to +90°

Uses chess-board-detector (https://github.com/dimasikson/chess-board-detector)
"""

import numpy as np
import pybullet as p
import pybullet_data
import cv2
from pathlib import Path
import sys
import gymnasium as gym
from gymnasium import spaces

# Configuration constants
PROJECT_ROOT = Path(__file__).parent
ROBOT_URDF = str(PROJECT_ROOT / "urdf" / "dofbot.urdf")
CAMERA_FOV = 50  # Matching real camera (~38-50 degrees)
BOARD_SCALE = 0.8  # 80% of original size

# Board position randomization
# X = distance from robot base (arm base ~26cm, board ~26cm, so min 0.28 keeps them apart)
BOARD_X_RANGE = (0.28, 0.38)
BOARD_Y_RANGE = (-0.08, 0.08)

# Chess pieces paths
CHESS_DIR = PROJECT_ROOT / "assets" / "chess_pieces"
OBJ_DIR = CHESS_DIR / "OBJ"
TEXTURES_DIR = CHESS_DIR / "Textures"

# Robot base rotation (-90° = facing right, camera points toward +X where board is)
ROBOT_BASE_ROTATION = -np.pi / 2  # -90 degrees

# Detector paths
DETECTOR_DIR = Path(__file__).parent / "chess-board-detector"
WEIGHTS_PATH = DETECTOR_DIR / "YOLO_files" / "yolov4-tiny-obj_best.weights"
CFG_PATH = DETECTOR_DIR / "YOLO_files" / "yolov4-tiny-obj.cfg"
CLASSES_PATH = DETECTOR_DIR / "YOLO_files" / "obj.names"


class ChessBoardDetector:
    """YOLOv4-tiny based chessboard detector."""
    
    def __init__(self):
        print("Loading YOLOv4-tiny chessboard detector...")
        self.net = cv2.dnn.readNet(str(WEIGHTS_PATH), str(CFG_PATH))
        
        # Use CPU backend (CUDA DNN requires special OpenCV build)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        print("  Using CPU backend")
        
        with open(CLASSES_PATH, "r") as f:
            self.classes = [line.strip() for line in f.readlines()]
        
        layer_names = self.net.getLayerNames()
        try:
            self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        except:
            self.output_layers = [layer_names[i[0] - 1] for i in self.net.getUnconnectedOutLayers()]
        
        print(f"  Loaded. Classes: {self.classes}")
    
    def detect(self, image, conf_threshold=0.25):
        """Detect chessboard in image. Returns list of detections.
        
        Uses same preprocessing as original chess-board-detector:
        - Resize to 128x128
        - Apply Canny edge detection
        - This model was trained on edge images, not raw images
        """
        height, width = image.shape[:2]
        
        # Preprocess like original detector (trained on Canny edges)
        d = 128
        frame = cv2.resize(image, (d, d), interpolation=cv2.INTER_AREA)
        frame = cv2.Canny(frame, d, d)
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        
        # Create blob
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (d, d), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)
        
        boxes = []
        confidences = []
        class_ids = []
        
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > conf_threshold:
                    # Detection is in 128x128 space, scale to original image
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width * 1.2)  # 20% expansion like original
                    h = int(detection[3] * height * 1.2)
                    # NOTE: Do NOT force square - keep actual w,h for aspect ratio
                    
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        # Non-max suppression
        detections = []
        if boxes:
            indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, 0.4)
            if len(indices) > 0:
                indices = indices.flatten() if hasattr(indices, 'flatten') else [i[0] for i in indices]
                for i in indices:
                    x, y, w, h = boxes[i]
                    detections.append({
                        'bbox': (x, y, w, h),
                        'confidence': confidences[i],
                        'class': self.classes[class_ids[i]] if class_ids[i] < len(self.classes) else 'unknown'
                    })
        
        return detections


class ChessBoardEnvV2(gym.Env):
    """
    Environment for training arm to view chessboard.
    Uses YOLOv4-tiny chess-board-detector for board detection.
    
    V2 Changes:
    - FOV = 50 degrees (matching real camera)
    - Board detection reward (not piece detection)
    - Aspect ratio reward (square = top-down view)
    - Horizontal wrist constraint
    - Base rotation -90° to +90°
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    def __init__(
        self,
        render_mode=None,
        max_episode_steps=150,
        action_scale=0.15,
        image_width=400,
        image_height=400,
        exploration_noise=0.0,  # Add noise to actions for exploration
        random_init=True,  # Randomize initial joint positions
        fixed_init_pose=None,  # Fixed starting pose (overrides random_init if set)
        custom_detector=None,  # Optional custom detector (must have detect() method)
        lock_wrist_horizontal=False,  # Lock wrist pitch (joint 3) at 0 for entire episode
        progressive_penalty=False,  # Enable progressive penalty for no detection
        stagnation_penalty=False,  # Penalize staying still without improvement
        horizon_penalty=False,  # V9: Penalize staring at horizon with no detection
        coverage_improvement_reward=False,  # V9: Reward for improving coverage after classification
        disable_wrist_penalty=False,  # V9: Disable wrist horizontal constraint penalty
        search_then_reward=False,  # V9: Penalize until chessboard detected, then apply rewards
        floor_solid_gray=False,
    ):
        super().__init__()
        
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.action_scale = action_scale
        self.image_width = image_width
        self.image_height = image_height
        self.exploration_noise = exploration_noise
        self.random_init = random_init
        self.fixed_init_pose = np.array(fixed_init_pose) if fixed_init_pose is not None else None
        self.fixed_pose_interval = 0  # Use fixed pose every N episodes (0 = disabled)
        self.episode_count = 0  # Track episode number
        self.lock_wrist_horizontal = lock_wrist_horizontal  # Lock joint 3 at 0
        self.progressive_penalty = progressive_penalty  # Increasing penalty for no detection
        self.stagnation_penalty = stagnation_penalty  # Penalty for not moving/improving
        self.horizon_penalty = horizon_penalty  # V9: Penalize staring at horizon
        self.coverage_improvement_reward = coverage_improvement_reward  # V9: Reward coverage improvement
        self.disable_wrist_penalty = disable_wrist_penalty  # V9: Disable wrist constraint penalty
        self.search_then_reward = search_then_reward  # V9: Penalize until detected, then reward
        self.floor_solid_gray = floor_solid_gray
        
        # Joint limits (5 DOF) - match URDF limits
        # All joints: -90° to +90° (matching physical hardware servo range: 0° to 180°, centered at 90°)
        # Joint 0: Base rotation
        # Joint 1: Shoulder
        # Joint 2: Elbow
        # Joint 3: Wrist pitch
        # Joint 4: Wrist roll
        self.joint_lower_limits = np.array([-np.pi/2, -np.pi/2, -np.pi/2, -np.pi/2, -np.pi/2])
        self.joint_upper_limits = np.array([np.pi/2, np.pi/2, np.pi/2, np.pi/2, np.pi/2])
        
        # Wrist constraint: keep joint 3 (wrist pitch) near horizontal
        # This keeps the gripper pointing forward/down, not into camera view
        self.wrist_horizontal_target = 0.0  # Target angle for horizontal wrist
        self.wrist_constraint_weight = 5.0  # Penalty weight
        
        # Anti-folding: penalize when arm folds back on itself
        # "Folded back" = camera pointing toward robot base (backward/down)
        # This happens when shoulder + elbow are BOTH high (arm bent back)
        # We want to penalize when the camera Z-axis points toward the base
        self.folding_penalty_weight = 50.0  # Penalty for folded poses
        
        # Action space: 5 joint velocities
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(5,), dtype=np.float32
        )
        
        # Observation space: joint positions + velocities + segmentation features
        # 10D joints + 10D segmentation = 20D total
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(20,), dtype=np.float32
        )
        
        # Initialize
        self.physics_client = None
        self.plane_id = None
        self.robot_id = None
        self.camera_link_index = None
        self.camera_lens_index = None
        
        # Load board detector (use custom if provided)
        if custom_detector is not None:
            self.board_detector = custom_detector
        else:
            self.board_detector = ChessBoardDetector()
        
        # State
        self.current_joint_positions = np.zeros(5)
        self.current_step = 0
        self.episode_reward = 0.0
        self.last_camera_image = None
        self.last_detection = None
        
        # Reward tracking
        self._best_confidence = 0.0
        self._best_aspect = 0.0
        self._detection_streak = 0
        self._success_given = False
        
        # Stagnation tracking
        self._steps_without_detection = 0
        self._steps_without_improvement = 0
        self._last_positions = None
        self._last_best_score = 0.0  # Combined score for improvement tracking
        
        # V9: Coverage improvement tracking
        self._best_coverage = 0.0
        self._steps_at_horizon = 0  # Track consecutive steps looking at horizon
        self._chessboard_found_in_episode = False  # V9: Track if chessboard was ever found
    
    def reset(self, seed=None, options=None):
        """Reset environment."""
        super().reset(seed=seed)
        
        # Reset state
        self._best_confidence = 0.0
        self._best_aspect = 0.0
        self._detection_streak = 0
        self._success_given = False
        
        # Reset stagnation tracking
        self._steps_without_detection = 0
        self._steps_without_improvement = 0
        self._last_positions = None
        self._last_best_score = 0.0
        self.current_step = 0
        self.episode_reward = 0.0
        
        # V9: Reset coverage improvement tracking
        self._best_coverage = 0.0
        self._steps_at_horizon = 0
        self._chessboard_found_in_episode = False
        
        # Close existing connection
        if self.physics_client is not None:
            p.disconnect(self.physics_client)
        
        # Initialize PyBullet
        if self.render_mode == "human":
            self.physics_client = p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        else:
            self.physics_client = p.connect(p.DIRECT)
        
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        
        # Load environment
        self.plane_id = p.loadURDF("plane.urdf")
        if self.floor_solid_gray:
            # Remove texture and set solid gray color
            p.changeVisualShape(self.plane_id, -1, rgbaColor=[0.85, 0.85, 0.85, 1.0], textureUniqueId=-1)
        
        # Load table
        table_urdf = PROJECT_ROOT / "assets" / "table.urdf"
        self.table_id = p.loadURDF(str(table_urdf), [0, 0, -0.025], useFixedBase=True)
        
        # Load robot with -90° base rotation
        base_orientation = p.getQuaternionFromEuler([0, 0, ROBOT_BASE_ROTATION])
        self.robot_id = p.loadURDF(ROBOT_URDF, [0, 0, 0.05], base_orientation, useFixedBase=True)
        
        # Find camera links
        self.camera_link_index = None
        self.camera_lens_index = None
        for i in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, i)
            link_name = info[12].decode('utf-8')
            if link_name == 'camera':
                self.camera_link_index = i
            elif link_name == 'camera_lens':
                self.camera_lens_index = i
        
        # Set initial joint positions
        # Check if this episode should use fixed pose (every N episodes)
        use_fixed = (self.fixed_pose_interval > 0 and 
                     self.fixed_init_pose is not None and 
                     self.episode_count % self.fixed_pose_interval == 0)
        
        if use_fixed:
            # Use specified fixed pose for this episode
            self.current_joint_positions = self.fixed_init_pose.copy()
        elif self.random_init:
            # Randomize initial pose across full joint range for better exploration
            self.current_joint_positions = np.array([
                np.random.uniform(self.joint_lower_limits[0], self.joint_upper_limits[0]),  # Base
                np.random.uniform(self.joint_lower_limits[1], self.joint_upper_limits[1]),  # Shoulder
                np.random.uniform(self.joint_lower_limits[2], self.joint_upper_limits[2]),  # Elbow
                np.random.uniform(self.joint_lower_limits[3], self.joint_upper_limits[3]),  # Wrist pitch
                np.random.uniform(self.joint_lower_limits[4], self.joint_upper_limits[4]),  # Wrist roll
            ])
        elif self.fixed_init_pose is not None:
            # Always use fixed pose (old behavior)
            self.current_joint_positions = self.fixed_init_pose.copy()
        else:
            # Default starting pose
            self.current_joint_positions = np.array([0.0, 0.8, 0.6, 0.4, 0.0])
        
        # Increment episode counter
        self.episode_count += 1
        self._set_joint_positions(self.current_joint_positions)
        
        # Stabilize
        for _ in range(100):
            p.stepSimulation()
        
        # Create chess board
        board_x = np.random.uniform(BOARD_X_RANGE[0], BOARD_X_RANGE[1])
        board_y = np.random.uniform(BOARD_Y_RANGE[0], BOARD_Y_RANGE[1])
        self._create_chess_board(board_x, board_y, 0.05)
        
        # Enable shadows
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, shadowMapResolution=4096)
        
        observation = self._get_observation()
        info = {}
        
        return observation, info
    
    def _set_joint_positions(self, positions):
        """Set robot joint positions."""
        for i, pos in enumerate(positions):
            p.resetJointState(self.robot_id, i, pos)
    
    def _create_chess_board(self, board_center_x, board_center_y, table_height):
        """Create chess board with checkerboard pattern."""
        board_scale = 0.8 * 0.6  # 60% of original = 0.48
        board_size = 0.55 * board_scale  # ~26cm total (0.264m)
        square_size = board_size / 8
        board_thickness = 0.01
        
        # Board base
        board_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[board_size/2 + 0.01, board_size/2 + 0.01, board_thickness/2],
            rgbaColor=[0.45, 0.28, 0.15, 1.0]
        )
        p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=board_visual,
            basePosition=[board_center_x, board_center_y, table_height + board_thickness/2]
        )
        
        # Checkerboard squares
        light_color = [0.95, 0.85, 0.7, 1.0]
        dark_color = [0.4, 0.25, 0.15, 1.0]
        
        for row in range(8):
            for col in range(8):
                is_light = (row + col) % 2 == 0
                color = light_color if is_light else dark_color
                
                x = board_center_x - board_size/2 + square_size/2 + col * square_size
                y = board_center_y - board_size/2 + square_size/2 + row * square_size
                z = table_height + board_thickness + 0.001
                
                square_visual = p.createVisualShape(
                    p.GEOM_BOX,
                    halfExtents=[square_size/2 - 0.0005, square_size/2 - 0.0005, 0.001],
                    rgbaColor=color
                )
                p.createMultiBody(
                    baseMass=0,
                    baseVisualShapeIndex=square_visual,
                    basePosition=[x, y, z]
                )
        
        # Store board info
        self.board_center = (board_center_x, board_center_y)
        self.board_size = board_size
        
        # Place chess pieces
        self._place_chess_pieces(board_center_x, board_center_y, table_height, board_size, square_size)
    
    def _load_chess_piece(self, name, obj_file, position, scale, is_black):
        """Load a chess piece from OBJ file with texture and upright orientation."""
        obj_path = OBJ_DIR / obj_file
        
        if not obj_path.exists():
            return None
        
        # Select texture based on piece color
        if is_black:
            texture_file = TEXTURES_DIR / "TEX_WoodenChessPiece_DiffuseDark.png"
        else:
            texture_file = TEXTURES_DIR / "TEX_WoodenChessPiece_DiffuseBright.png"
        
        # Orientation: +90 degrees around X axis to stand upright
        # OBJ models have Y-up, PyBullet uses Z-up
        upright_orientation = p.getQuaternionFromEuler([np.pi/2, 0, 0])
        
        try:
            visual_id = p.createVisualShape(
                p.GEOM_MESH,
                fileName=str(obj_path),
                meshScale=[scale, scale, scale],
                rgbaColor=[1.0, 1.0, 1.0, 1.0]  # White base for texture
            )
            
            collision_id = p.createCollisionShape(
                p.GEOM_MESH,
                fileName=str(obj_path),
                meshScale=[scale, scale, scale]
            )
            
            piece_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=collision_id,
                baseVisualShapeIndex=visual_id,
                basePosition=position,
                baseOrientation=upright_orientation  # Stand upright!
            )
            
            # Apply texture
            if texture_file.exists():
                texture_id = p.loadTexture(str(texture_file))
                p.changeVisualShape(piece_id, -1, textureUniqueId=texture_id)
            
            return piece_id
        except:
            return None
    
    def _place_chess_pieces(self, board_center_x, board_center_y, table_height, board_size, square_size):
        """Place chess pieces on the board in starting positions."""
        board_thickness = 0.01
        piece_z = table_height + board_thickness + 0.002  # Just above board surface
        piece_scale = 0.8 * 0.6  # 60% of original = 0.48 to fit smaller board
        
        def board_pos(file, rank):
            """Convert file (0-7) and rank (0-7) to world position.
            Rank 0 = closest to robot (white side)
            Rank 7 = far from robot (black side)
            """
            x = board_center_x - board_size/2 + square_size/2 + rank * square_size
            y = board_center_y - board_size/2 + square_size/2 + file * square_size
            return [x, y, piece_z]
        
        # WHITE pieces on ranks 0-1
        white_back = [
            ("GEO_WhiteRook_02.obj", 0), ("GEO_WhiteKnight_02.obj", 1),
            ("GEO_WhiteBishop_02.obj", 2), ("GEO_WhiteQueen.obj", 3),
            ("GEO_WhiteKing.obj", 4), ("GEO_WhiteBishop_02.obj", 5),
            ("GEO_WhiteKnight_02.obj", 6), ("GEO_WhiteRook_02.obj", 7)
        ]
        
        for obj_file, file_idx in white_back:
            pos = board_pos(file_idx, 0)
            self._load_chess_piece(f"white_{file_idx}", obj_file, pos, piece_scale, False)
        
        # White pawns
        for file_idx in range(8):
            pos = board_pos(file_idx, 1)
            self._load_chess_piece(f"white_pawn_{file_idx}", "GEO_WhitePawn_08.obj", pos, piece_scale, False)
        
        # BLACK pieces on ranks 6-7
        for file_idx in range(8):
            pos = board_pos(file_idx, 6)
            self._load_chess_piece(f"black_pawn_{file_idx}", "GEO_BlackPawn_01.obj", pos, piece_scale, True)
        
        black_back = [
            ("GEO_BlackRook_01.obj", 0), ("GEO_BlackKnight_01.obj", 1),
            ("GEO_BlackBishop_01.obj", 2), ("GEO_BlackQueen.obj", 3),
            ("GEO_BlackKing.obj", 4), ("GEO_BlackBishop_01.obj", 5),
            ("GEO_BlackKnight_01.obj", 6), ("GEO_BlackRook_01.obj", 7)
        ]
        
        for obj_file, file_idx in black_back:
            pos = board_pos(file_idx, 7)
            self._load_chess_piece(f"black_{file_idx}", obj_file, pos, piece_scale, True)
    
    def _capture_camera_image(self):
        """Capture camera image with FOV=50."""
        if self.camera_link_index is None:
            return np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)
        
        link_state = p.getLinkState(self.robot_id, self.camera_link_index)
        camera_orn = link_state[5]
        
        rot_matrix = np.array(p.getMatrixFromQuaternion(camera_orn)).reshape(3, 3)
        forward = rot_matrix[:, 2]  # +Z
        up = -rot_matrix[:, 1]      # -Y
        
        # Use lens position
        if self.camera_lens_index is not None:
            lens_state = p.getLinkState(self.robot_id, self.camera_lens_index)
            eye_pos = np.array(lens_state[4])
        else:
            eye_pos = np.array(link_state[4])
        
        target = eye_pos + forward * 0.5
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=eye_pos.tolist(),
            cameraTargetPosition=target.tolist(),
            cameraUpVector=up.tolist()
        )
        
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=CAMERA_FOV,  # 50 degrees
            aspect=self.image_width / self.image_height,
            nearVal=0.01,
            farVal=5.0
        )
        
        img_arr = p.getCameraImage(
            width=self.image_width,
            height=self.image_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        
        rgb = np.array(img_arr[2]).reshape(self.image_height, self.image_width, 4)[:, :, :3]
        return rgb.astype(np.uint8)
    
    def _get_observation(self):
        """Get observation: joint positions, velocities, and segmentation features."""
        positions = []
        velocities = []
        for i in range(5):
            state = p.getJointState(self.robot_id, i, physicsClientId=self.physics_client)
            positions.append(state[0])
            velocities.append(state[1])
        
        # Get segmentation features (10D)
        seg_features = self._extract_segmentation_features()
        
        # Concatenate: [positions(5), velocities(5), seg_features(10)] = 20D
        return np.concatenate([positions, velocities, seg_features]).astype(np.float32)
    
    def _extract_segmentation_features(self):
        """Extract 10D segmentation features from last detection.
        
        Features:
            [0] coverage (0-1)
            [1] centroid_x (-1 to 1)
            [2] centroid_y (-1 to 1)
            [3] bbox_width (0-1)
            [4] bbox_height (0-1)
            [5] confidence (0-1)
            [6] edge_cut_left (0 or 1)
            [7] edge_cut_right (0 or 1)
            [8] edge_cut_top (0 or 1)
            [9] edge_cut_bottom (0 or 1)
        """
        features = np.zeros(10, dtype=np.float32)
        
        # Check if we have a detection
        if self.last_detection is None or self.last_detection.get('bbox') is None:
            return features  # All zeros = no detection
        
        detection = self.last_detection
        x, y, w, h = detection['bbox']
        
        # Feature 0: Coverage (0-1)
        features[0] = np.clip(detection.get('coverage', 0.0) / 100.0, 0.0, 1.0)
        
        # Features 1-2: Centroid (-1 to 1)
        cx = (x + w/2) / self.image_width * 2 - 1
        cy = (y + h/2) / self.image_height * 2 - 1
        features[1] = np.clip(cx, -1.0, 1.0)
        features[2] = np.clip(cy, -1.0, 1.0)
        
        # Features 3-4: Bbox size (0-1)
        features[3] = np.clip(w / self.image_width, 0.0, 1.0)
        features[4] = np.clip(h / self.image_height, 0.0, 1.0)
        
        # Feature 5: Confidence (0-1)
        features[5] = np.clip(detection.get('confidence', 0.0), 0.0, 1.0)
        
        # Features 6-9: Edge cut flags (binary)
        edges_cut = detection.get('edges_cut', [])
        features[6] = 1.0 if 'left' in edges_cut else 0.0
        features[7] = 1.0 if 'right' in edges_cut else 0.0
        features[8] = 1.0 if 'top' in edges_cut else 0.0
        features[9] = 1.0 if 'bottom' in edges_cut else 0.0
        
        return features
    
    def _check_upside_down(self):
        """Check if camera view is upside-down based on camera orientation."""
        if self.camera_link_index is None:
            return False
        
        link_state = p.getLinkState(self.robot_id, self.camera_link_index)
        camera_orn = link_state[5]
        
        # Get rotation matrix
        rot_matrix = np.array(p.getMatrixFromQuaternion(camera_orn)).reshape(3, 3)
        
        # Camera up vector in world frame (local -Y becomes world up)
        up_vector = -rot_matrix[:, 1]
        
        # If up vector has negative Z component (pointing down), view is upside-down
        # Normal view: camera up should point roughly upward (positive Z)
        is_upside_down = up_vector[2] < -0.3  # Threshold for upside-down
        
        return is_upside_down
    
    def _check_valid_viewing_pose(self):
        """Check if camera is in a valid pose to view the chessboard.
        
        Invalid poses (likely seeing own hardware):
        - Camera too close to robot base
        - Camera pointing backward (toward base)
        - Camera too low
        - Camera pointing mostly upward
        
        Returns:
            (is_valid, penalty_score): bool and penalty severity 0-1
        """
        if self.robot_id is None or self.camera_link_index is None:
            return True, 0.0
        
        # Get camera position and orientation
        link_state = p.getLinkState(self.robot_id, self.camera_link_index)
        camera_pos = np.array(link_state[4])  # World position
        camera_orn = link_state[5]  # Quaternion
        
        # Get rotation matrix
        rot_matrix = np.array(p.getMatrixFromQuaternion(camera_orn)).reshape(3, 3)
        
        # Camera forward direction (local -Z in camera frame)
        forward = -rot_matrix[:, 2]
        
        # Robot base position
        base_pos = np.array([0.0, 0.0, 0.0])
        
        # Check various invalid conditions
        camera_height = camera_pos[2]
        dist_from_base_xy = np.linalg.norm(camera_pos[:2] - base_pos[:2])
        
        # Vector from camera to base
        to_base = base_pos - camera_pos
        to_base_norm = to_base / (np.linalg.norm(to_base) + 1e-6)
        pointing_at_base = np.dot(forward, to_base_norm)
        
        # Check if camera is pointing upward (Z component of forward)
        pointing_up = forward[2] > 0.3  # Camera looking up
        
        # Invalid conditions with severity scores
        penalty = 0.0
        
        # 1. Camera too close to base (likely seeing own arm)
        if dist_from_base_xy < 0.15:
            penalty = max(penalty, 1.0 - dist_from_base_xy / 0.15)
        
        # 2. Camera too low (likely folded)
        if camera_height < 0.15:
            penalty = max(penalty, 1.0 - camera_height / 0.15)
        
        # 3. Camera pointing toward base
        if pointing_at_base > 0.2:
            penalty = max(penalty, pointing_at_base)
        
        # 4. Camera pointing upward (can't see table)
        if pointing_up:
            penalty = max(penalty, forward[2])
        
        is_valid = penalty < 0.3  # Allow some tolerance
        
        return is_valid, penalty
    
    def step(self, action):
        """Step environment."""
        # Add exploration noise if configured
        if self.exploration_noise > 0:
            noise = np.random.normal(0, self.exploration_noise, size=action.shape)
            action = action + noise
        
        action = np.clip(action, -1.0, 1.0) * self.action_scale
        
        # Lock wrist horizontal if enabled (zero out joint 3 action)
        if self.lock_wrist_horizontal:
            action[3] = 0.0
        
        new_positions = self.current_joint_positions + action
        new_positions = np.clip(new_positions, self.joint_lower_limits, self.joint_upper_limits)
        
        # Force wrist to stay at 0 if locked
        if self.lock_wrist_horizontal:
            new_positions[3] = 0.0
        
        self._set_joint_positions(new_positions)
        
        for _ in range(10):
            p.stepSimulation()
        
        self.current_joint_positions = new_positions
        self.current_step += 1
        
        # Capture image and detect board
        image = self._capture_camera_image()
        self.last_camera_image = image
        
        # Convert to BGR for detector
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        detections = self.board_detector.detect(image_bgr, conf_threshold=0.20)
        self.last_detection = detections[0] if detections else None
        
        # Calculate reward
        reward, info = self._calculate_reward(action)
        self.episode_reward += reward
        
        # Termination
        terminated = self._success_given
        truncated = self.current_step >= self.max_episode_steps
        
        observation = self._get_observation()
        info['episode_reward'] = self.episode_reward
        
        return observation, reward, terminated, truncated, info
    
    def _calculate_reward(self, action):
        """Calculate reward based on board detection and aspect ratio."""
        reward = 0.0
        info = {}
        
        # Check if camera is in valid viewing pose (needed for detection logic)
        is_valid_pose, pose_penalty = self._check_valid_viewing_pose()
        info['valid_pose'] = is_valid_pose
        info['pose_penalty_score'] = pose_penalty
        
        # Check if chessboard is detected this step
        # For search_then_reward mode, check detection regardless of pose validity
        # (we want to transition to reward phase as soon as board is found)
        chessboard_detected_now = False
        if self.last_detection is not None:
            det = self.last_detection
            chessboard_present = det.get('chessboard_present', det['bbox'] is not None)
            has_bbox = det['bbox'] is not None
            chessboard_detected_now = chessboard_present and has_bbox
        
        # Update episode-level tracking
        if chessboard_detected_now:
            self._chessboard_found_in_episode = True
        
        info['chessboard_found_in_episode'] = self._chessboard_found_in_episode
        
        # === V9: Search-then-reward mode ===
        if self.search_then_reward and not self._chessboard_found_in_episode:
            # SEARCH PHASE: Constant penalty + reward shaping for looking down
            search_penalty = -2.0  # Constant penalty per step
            reward = search_penalty
            info['search_penalty'] = search_penalty
            
            # Reward shaping: give small positive reward for camera pointing downward
            # The chessboard is on the table, so looking down is good
            camera_link_state = p.getLinkState(self.robot_id, self.camera_link_index, physicsClientId=self.physics_client)
            cam_orn = camera_link_state[1]  # Quaternion
            cam_rot = np.array(p.getMatrixFromQuaternion(cam_orn)).reshape(3, 3)
            cam_z = cam_rot[:, 2]  # Camera forward direction
            
            # cam_z[2] < 0 means pointing down, cam_z[2] > 0 means pointing up
            # Reward for pointing down (negative Z component)
            downward_component = -cam_z[2]  # Positive when looking down
            if downward_component > 0:
                # Scale: looking straight down (1.0) gives +1.0 reward
                looking_down_reward = 1.0 * downward_component
                reward += looking_down_reward
                info['looking_down_reward'] = looking_down_reward
            else:
                info['looking_down_reward'] = 0.0
            
            info['camera_z_component'] = cam_z[2]
            info['mode'] = 'searching'
            info['time_penalty'] = 0.0
            info['wrist_penalty'] = 0.0
            info['pose_penalty'] = 0.0
            info['board_detected'] = False
            info['confidence'] = 0.0
            info['aspect_ratio'] = 0.0
            info['total_reward'] = reward
            return reward, info
        
        # === REWARD PHASE: Simplified reward calculation ===
        # Only coverage incentive and upside-down penalty
        info['mode'] = 'rewarding'
        
        # SIMPLIFIED REWARD: Only coverage and upside-down penalty
        if self.last_detection is not None:
            det = self.last_detection
            has_bbox = det.get('bbox') is not None
            
            if has_bbox:
                x, y, w, h = det['bbox']
                info['board_detected'] = True
                
                # Coverage reward
                # Use detector's coverage if available (segmentation model returns 0-100)
                if 'coverage' in det:
                    # Convert 0-100 to 0-1
                    coverage = det['coverage'] / 100.0
                else:
                    # Fallback to bbox area
                    coverage = (w * h) / (self.image_width * self.image_height)
                
                # EXPONENTIAL scaling: heavily favor high coverage
                # coverage^2.5 * 300: 50% = 53, 70% = 123, 85% = 199, 95% = 276
                coverage_reward = 300.0 * (coverage ** 2.5)
                reward += coverage_reward
                info['coverage'] = coverage
                info['coverage_reward'] = coverage_reward
                
                # HIGH COVERAGE MILESTONE BONUSES
                # These create strong attractors at high coverage levels
                if coverage >= 0.95:  # 95%+ = nearly full board visible
                    reward += 200.0
                    info['high_coverage_bonus'] = 200.0
                elif coverage >= 0.85:  # 85%+ = excellent coverage
                    reward += 100.0
                    info['high_coverage_bonus'] = 100.0
                elif coverage >= 0.70:  # 70%+ = good coverage
                    reward += 50.0
                    info['high_coverage_bonus'] = 50.0
                else:
                    info['high_coverage_bonus'] = 0.0
                
                # Coverage improvement bonus
                if coverage > self._best_coverage:
                    improvement = coverage - self._best_coverage
                    coverage_improvement_bonus = 50.0 * improvement
                    reward += coverage_improvement_bonus
                    info['coverage_improvement_bonus'] = coverage_improvement_bonus
                    self._best_coverage = coverage
                else:
                    info['coverage_improvement_bonus'] = 0.0
                
                # Upside-down penalty: check camera orientation
                is_upside_down = self._check_upside_down()
                if is_upside_down:
                    reward -= 150.0
                    info['upside_down_penalty'] = -150.0
                else:
                    info['upside_down_penalty'] = 0.0
                info['is_upside_down'] = is_upside_down
            else:
                info['board_detected'] = False
        else:
            info['board_detected'] = False
        
        info['total_reward'] = reward
        return reward, info
    
    def render(self):
        """Render environment."""
        if self.render_mode == "rgb_array":
            return self._capture_camera_image()
        return None
    
    def close(self):
        """Close environment."""
        if self.physics_client is not None:
            p.disconnect(self.physics_client)
            self.physics_client = None
    
    def get_camera_image_with_detection(self):
        """Get camera image with detection box drawn."""
        image = self.last_camera_image.copy() if self.last_camera_image is not None else self._capture_camera_image()
        
        if self.last_detection is not None:
            det = self.last_detection
            bbox = det.get('bbox')
            
            # Check for two-stage detection format
            chessboard_present = det.get('chessboard_present', bbox is not None)
            cls_conf = det.get('classification_confidence', 0.0)
            
            if bbox is not None:
                x, y, w, h = bbox
                conf = det['confidence']
                
                # Draw bounding box
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Draw confidence
                cv2.putText(image, f"{conf:.2f}", (x, y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Draw aspect ratio
                aspect = min(w, h) / max(w, h) if max(w, h) > 0 else 0
                cv2.putText(image, f"Aspect: {aspect:.2f}", (10, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            elif chessboard_present:
                # Classification says present but no bbox
                cv2.putText(image, f"PRESENT (no bbox) {cls_conf:.2f}", (10, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)  # Orange
            else:
                # Classification says absent
                cv2.putText(image, f"ABSENT {cls_conf:.2f}", (10, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.putText(image, "NO DETECTION", (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        return image


# Register environment
from gymnasium.envs.registration import register

try:
    register(
        id='ChessBoardEnvV2-v0',
        entry_point='chess_board_env_v2:ChessBoardEnvV2',
        max_episode_steps=150,
    )
except:
    pass

"""
Autobot10 V10 Inference Module

Self-contained inference API for deploying trained V10 model to physical robots
or other external systems.
"""

import numpy as np
from pathlib import Path
from stable_baselines3 import SAC

# V10 default starting pose (radians)
# [base, shoulder, elbow, wrist_pitch, wrist_roll]
V10_DEFAULT_STARTING_POSE_RAD = np.array([0.0, 0.8, 0.6, 0.4, 0.0])

# V10 default starting pose (servo angles in degrees)
# Computed from radians: servo_angle = (radians * 180 / π) + 90
V10_DEFAULT_STARTING_POSE_SERVO = np.array([90.0, 135.9, 124.4, 112.9, 90.0, 90.0])

# Autobot8 default starting pose (radians) - 6 DOF
# [base, shoulder, elbow, wrist1, wrist2, gripper]
# From autobot8/src/autobot8/robot.py line 30
AUTOBOT8_DEFAULT_STARTING_POSE_RAD = np.array([0.0, -0.5, 0.8, 0.0, 0.5, 0.0])

# Autobot8 default starting pose (servo angles in degrees)
# Computed from radians: servo_angle = (radians * 180 / π) + 90
AUTOBOT8_DEFAULT_STARTING_POSE_SERVO = np.array([90.0, 61.4, 135.8, 90.0, 118.6, 90.0])

# Sim2Real optimized starting pose (servo angles in degrees)
# Forward-bending pose with camera positioned above chessboard
# [base, shoulder, elbow, wrist1, wrist2, gripper]
SIM2REAL_DEFAULT_STARTING_POSE_SERVO = np.array([90.0, 80.0, 55.0, 30.0, 90.0, 90.0])

# Sim2Real optimized starting pose (radians)
# Computed from servo: radians = (servo - 90) * π / 180
SIM2REAL_DEFAULT_STARTING_POSE_RAD = np.array([0.0, -0.175, -0.611, -1.047, 0.0, 0.0])


class V10Inference:
    """Inference wrapper for autobot10 V10 trained model.
    
    Provides standalone inference without requiring PyBullet simulation environment.
    Suitable for deployment to physical robots or integration with other systems.
    """
    
    def __init__(self, model_path=None):
        """Initialize V10 inference model.
        
        Args:
            model_path: Path to trained SAC model (.zip file).
                       If None, uses default final model path.
        """
        if model_path is None:
            # Default to final trained model
            default_path = Path(__file__).parent / "models" / "v10" / "board_view_v10_final_20251225_164911"
            model_path = str(default_path)
        
        self.model_path = Path(model_path)
        print(f"Loading autobot10 V10 model from: {self.model_path}")
        
        # Load model without environment (policy only)
        self.model = SAC.load(str(self.model_path))
        print("V10 model loaded successfully")
        
        # V10 environment parameters
        self.action_scale = 0.25
        # Hardware-constrained limits: wrist (joint 4) cannot go below 0° on physical DofBot
        self.joint_lower_limits = np.array([-1.57, -0.2, -1.0, -1.2, 0.0])
        self.joint_upper_limits = np.array([1.57, 1.6, 1.4, 1.2, 1.57])
        
        # Initialize velocity tracking
        self.joint_velocities = np.zeros(5)
        
        print("V10 inference ready")
    
    def predict_next_joint_angles(self, current_joint_angles, deterministic=True):
        """Predict next joint angles given current joint state.
        
        Args:
            current_joint_angles: Current joint positions (5D array, radians)
            deterministic: Use deterministic policy (recommended for deployment)
        
        Returns:
            dict with:
                - next_joint_angles: Predicted next joint positions (5D array, radians)
                - action: Raw action from model (5D velocity commands)
                - observation: Observation fed to model (10D: positions + velocities)
                - velocity_command: Scaled velocity command applied
        """
        # Build observation: [positions(5), velocities(5)]
        # Note: For physical robots without velocity sensors,
        # we approximate using previous position changes
        observation = np.concatenate([
            current_joint_angles,
            self.joint_velocities
        ]).astype(np.float32)
        
        # Get action from model
        action, _ = self.model.predict(observation, deterministic=deterministic)
        
        # Action is velocity command, scaled by action_scale
        velocity_command = action * self.action_scale
        
        # Apply soft constraint damping near joint limits to prevent convergence
        # Buffer zone: 0.15 radians (~8.6°) from limits
        buffer_zone = 0.15
        damping_factors = np.ones(5)
        
        for i in range(5):
            # Distance from lower and upper limits
            dist_to_lower = current_joint_angles[i] - self.joint_lower_limits[i]
            dist_to_upper = self.joint_upper_limits[i] - current_joint_angles[i]
            
            # Damp actions pushing toward limits when in buffer zone
            if velocity_command[i] < 0 and dist_to_lower < buffer_zone:
                # Approaching lower limit - damp negative actions
                damping_factors[i] = max(0.1, dist_to_lower / buffer_zone)
            elif velocity_command[i] > 0 and dist_to_upper < buffer_zone:
                # Approaching upper limit - damp positive actions
                damping_factors[i] = max(0.1, dist_to_upper / buffer_zone)
        
        # Apply damping
        velocity_command = velocity_command * damping_factors
        
        # Apply velocity to get new positions (assuming ~0.1s timestep)
        dt = 0.1  # Approximate timestep
        next_joint_angles = current_joint_angles + velocity_command * dt
        
        # Clip to joint limits (hard constraint as final safety)
        next_joint_angles = np.clip(
            next_joint_angles,
            self.joint_lower_limits,
            self.joint_upper_limits
        )
        
        # Update velocity tracking (for next step)
        self.joint_velocities = (next_joint_angles - current_joint_angles) / dt
        
        return {
            'next_joint_angles': next_joint_angles,
            'action': action,
            'observation': observation,
            'velocity_command': velocity_command
        }
    
    def reset_velocities(self):
        """Reset velocity tracking.
        
        Call this at the start of a new sequence/episode.
        """
        self.joint_velocities = np.zeros(5)
    
    @staticmethod
    def convert_servo_to_radians(servo_angles):
        """Convert servo angles (0-180 degrees) to radians centered at 90°.
        
        Conversion for DofBot servos:
        - 90° servo = 0 rad (neutral)
        - 0° servo = -π/2 rad
        - 180° servo = +π/2 rad
        
        Args:
            servo_angles: Array of 6 servo angles [s1, s2, s3, s4, s5, s6] in degrees
        
        Returns:
            Array of 5 joint angles in radians (excludes gripper servo 6)
        """
        # Take first 5 servos (ignore gripper)
        servo_5 = np.array(servo_angles[:5])
        
        # Convert degrees to radians, centered at 90°
        radians = (servo_5 - 90.0) * (np.pi / 180.0)
        
        return radians
    
    @staticmethod
    def convert_radians_to_servo(radians):
        """Convert radians to servo angles (0-180 degrees).
        
        Args:
            radians: Array of 5 joint angles in radians
        
        Returns:
            Array of 6 servo angles in degrees (adds 90° for gripper)
        """
        # Convert radians to degrees, centered at 90°
        servo_5 = (radians * 180.0 / np.pi) + 90.0
        
        # Clip to valid servo range
        servo_5 = np.clip(servo_5, 0, 180)
        
        # Add gripper at 90° (open position)
        servo_6 = np.append(servo_5, 90.0)
        
        return servo_6
    
    @staticmethod
    def get_default_starting_pose(as_servo=True, use_autobot8=False, use_sim2real=False):
        """Get default starting pose.
        
        Args:
            as_servo: If True, return servo angles (degrees).
                     If False, return joint angles (radians).
            use_autobot8: If True, use autobot8's default pose instead of V10's.
            use_sim2real: If True, use optimized sim2real pose (overrides use_autobot8).
        
        Returns:
            Array of joint angles (servo: 6D, radians: 5D or 6D depending on source)
        """
        if use_sim2real:
            if as_servo:
                return SIM2REAL_DEFAULT_STARTING_POSE_SERVO.copy()
            else:
                return SIM2REAL_DEFAULT_STARTING_POSE_RAD.copy()
        elif use_autobot8:
            if as_servo:
                return AUTOBOT8_DEFAULT_STARTING_POSE_SERVO.copy()
            else:
                return AUTOBOT8_DEFAULT_STARTING_POSE_RAD.copy()
        else:
            if as_servo:
                return V10_DEFAULT_STARTING_POSE_SERVO.copy()
            else:
                return V10_DEFAULT_STARTING_POSE_RAD.copy()


class V10SegmentedInference:
    """Inference wrapper for autobot10-segmented V10 trained model with segmentation features.
    
    Uses 20D observation space:
    - 10D joint state: [positions(5), velocities(5)]
    - 10D segmentation features: [coverage, centroid_x, centroid_y, bbox_width, bbox_height,
                                   confidence, edge_left, edge_right, edge_top, edge_bottom]
    
    Provides standalone inference without requiring PyBullet simulation environment.
    Suitable for deployment to physical robots with vision systems.
    """
    
    def __init__(self, model_path=None, image_width=400, image_height=400):
        """Initialize V10-segmented inference model.
        
        Args:
            model_path: Path to trained SAC model (.zip file).
                       If None, uses default final model path.
            image_width: Width of camera image (for normalizing segmentation features)
            image_height: Height of camera image (for normalizing segmentation features)
        """
        if model_path is None:
            # Default to final trained model
            default_path = Path(__file__).parent / "models" / "v10-segmented" / "board_view_v10_final"
            model_path = str(default_path)
        
        self.model_path = Path(model_path)
        print(f"Loading autobot10-segmented V10 model from: {self.model_path}")
        
        # Load model without environment (policy only)
        self.model = SAC.load(str(self.model_path))
        print("V10-segmented model loaded successfully")
        
        # V10 environment parameters
        self.action_scale = 0.25
        # Hardware-constrained limits: wrist (joint 4) cannot go below 0° on physical DofBot
        self.joint_lower_limits = np.array([-1.57, -0.2, -1.0, -1.2, 0.0])
        self.joint_upper_limits = np.array([1.57, 1.6, 1.4, 1.2, 1.57])
        
        # Image dimensions for feature normalization
        self.image_width = image_width
        self.image_height = image_height
        
        # Initialize velocity tracking
        self.joint_velocities = np.zeros(5)
        
        print("V10-segmented inference ready (20D observation space)")
    
    def extract_segmentation_features(self, detection):
        """Extract 10D segmentation features from detection result.
        
        Args:
            detection: Detection dict from segmentation model with keys:
                      bbox, confidence, coverage, edges_cut, chessboard_present
        
        Returns:
            10D numpy array of normalized segmentation features
        """
        features = np.zeros(10, dtype=np.float32)
        
        # Check if we have a valid detection
        if detection is None or not detection.get('chessboard_present', False) or detection.get('bbox') is None:
            return features  # All zeros = no detection
        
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
    
    def predict_next_joint_angles(self, current_joint_angles, detection=None, deterministic=True):
        """Predict next joint angles given current joint state and vision.
        
        Args:
            current_joint_angles: Current joint positions (5D array, radians)
            detection: Detection dict from segmentation model (optional, uses zeros if None)
            deterministic: Use deterministic policy (recommended for deployment)
        
        Returns:
            dict with:
                - next_joint_angles: Predicted next joint positions (5D array, radians)
                - action: Raw action from model (5D velocity commands)
                - observation: Observation fed to model (20D: joints + segmentation)
                - velocity_command: Scaled velocity command applied
                - segmentation_features: Extracted 10D segmentation features
        """
        # Extract segmentation features
        seg_features = self.extract_segmentation_features(detection)
        
        # Build observation: [positions(5), velocities(5), seg_features(10)] = 20D
        observation = np.concatenate([
            current_joint_angles,
            self.joint_velocities,
            seg_features
        ]).astype(np.float32)
        
        # Get action from model
        action, _ = self.model.predict(observation, deterministic=deterministic)
        
        # Action is velocity command, scaled by action_scale
        velocity_command = action * self.action_scale
        
        # Apply soft constraint damping near joint limits to prevent convergence
        # Buffer zone: 0.15 radians (~8.6°) from limits
        buffer_zone = 0.15
        damping_factors = np.ones(5)
        
        for i in range(5):
            # Distance from lower and upper limits
            dist_to_lower = current_joint_angles[i] - self.joint_lower_limits[i]
            dist_to_upper = self.joint_upper_limits[i] - current_joint_angles[i]
            
            # Damp actions pushing toward limits when in buffer zone
            if velocity_command[i] < 0 and dist_to_lower < buffer_zone:
                # Approaching lower limit - damp negative actions
                damping_factors[i] = max(0.1, dist_to_lower / buffer_zone)
            elif velocity_command[i] > 0 and dist_to_upper < buffer_zone:
                # Approaching upper limit - damp positive actions
                damping_factors[i] = max(0.1, dist_to_upper / buffer_zone)
        
        # Apply damping
        velocity_command = velocity_command * damping_factors
        
        # Apply velocity to get new positions (assuming ~0.1s timestep)
        dt = 0.1  # Approximate timestep
        next_joint_angles = current_joint_angles + velocity_command * dt
        
        # Clip to joint limits (hard constraint as final safety)
        next_joint_angles = np.clip(
            next_joint_angles,
            self.joint_lower_limits,
            self.joint_upper_limits
        )
        
        # Update velocity tracking (for next step)
        self.joint_velocities = (next_joint_angles - current_joint_angles) / dt
        
        return {
            'next_joint_angles': next_joint_angles,
            'action': action,
            'observation': observation,
            'velocity_command': velocity_command,
            'segmentation_features': seg_features,
        }
    
    def reset_velocities(self):
        """Reset velocity tracking.
        
        Call this at the start of a new sequence/episode.
        """
        self.joint_velocities = np.zeros(5)
    
    @staticmethod
    def convert_servo_to_radians(servo_angles):
        """Convert servo angles to radians. Same as V10Inference."""
        return V10Inference.convert_servo_to_radians(servo_angles)
    
    @staticmethod
    def convert_radians_to_servo(radians):
        """Convert radians to servo angles. Same as V10Inference."""
        return V10Inference.convert_radians_to_servo(radians)
    
    @staticmethod
    def get_default_starting_pose(as_servo=True, use_autobot8=False, use_sim2real=False):
        """Get default starting pose. Same as V10Inference."""
        return V10Inference.get_default_starting_pose(as_servo, use_autobot8, use_sim2real)


def run_v10_inference(current_joint_angles, model_path=None, deterministic=True):
    """Convenience function for single-step inference.
    
    For multi-step sequences, instantiate V10Inference directly to maintain state.
    
    Args:
        current_joint_angles: Current joint positions (5D array, radians)
        model_path: Optional path to model
        deterministic: Use deterministic policy
    
    Returns:
        dict with prediction results
    """
    inference = V10Inference(model_path=model_path)
    return inference.predict_next_joint_angles(current_joint_angles, deterministic)

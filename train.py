"""
Train SAC agent for Chess Board Viewing V10

V10 Changes (from V9):
- Uses YOLOv8-seg segmentation model (ChessboardSegmenter) for detection
- Returns binary mask, polygon, corners, and coverage percentage
- Coverage is based on visible internal corners (0-100%)
- Eval videos show mask overlay, detection polygon, and coverage percentage
"""

import sys
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import cv2
import os
import subprocess
import threading
from datetime import datetime
import gymnasium as gym
from gymnasium.envs.registration import register

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv

# Import environment
from chess_board_env import ChessBoardEnvV2

# Segmentation model path
SEGMENTATION_MODEL = Path("C:/junkyard/ai/autobots/chess-model-evaluation/models/YOLO-amit-seg/best_seg.pt")

# Directories
MODEL_DIR = PROJECT_ROOT / "models" / "v10-segmented"
VIDEO_DIR = PROJECT_ROOT / "logs" / "videos_v10-segmented"
TENSORBOARD_LOG_DIR = PROJECT_ROOT / "logs" / "tensorboard"


class SegmentationDetector:
    """Detector using YOLOv8-seg segmentation model.
    
    Wraps ChessboardSegmenter to provide interface compatible with ChessBoardEnvV2.
    Returns detection results including mask, polygon, corners, and coverage.
    """

    def __init__(self, model_path=SEGMENTATION_MODEL, conf_threshold=0.5):
        print(f"Loading Segmentation Detector...")
        print(f"  Model: {model_path}")
        
        # Add path for ChessboardSegmenter
        seg_path = Path("C:/junkyard/ai/autobots/chess-model-evaluation/models/YOLO-amit-seg")
        sys.path.insert(0, str(seg_path))
        
        from segment_and_filter import ChessboardSegmenter
        
        self.segmenter = ChessboardSegmenter(str(model_path))
        self.conf_threshold = conf_threshold
        self.classes = ["chessboard"]
        
        # Store last result for visualization
        self.last_result = None
        
        print(f"  Segmentation Detector loaded successfully.")

    def detect(self, image, conf_threshold=None):
        """Detect chessboard using segmentation model.
        
        Args:
            image: BGR or RGB image
            conf_threshold: Confidence threshold (uses default if None)
            
        Returns:
            List of detections compatible with ChessBoardEnvV2 interface.
            Each detection includes:
                - bbox: (x, y, w, h) bounding box from polygon
                - confidence: detection confidence
                - class: "chessboard"
                - mask: binary segmentation mask
                - polygon: boundary polygon vertices
                - corners: grid-consistent corner coordinates
                - coverage: visibility percentage (0-100)
                - edges_cut: list of cut edges
        """
        if conf_threshold is None:
            conf_threshold = self.conf_threshold
        
        # Ensure BGR format for segmenter
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        # Run segmentation analysis
        result = self.segmenter.analyze(image, conf_threshold)
        self.last_result = result
        
        if not result['detected']:
            return [{
                'bbox': None,
                'confidence': 0.0,
                'class': 'no_detection',
                'mask': result['mask'],
                'polygon': None,
                'corners': None,
                'coverage': 0.0,
                'edges_cut': [],
                'chessboard_present': False,
            }]
        
        # Calculate bounding box from polygon
        polygon = result['polygon']
        if polygon is not None and len(polygon) > 0:
            x_min = int(np.min(polygon[:, 0]))
            y_min = int(np.min(polygon[:, 1]))
            x_max = int(np.max(polygon[:, 0]))
            y_max = int(np.max(polygon[:, 1]))
            bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
        else:
            bbox = None
        
        return [{
            'bbox': bbox,
            'confidence': result['confidence'],
            'class': 'chessboard',
            'mask': result['mask'],
            'polygon': result['polygon'],
            'corners': result['corners'],
            'coverage': result['coverage'],
            'edges_cut': result['edges_cut'],
            'chessboard_present': True,
        }]
    
    def get_last_result(self):
        """Get the last detection result for visualization."""
        return self.last_result


# Register environment
try:
    register(
        id='ChessBoardV10-v0',
        entry_point='chess_board_env:ChessBoardEnvV2',
        max_episode_steps=500
    )
except:
    pass


def run_evaluation_async(model_path, step_num, video_dir):
    """Run evaluation in a separate process."""
    eval_script = Path(__file__).parent / "eval.py"
    cmd = [
        sys.executable,
        str(eval_script),
        "--model",
        str(model_path),
        "--step",
        str(step_num),
        "--output",
        str(video_dir),
    ]
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class EvalVideoCallback(BaseCallback):
    """Callback to trigger parallel evaluation with video generation."""

    def __init__(self, eval_freq=1000, video_dir="./logs/videos/", verbose=0):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.video_dir = Path(video_dir)
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.last_eval_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval_step >= self.eval_freq:
            # Save current model for evaluation
            model_path = self.video_dir / f"temp_model_{self.num_timesteps}.zip"
            self.model.save(str(model_path))

            # Run evaluation in parallel
            print(f"\n[Step {self.num_timesteps}] Starting parallel evaluation...")
            run_evaluation_async(model_path, self.num_timesteps, self.video_dir)

            self.last_eval_step = self.num_timesteps

        return True


class TensorBoardCallback(BaseCallback):
    """Custom callback for logging all reward factors to TensorBoard."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_count = 0
        self.step_count = 0

    def _on_step(self) -> bool:
        self.step_count += 1

        # Log episode info and all reward factors
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_count += 1

            self.logger.record("train/episode_reward", info.get("episode_reward", 0.0))
            self.logger.record("train/board_detected", float(info.get("board_detected", False)))
            self.logger.record("train/chessboard_present", float(info.get("chessboard_present", False)))

            if "confidence" in info:
                self.logger.record("train/detection_confidence", info.get("confidence", 0.0))

            if "coverage" in info:
                self.logger.record("train/coverage", info.get("coverage", 0.0))

            if "aspect_ratio" in info:
                self.logger.record("train/aspect_ratio", info.get("aspect_ratio", 0.0))

            if "time_penalty" in info:
                self.logger.record("reward/time_penalty", info.get("time_penalty", 0.0))

            if "wrist_penalty" in info:
                self.logger.record("reward/wrist_penalty", info.get("wrist_penalty", 0.0))

            if "presence_reward" in info:
                self.logger.record("reward/presence_reward", info.get("presence_reward", 0.0))

            if "detection_reward" in info:
                self.logger.record("reward/detection_reward", info.get("detection_reward", 0.0))

            if "aspect_reward" in info:
                self.logger.record("reward/aspect_reward", info.get("aspect_reward", 0.0))

            if "top_down_bonus" in info:
                self.logger.record("reward/top_down_bonus", info.get("top_down_bonus", 0.0))

            if "coverage_reward" in info:
                self.logger.record("reward/coverage_reward", info.get("coverage_reward", 0.0))

            if "center_reward" in info:
                self.logger.record("reward/center_reward", info.get("center_reward", 0.0))

            if "upside_down_penalty" in info:
                self.logger.record("reward/upside_down_penalty", info.get("upside_down_penalty", 0.0))

            if "search_penalty" in info:
                self.logger.record("reward/search_penalty", info.get("search_penalty", 0.0))

            if "looking_down_reward" in info:
                self.logger.record("reward/looking_down_reward", info.get("looking_down_reward", 0.0))

            if "stability_bonus" in info:
                self.logger.record("reward/stability_bonus", info.get("stability_bonus", 0.0))

            if "high_coverage_bonus" in info:
                self.logger.record("reward/high_coverage_bonus", info.get("high_coverage_bonus", 0.0))

        return True


_segmentation_detector = None
_detector_lock = threading.Lock()


def get_segmentation_detector():
    global _segmentation_detector
    with _detector_lock:
        if _segmentation_detector is None:
            _segmentation_detector = SegmentationDetector()
    return _segmentation_detector


def make_env():
    """Create environment with V10 features (segmentation-based detection)."""
    # Get the shared segmentation detector
    detector = get_segmentation_detector()

    env = ChessBoardEnvV2(
        render_mode=None,
        max_episode_steps=100,
        action_scale=0.25,
        image_width=400,
        image_height=400,
        exploration_noise=0.5,
        random_init=True,
        fixed_init_pose=None,
        custom_detector=detector,  # Use Segmentation detector
        lock_wrist_horizontal=False,
        progressive_penalty=False,
        stagnation_penalty=False,
        coverage_improvement_reward=True,
        disable_wrist_penalty=True,
        search_then_reward=True,
        floor_solid_gray=False,  # Regular floor
    )
    return env


def main():
    print("=" * 70)
    print("Chess Board Viewing V10 - SAC Training")
    print("  Using YOLOv8-seg segmentation for detection")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Create environment
    env = DummyVecEnv([make_env])

    # Create model
    print("\nCreating SAC model...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=200000,
        learning_starts=5000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef=0.01,  # Reduced from 0.05 to encourage holding good poses
        target_entropy=-4.0,
        verbose=1,
        device=device,
        tensorboard_log=str(TENSORBOARD_LOG_DIR),
    )

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=1000,
        save_path=str(MODEL_DIR),
        name_prefix="board_view_v10",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    eval_callback = EvalVideoCallback(
        eval_freq=1000,
        video_dir=VIDEO_DIR,
    )

    tb_callback = TensorBoardCallback()

    # Train
    total_timesteps = 100000
    print(f"\nStarting training for {total_timesteps} timesteps...")
    print(f"Checkpoints: {MODEL_DIR}")
    print(f"Videos: {VIDEO_DIR}")
    print(f"TensorBoard: {TENSORBOARD_LOG_DIR}")
    print("\nTo monitor: tensorboard --logdir=./logs/tensorboard/")
    print("=" * 70)

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_callback, eval_callback, tb_callback],
            progress_bar=True,
            tb_log_name=f"v10_{timestamp}",
        )

        # Save final model
        final_path = MODEL_DIR / f"board_view_v10_final_{timestamp}.zip"
        model.save(str(final_path))
        print(f"\nTraining complete! Final model saved to: {final_path}")

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        interrupt_path = MODEL_DIR / f"board_view_v10_interrupted_{timestamp}.zip"
        model.save(str(interrupt_path))
        print(f"Model saved to: {interrupt_path}")

    finally:
        env.close()


if __name__ == "__main__":
    main()

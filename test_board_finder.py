"""
Test script for find_chessboard utility function.

Tests V10 pre-positioning in isolation to verify it can successfully
find the chessboard before integrating into V11 training.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from board_finder import find_chessboard
import sys
from pathlib import Path

# Add segmentation model path
seg_path = Path("C:/junkyard/ai/autobots/chess-model-evaluation/models/YOLO-amit-seg")
if str(seg_path) not in sys.path:
    sys.path.insert(0, str(seg_path))

from segment_and_filter import ChessboardSegmenter
from chess_board_env import ChessBoardEnvV2
import numpy as np


class SegmentationDetector:
    def __init__(self, model_path, conf_threshold=0.5):
        self.segmenter = ChessboardSegmenter(str(model_path))
        self.conf_threshold = conf_threshold
        self.last_result = None
    def detect(self, image, conf_threshold=None):
        if conf_threshold is None: conf_threshold = self.conf_threshold
        if len(image.shape) == 2:
            import cv2
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        result = self.segmenter.analyze(image, conf_threshold)
        self.last_result = result
        if not result['detected']:
            return [{'bbox': None, 'confidence': 0.0, 'class': 'chessboard', 'mask': result.get('mask'), 'polygon': None, 'corners': None, 'coverage': 0.0, 'edges_cut': [], 'chessboard_present': False}]
        polygon = result.get('polygon')
        if polygon is not None and len(polygon) > 0:
            x_min, y_min = int(np.min(polygon[:, 0])), int(np.min(polygon[:, 1]))
            x_max, y_max = int(np.max(polygon[:, 0])), int(np.max(polygon[:, 1]))
            bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
        else:
            bbox = result.get('bbox')
        return [{'bbox': bbox, 'confidence': result.get('confidence', 0.0), 'class': 'chessboard', 'mask': result.get('mask'), 'polygon': polygon, 'corners': result.get('corners'), 'coverage': result.get('coverage', 0.0), 'edges_cut': result.get('edges_cut', []), 'chessboard_present': True}]


def main():
    print("\n" + "=" * 70)
    print("Testing V10 Board Finder Utility")
    print("=" * 70)
    print("\nTest 1: Random initialization (V10's training condition)")
    print("-" * 70)
    
    # Create environment
    detector = SegmentationDetector(seg_path / "best_seg.pt")
    env = ChessBoardEnvV2(
        render_mode=None, 
        max_episode_steps=100, 
        action_scale=0.25, 
        image_width=400, 
        image_height=400, 
        random_init=True,
        custom_detector=detector, 
        lock_wrist_horizontal=False, 
        progressive_penalty=False, 
        stagnation_penalty=False, 
        coverage_improvement_reward=True, 
        disable_wrist_penalty=True, 
        search_then_reward=True, 
        floor_solid_gray=False
    )
    
    # Reset environment
    obs, info = env.reset()
    
    # Run V10 in this environment
    result = find_chessboard(
        env=env,
        num_steps=50,
        deterministic=True,
        verbose=True
    )
    
    # Clean up
    env.close()
    
    print("\n" + "=" * 70)
    print("Test Results:")
    print("=" * 70)
    print(f"Success: {result['success']}")
    print(f"Steps Executed: {result['steps_executed']}")
    print(f"Final Coverage: {result['coverage']:.1f}%")
    
    if result['final_joint_positions'] is not None:
        print(f"Final Joint Positions: {result['final_joint_positions']}")
    
    if result['error']:
        print(f"Error: {result['error']}")
    
    print("\n" + "=" * 70)
    if result['success'] and result['coverage'] > 30:
        print("✓ TEST PASSED: V10 successfully found chessboard")
        print(f"  Coverage: {result['coverage']:.1f}%")
    elif result['success']:
        print("⚠ TEST PARTIAL: V10 ran but low coverage")
        print(f"  Coverage: {result['coverage']:.1f}%")
    else:
        print("✗ TEST FAILED: V10 pre-positioning failed")
        if result['error']:
            print(f"  Error: {result['error']}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()

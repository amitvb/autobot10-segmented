"""Evaluation script for Chess Board Viewing V10
Generates video with segmentation mask, detection polygon, and coverage percentage
"""

import sys
from pathlib import Path
import argparse

# Project paths
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import cv2
import os

from stable_baselines3 import SAC
from gymnasium.envs.registration import register

# Register environment
register(
    id='ChessBoardV10-v0',
    entry_point='chess_board_env:ChessBoardEnvV2',
)

from chess_board_env import ChessBoardEnvV2

# Segmentation model path
SEGMENTATION_MODEL = Path("C:/junkyard/ai/autobots/chess-model-evaluation/models/YOLO-amit-seg/best_seg.pt")


class SegmentationDetector:
    """Detector using YOLOv8-seg segmentation model."""

    def __init__(self, model_path=SEGMENTATION_MODEL, conf_threshold=0.5):
        # Add path for ChessboardSegmenter
        seg_path = Path("C:/junkyard/ai/autobots/chess-model-evaluation/models/YOLO-amit-seg")
        sys.path.insert(0, str(seg_path))
        
        from segment_and_filter import ChessboardSegmenter
        
        self.segmenter = ChessboardSegmenter(str(model_path))
        self.conf_threshold = conf_threshold
        self.classes = ["chessboard"]
        self.last_result = None

    def detect(self, image, conf_threshold=None):
        if conf_threshold is None:
            conf_threshold = self.conf_threshold
        
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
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
        return self.last_result


def _create_video_writer(output_dir: Path, step_num: int, fps: int, frame_size):
    candidates = [
        (".mp4", "mp4v"),
        (".mp4", "avc1"),
        (".avi", "XVID"),
        (".avi", "MJPG"),
    ]

    for ext, fourcc_str in candidates:
        video_path = output_dir / f"eval_v10_step_{step_num}{ext}"
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(video_path), fourcc, fps, frame_size)
        if writer is not None and writer.isOpened():
            return writer, video_path, fourcc_str

        try:
            writer.release()
        except Exception:
            pass

        try:
            if video_path.exists():
                video_path.unlink()
        except Exception:
            pass

    return None, None, None


def capture_external_view(env):
    import pybullet as p

    target = [0.15, 0, 0.15]
    view = p.computeViewMatrixFromYawPitchRoll(target, distance=0.6, yaw=45, pitch=-30, roll=0, upAxisIndex=2)
    proj = p.computeProjectionMatrixFOV(60, 1.0, 0.01, 5.0)

    img_arr = p.getCameraImage(400, 400, view, proj, renderer=p.ER_BULLET_HARDWARE_OPENGL)
    rgb = np.reshape(img_arr[2], (400, 400, 4))[:, :, :3]
    rgb = rgb.astype(np.uint8, copy=False)
    rgb = np.ascontiguousarray(rgb)
    return rgb


def render_detection_visualization(camera_img, detector):
    """Render camera image with mask overlay, detection polygon, and coverage info."""
    result = detector.get_last_result()
    
    # Convert to BGR for OpenCV
    vis = cv2.cvtColor(camera_img, cv2.COLOR_RGB2BGR)
    h, w = vis.shape[:2]
    
    if result is None or not result['detected']:
        # No detection - show "No Detection" text
        cv2.putText(vis, "No Detection", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return vis
    
    # Draw mask overlay (semi-transparent green)
    mask = result['mask']
    if mask is not None and mask.shape[:2] == (h, w):
        overlay = vis.copy()
        overlay[mask > 0] = [0, 200, 0]  # Green for board area
        vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)
    
    # Draw polygon boundary (red)
    polygon = result['polygon']
    if polygon is not None and len(polygon) > 0:
        pts = np.round(polygon).astype(np.int32)
        cv2.polylines(vis, [pts], True, (0, 0, 255), 2)
    
    # Draw corners (yellow dots)
    corners = result['corners']
    if corners is not None and len(corners) > 0:
        for pt in corners:
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, (0, 255, 255), -1)
    
    # Draw info panel at bottom
    panel_h = 60
    cv2.rectangle(vis, (0, h - panel_h), (w, h), (0, 0, 0), -1)
    
    # Coverage info
    coverage = result['coverage']
    conf = result['confidence']
    num_corners = result.get('num_corners', len(corners) if corners is not None else 0)
    edges_cut = result.get('edges_cut', [])
    
    # Coverage bar
    bar_w = int((w - 20) * coverage / 100.0)
    bar_color = (0, 255, 0) if coverage >= 50 else (0, 255, 255) if coverage >= 25 else (0, 0, 255)
    cv2.rectangle(vis, (10, h - panel_h + 5), (10 + bar_w, h - panel_h + 20), bar_color, -1)
    cv2.rectangle(vis, (10, h - panel_h + 5), (w - 10, h - panel_h + 20), (255, 255, 255), 1)
    
    # Text info
    text1 = f"Coverage: {coverage:.1f}% | Corners: {num_corners}"
    text2 = f"Conf: {conf:.2f} | Edges: {', '.join(edges_cut) if edges_cut else 'none'}"
    
    cv2.putText(vis, text1, (10, h - panel_h + 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(vis, text2, (10, h - panel_h + 52), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    
    # Detection status at top
    cv2.putText(vis, "DETECTED", (w - 100, 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    return vis


def evaluate_and_record(model_path, step_num, output_dir, num_episodes=2):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = SegmentationDetector()

    env = ChessBoardEnvV2(
        render_mode=None,
        max_episode_steps=100,
        action_scale=0.25,
        image_width=400,
        image_height=400,
        lock_wrist_horizontal=False,
        custom_detector=detector,
        progressive_penalty=False,
        stagnation_penalty=False,
        coverage_improvement_reward=True,
        disable_wrist_penalty=True,
        search_then_reward=True,
        floor_solid_gray=False,
    )

    try:
        model = SAC.load(str(model_path), env=env)
    except Exception as e:
        print(f"Error loading model: {e}")
        env.close()
        return

    fps = 15
    frame_size = (800, 400)
    video_writer, video_path, codec_used = _create_video_writer(output_dir, step_num, fps, frame_size)
    if video_writer is None:
        env.close()
        raise RuntimeError("Failed to create a VideoWriter")

    total_reward = 0.0
    total_detections = 0
    total_coverage = 0.0
    total_steps = 0

    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0.0

        for step in range(100):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            episode_reward += reward
            total_steps += 1

            # Get camera image and render with visualization
            camera_img = env._capture_camera_image()
            vis_img = render_detection_visualization(camera_img, detector)

            # External view
            external_img = capture_external_view(env)
            external_img_bgr = cv2.cvtColor(external_img, cv2.COLOR_RGB2BGR)

            # Add step info to visualization
            cv2.putText(
                vis_img,
                f"Step {step_num} | Ep {episode+1} | S{step}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                vis_img,
                f"Reward: {reward:.1f}",
                (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            if info.get("board_detected", False):
                total_detections += 1
                total_coverage += info.get("coverage", 0.0)

            combined = np.hstack([vis_img, external_img_bgr])
            if combined.dtype != np.uint8:
                combined = combined.astype(np.uint8)
            combined = np.ascontiguousarray(combined)
            video_writer.write(combined)

            if terminated or truncated:
                break

        total_reward += episode_reward

    video_writer.release()
    env.close()

    # Cleanup temp model
    try:
        os.remove(model_path)
    except:
        pass

    # Save stats
    avg_coverage = total_coverage / max(total_detections, 1)
    stats_path = output_dir / f"eval_v10_step_{step_num}_stats.txt"
    with open(stats_path, "w") as f:
        f.write(f"Step: {step_num}\n")
        f.write(f"Episodes: {num_episodes}\n")
        f.write(f"Total Steps: {total_steps}\n")
        f.write(f"Avg Reward: {total_reward / num_episodes:.2f}\n")
        f.write(f"Detection Rate: {total_detections / max(total_steps, 1) * 100:.1f}%\n")
        f.write(f"Avg Coverage: {avg_coverage:.1f}%\n")

    print(f"[Eval V10 {step_num}] Video saved: {video_path} (codec={codec_used})")
    print(f"  Avg Reward: {total_reward / num_episodes:.2f}, Detection: {total_detections / max(total_steps, 1) * 100:.1f}%, Avg Coverage: {avg_coverage:.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    evaluate_and_record(args.model, args.step, args.output)


if __name__ == "__main__":
    main()

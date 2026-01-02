# Autobot10 - Chessboard Coverage Training

Reinforcement learning project to train a robotic arm to maximize chessboard coverage using YOLOv8 segmentation detection.

## Overview

**V10** uses:
- **YOLOv8-seg** segmentation model for chessboard detection
- **Coverage-based rewards**: Exponential scaling with milestone bonuses (70%, 85%, 95%)
- **Simplified reward structure**: Only coverage incentive and upside-down penalty
- **SAC algorithm** with reduced entropy coefficient (0.01) for exploitation

## Project Structure

```
autobot10/
├── train.py              # Training script (regular floor)
├── train_gray.py         # Training script (solid gray floor)
├── eval.py               # Evaluation with video generation (regular floor)
├── eval_gray.py          # Evaluation with video generation (gray floor)
├── chess_board_env.py    # Gymnasium environment
├── urdf/                 # Robot URDF and meshes
│   └── dofbot.urdf
├── assets/               # Chess pieces and textures
│   └── chess_pieces/
├── models/               # Saved model checkpoints
│   ├── v10/             # Regular floor models
│   └── v10_gray/        # Gray floor models
└── logs/                 # Training logs and videos
    ├── videos_v10/
    ├── videos_v10_gray/
    └── tensorboard/
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Segmentation Model

This project uses the YOLOv8 segmentation model located at:
```
C:/junkyard/ai/autobots/chess-model-evaluation/models/YOLO-amit-seg/best_seg.pt
```

Ensure the model file and `segment_and_filter.py` are available at this location.

## Training

### Regular Floor

```bash
python train.py
```

Trains for 100,000 steps with:
- Checkpoints every 1,000 steps
- Evaluation videos every 1,000 steps
- TensorBoard logging

### Gray Floor Variant

```bash
python train_gray.py
```

Same as regular training but with solid gray floor to reduce false detections.

## Monitoring

View training progress in TensorBoard:

```bash
tensorboard --logdir=./logs/tensorboard/
```

**Key metrics:**
- `train/coverage`: Chessboard coverage (0-1)
- `reward/coverage_reward`: Coverage reward component
- `reward/high_coverage_bonus`: Milestone bonuses
- `train/board_detected`: Detection frequency

## Evaluation

Generate evaluation videos from trained models:

```bash
python eval.py --model ./models/v10/board_view_v10_20000_steps.zip --step 20000 --output ./logs/videos_v10/
```

Videos show:
- Camera view with segmentation mask overlay
- Detection polygon boundary
- Coverage percentage and corner count
- External view of arm movement

## Reward Structure

**Coverage Reward** (exponential scaling):
```
reward = 300 × coverage^2.5
```

**Milestone Bonuses**:
- 70%+ coverage: +50
- 85%+ coverage: +100
- 95%+ coverage: +200

**Coverage Improvement Bonus**:
- +50 per coverage increase

**Upside-Down Penalty**: -150

This creates strong incentives to maximize chessboard visibility.

## Model Configuration

- **Algorithm**: SAC (Soft Actor-Critic)
- **Learning rate**: 3e-4
- **Entropy coefficient**: 0.01 (encourages exploitation)
- **Buffer size**: 200,000
- **Batch size**: 256
- **Episode length**: 100 steps
- **Action scale**: 0.25

## Environment Details

- **Robot**: 5-DOF arm with camera on wrist
- **Camera FOV**: 50 degrees
- **Board position**: Randomized (X: 0.28-0.38m, Y: ±0.08m)
- **Board scale**: 80% of original
- **Image size**: 400×400 pixels

## Notes

- Training runs in parallel for regular and gray floor variants
- Evaluation videos are generated asynchronously during training
- Model checkpoints are saved every 1,000 steps
- The environment uses PyBullet for physics simulation
